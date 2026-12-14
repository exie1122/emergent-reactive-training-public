import numpy as np
import torch

from models import tanh_log_prob, velocity_estimate, velocity_prior

REWARD_SCALES = ('none', 'return_std')


def value_clip_range(config):
    value = config.get('value_clip_range')
    value = config['clip'] if value is None else float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError('value_clip_range must be finite and nonnegative (zero disables it)')
    return value


def velocity_loss_coefficient(config):
    value = config.get('velocity_loss_coefficient')
    if value is None:
        if config.get('velocity_head'):
            raise ValueError('velocity_head needs velocity_loss_coefficient')
        return None
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError('velocity_loss_coefficient must be finite and nonnegative')
    if not config.get('velocity_head') or not (config.get('env') or {}).get('velocity_estimate'):
        raise ValueError('velocity_loss_coefficient needs velocity_head and env.velocity_estimate')
    return value


LEARNING_RATE_DECAY_KEYS = {'start_step', 'end_step', 'final_learning_rate'}


def learning_rate_at(config, step):
    base = float(config['learning_rate'])
    decay = config.get('learning_rate_decay')
    if decay is None:
        return base
    if set(decay) != LEARNING_RATE_DECAY_KEYS:
        raise ValueError(f'learning_rate_decay needs exactly {sorted(LEARNING_RATE_DECAY_KEYS)}')
    start, end, final = int(decay['start_step']), int(decay['end_step']), float(decay['final_learning_rate'])
    if end <= start:
        raise ValueError('learning_rate_decay end_step must be after start_step')
    if not np.isfinite(final) or not 0 <= final <= base:
        raise ValueError('learning_rate_decay final_learning_rate must be between 0 and learning_rate')
    fraction = min(max((step - start) / (end - start), 0.), 1.)
    return base + fraction * (final - base)


def reward_scale_mode(config):
    mode = config.get('reward_scale') or 'none'
    if mode not in REWARD_SCALES:
        raise ValueError(f'reward_scale must be one of {REWARD_SCALES}, got {mode!r}')
    return mode


class ReturnScaler:
    def __init__(self, envs, gamma, epsilon=1e-8):
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.returns = np.zeros(envs, np.float64)
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def _update(self, values):
        count = values.size
        mean, var = float(values.mean()), float(values.var())
        delta = mean - self.mean
        total = self.count + count
        self.mean += delta * count / total
        self.var = (self.var * self.count + var * count + delta ** 2 * self.count * count / total) / total
        self.count = total

    @property
    def scale(self):
        return float(np.sqrt(self.var + self.epsilon))

    def __call__(self, rewards, done):
        rewards = np.asarray(rewards, np.float64)
        self.returns = self.returns * self.gamma + rewards
        self._update(self.returns)
        scaled = rewards / self.scale
        self.returns[np.asarray(done, bool)] = 0.0
        return scaled.astype(np.float32)

    def state_dict(self):
        return dict(gamma=self.gamma, epsilon=self.epsilon, mean=self.mean, var=self.var,
                    count=self.count)

    def load_state_dict(self, state):
        if float(state['gamma']) != self.gamma:
            raise ValueError(f"reward scaler was accumulated at gamma {state['gamma']}, not {self.gamma}")
        self.epsilon = float(state['epsilon'])
        self.mean, self.var, self.count = float(state['mean']), float(state['var']), float(state['count'])


def exploration_correlation(config):
    value = config.get('exploration_correlation_s')
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError('exploration_correlation_s must be positive and finite')
    return value


class CorrelatedNoise:
    def __init__(self, envs, action_dim, correlation_s, rate_hz, device):
        self.rho = float(np.exp(-1.0 / (rate_hz * correlation_s)))
        self.state = torch.zeros(envs, action_dim, device=device)
        self.started = False

    def __call__(self, episode_start):
        fresh = torch.randn_like(self.state)
        if not self.started:
            self.state, self.started = fresh, True
            return self.state
        blended = self.rho * self.state + np.sqrt(1 - self.rho ** 2) * torch.randn_like(self.state)
        restart = episode_start.reshape(-1, 1) > 0
        self.state = torch.where(restart, fresh, blended)
        return self.state


def gsde_sample_steps(config):
    value = config.get('gsde_sample_steps')
    if value is None:
        return None
    if int(value) != value or value < 1:
        raise ValueError('gsde_sample_steps must be a positive integer')
    if config.get('exploration_correlation_s') is not None:
        raise ValueError('gsde_sample_steps and exploration_correlation_s are alternatives; set one')
    return int(value)


class SDENoise:
    def __init__(self, envs, latent, action_dim, sample_steps, device):
        self.sample_steps = sample_steps
        self.eta = torch.randn(envs, latent, action_dim, device=device)
        self.age = torch.zeros(envs, dtype=torch.long, device=device)

    def __call__(self, episode_start):
        redraw = (episode_start.reshape(-1) > 0) | (self.age >= self.sample_steps)
        if redraw.any():
            self.eta[redraw] = torch.randn_like(self.eta[redraw])
            self.age[redraw] = 0
        self.age += 1
        return self.eta


class ExplorationStats:
    def __init__(self):
        self.offsets = []

    def add(self, offset, episode_start):
        self.offsets.append((offset.detach().cpu().numpy(), episode_start.detach().cpu().numpy()))

    def summary(self):
        if len(self.offsets) < 2:
            return {}
        now = np.stack([o for o, _ in self.offsets[1:]])
        before = np.stack([o for o, _ in self.offsets[:-1]])
        same = np.stack([s for _, s in self.offsets[1:]]) == 0
        result = {}
        for axis, name in enumerate(('forward', 'lateral')):
            a, b = now[..., axis][same], before[..., axis][same]
            result[f'exploration_offset_std_{name}'] = float(np.concatenate([o[:, axis] for o, _ in self.offsets]).std())
            result[f'exploration_lag1_{name}'] = float(np.corrcoef(a, b)[0, 1]) if a.size > 2 else 0.0
        self.offsets = []
        return result


class Rollout:
    def __init__(self, steps, envs, observation_dim, action_dim, latent, device, velocity=False):
        shape = (steps, envs)
        self.steps, self.envs = steps, envs
        self.device = device
        self.observations = torch.zeros(*shape, observation_dim, device=device)
        self.raw_actions = torch.zeros(*shape, action_dim, device=device)
        self.log_probs = torch.zeros(*shape, device=device)
        self.values = torch.zeros(*shape, device=device)
        self.rewards = torch.zeros(*shape, device=device)
        self.raw_rewards = torch.zeros(*shape, device=device)
        self.terminated = torch.zeros(*shape, device=device)
        self.truncated = torch.zeros(*shape, device=device)
        self.episode_start = torch.zeros(*shape, device=device)
        self.hidden = torch.zeros(*shape, latent, device=device)
        self.bootstrap = torch.zeros(*shape, device=device)
        self.velocity = bool(velocity)
        if self.velocity:
            self.velocity_prior = torch.zeros(*shape, 2, device=device)
            self.velocity_label = torch.zeros(*shape, 2, device=device)
            self.velocity_sent = torch.zeros(*shape, 2, device=device)

    def compute_returns(self, last_value, gamma, lam):
        advantages = torch.zeros_like(self.rewards)
        running = torch.zeros(self.envs, device=self.device)
        for t in reversed(range(self.steps)):
            done = torch.clamp(self.terminated[t] + self.truncated[t], max=1.0)
            following = last_value if t == self.steps - 1 else self.values[t + 1]
            next_value = torch.where(self.truncated[t] > 0, self.bootstrap[t],
                                     torch.where(self.terminated[t] > 0,
                                                 torch.zeros_like(following), following))
            delta = self.rewards[t] + gamma * next_value - self.values[t]
            running = delta + gamma * lam * (1.0 - done) * running
            advantages[t] = running
        return advantages, advantages + self.values


class PPO:
    def __init__(self, policy, config, device):
        for key in ('pre_tanh_penalty', 'target_kl'):
            value = float(config.get(key, 0.0))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{key} must be finite and nonnegative (zero disables it)')
        env_minibatches = config.get('env_minibatches', 1)
        if int(env_minibatches) != env_minibatches or env_minibatches < 1:
            raise ValueError('env_minibatches must be a positive integer')
        self.value_clip = value_clip_range(config)
        reward_scale_mode(config)
        self.velocity_coefficient = velocity_loss_coefficient(config)
        if (self.velocity_coefficient is not None) != bool(getattr(policy, 'velocity_head', False)):
            raise ValueError('the policy velocity head and velocity_loss_coefficient must be set together')
        exploration_correlation(config)
        gsde_sample_steps(config)
        self.policy = policy.to(device)
        self.config = config
        self.device = device
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config['learning_rate'], eps=1e-5)

    def chunks(self, steps, generator):
        train_length = self.config['train_length']
        starts = list(range(0, steps, train_length))
        order = torch.randperm(len(starts), generator=generator).tolist()
        return [starts[i] for i in order]

    def env_groups(self, envs, generator):
        count = int(self.config.get('env_minibatches', 1))
        if count == 1:
            return [slice(None)]
        if envs % count:
            raise ValueError(f'env_minibatches={count} must divide num_envs={envs}')
        return list(torch.randperm(envs, generator=generator).reshape(count, -1))

    def update(self, rollout, advantages, returns):
        config = self.config
        burn_in = config['burn_in'] if self.policy.is_recurrent else 0
        train_length = config['train_length']
        envs = rollout.envs
        normalized = advantages
        if advantages.numel() > 1:
            normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        generator = torch.Generator(device='cpu')
        generator.manual_seed(int(torch.randint(0, 1 << 30, (1,)).item()))
        statistics = []
        mean_batches = []
        minibatch_kl, minibatch_clip = [], []
        optimizer_steps, kl_stopped = 0, False
        for _ in range(config['epochs']):
            for start, group in ((start, group) for start in self.chunks(rollout.steps, generator)
                                 for group in self.env_groups(envs, generator)):
                stop = min(start + train_length, rollout.steps)
                begin = max(0, start - burn_in)
                hidden = rollout.hidden[begin][group].detach().clone()
                if begin < start:
                    with torch.no_grad():
                        for t in range(begin, start):
                            _, _, hidden = self.policy(rollout.observations[t][group], hidden,
                                                       rollout.episode_start[t][group])
                    hidden = hidden.detach()
                log_probs, values, entropies, means, corrections = [], [], [], [], []
                for t in range(start, stop):
                    outputs = self.policy.evaluate(
                        rollout.observations[t][group], hidden, rollout.raw_actions[t][group],
                        rollout.episode_start[t][group], return_mean=True,
                        return_velocity=self.velocity_coefficient is not None)
                    log_prob, value, entropy, hidden, mean = outputs[:5]
                    if self.velocity_coefficient is not None:
                        corrections.append(outputs[5])
                    log_probs.append(log_prob)
                    values.append(value)
                    entropies.append(entropy)
                    means.append(mean)
                log_prob = torch.stack(log_probs)
                value = torch.stack(values)
                entropy = torch.stack(entropies)
                mean = torch.stack(means)
                mean_batches.append(mean.detach().reshape(-1, mean.shape[-1]))
                old_log_prob = rollout.log_probs[start:stop][:, group]
                old_value = rollout.values[start:stop][:, group]
                advantage = normalized[start:stop][:, group]
                target = returns[start:stop][:, group]

                ratio = (log_prob - old_log_prob).exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - (log_prob - old_log_prob)).mean()
                    clip_fraction = ((ratio - 1).abs() > config['clip']).float().mean()
                minibatch_kl.append(float(approx_kl))
                minibatch_clip.append(float(clip_fraction))
                if not torch.isfinite(approx_kl):
                    raise FloatingPointError('Non-finite PPO approximate KL')
                if config.get('target_kl', 0.0) > 0 and (
                        approx_kl > config['target_kl']):
                    kl_stopped = True
                    break
                clipped = torch.clamp(ratio, 1 - config['clip'], 1 + config['clip'])
                policy_loss = -torch.min(ratio * advantage, clipped * advantage).mean()
                if self.value_clip > 0:
                    value_clipped = old_value + (value - old_value).clamp(-self.value_clip, self.value_clip)
                    value_loss = .5 * torch.max((value - target).square(), (value_clipped - target).square()).mean()
                else:
                    value_loss = .5 * (value - target).square().mean()
                entropy_loss = -entropy.mean()
                loss = policy_loss + config['value_coefficient'] * value_loss + config['entropy_coefficient'] * entropy_loss
                if config.get('pre_tanh_penalty', 0.0) > 0:
                    loss = loss + config['pre_tanh_penalty'] * mean.square().mean()
                velocity_loss = None
                if self.velocity_coefficient is not None:
                    estimate = rollout.velocity_prior[start:stop][:, group] + torch.stack(corrections)
                    velocity_loss = (estimate - rollout.velocity_label[start:stop][:, group]).square().mean()
                    loss = loss + self.velocity_coefficient * velocity_loss
                assert torch.isfinite(loss), 'non-finite PPO loss'

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in self.policy.parameters()), \
                    'non-finite gradient'
                group_norms = {}
                named_groups = [('actor_head', self.policy.heads.actor.parameters()),
                                ('critic_head', self.policy.heads.critic.parameters()),
                                ('shared_trunk', self.policy.trunk.parameters())]
                if self.velocity_coefficient is not None:
                    named_groups.append(('velocity_head', self.policy.heads.velocity.parameters()))
                for name, parameters in named_groups:
                    group_norms[f'grad_norm_{name}'] = float(torch.stack([
                        p.grad.detach().square().sum() for p in parameters if p.grad is not None]).sum().sqrt())
                if self.velocity_coefficient is None:
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), config['max_grad_norm'])
                else:
                    head = list(self.policy.heads.velocity.parameters())
                    head_ids = {id(p) for p in head}
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        [p for p in self.policy.parameters() if id(p) not in head_ids], config['max_grad_norm'])
                    torch.nn.utils.clip_grad_norm_(head, config['max_grad_norm'])
                self.optimizer.step()
                optimizer_steps += 1
                statistics.append(dict(policy_loss=float(policy_loss), value_loss=float(value_loss),
                                       entropy=float(entropy.mean()), approx_kl=float(approx_kl),
                                       clip_fraction=float(clip_fraction), grad_norm=float(grad_norm), **group_norms))
                if velocity_loss is not None:
                    statistics[-1]['velocity_loss'] = float(velocity_loss)
            if kl_stopped:
                break
        keys = ('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_fraction', 'grad_norm',
                'grad_norm_actor_head', 'grad_norm_critic_head', 'grad_norm_shared_trunk')
        if self.velocity_coefficient is not None:
            keys += ('velocity_loss', 'grad_norm_velocity_head')
        result = {k: float(np.mean([s[k] for s in statistics])) if statistics else 0.0 for k in keys}
        with torch.no_grad():
            means = torch.cat(mean_batches).float()
            result.update(pre_tanh_rms=float(means.square().mean().sqrt()),
                          pre_tanh_penalty_loss=float(config.get('pre_tanh_penalty', 0.0) * means.square().mean()),
                          optimizer_steps=optimizer_steps, kl_early_stop=int(kl_stopped),
                          minibatch_samples=int(min(train_length, rollout.steps)
                                                * envs // int(config.get('env_minibatches', 1))),
                          explained_variance=(float(1 - (returns - rollout.values).var(unbiased=False)
                                                    / (returns.var(unbiased=False) + 1e-8))
                                              if returns.numel() > 1 else 0.0),
                          approx_kl_max=max(minibatch_kl), clip_fraction_max=max(minibatch_clip))
            sigma = self.policy.distribution(means[:1]).scale[0]
            for axis, name in enumerate(('forward', 'lateral')):
                mu = means[:, axis]
                result.update({
                    f'pre_tanh_rms_{name}': float(mu.square().mean().sqrt()),
                    f'pre_tanh_abs_p95_{name}': float(torch.quantile(mu.abs(), .95)),
                    f'pre_tanh_abs_max_{name}': float(mu.abs().max()),
                    f'action_saturation_{name}': float((mu.tanh().abs() > .99).float().mean()),
                    f'sigma_{name}': float(sigma[axis]),
                    f'action_central68_width_{name}': float((torch.tanh(mu + sigma[axis]) -
                                                            torch.tanh(mu - sigma[axis])).mean())})
            if rollout.velocity:
                sent = rollout.velocity_sent - rollout.velocity_label
                prior = rollout.velocity_prior - rollout.velocity_label
                for axis, name in enumerate(('forward', 'lateral')):
                    result[f'velocity_rmse_{name}'] = float(sent[..., axis].square().mean().sqrt())
                    result[f'velocity_prior_rmse_{name}'] = float(prior[..., axis].square().mean().sqrt())
            for index, (kl, clipped) in enumerate(zip(minibatch_kl, minibatch_clip)):
                result[f'minibatch_{index}_approx_kl'] = kl
                result[f'minibatch_{index}_clip_fraction'] = clipped
        return result


@torch.no_grad()
def collect(vec, policy, normalizer, rollout, hidden, episode_start, device, episodes_out=None,
            component_out=None, reward_scaler=None, exploration=None, exploration_stats=None):
    observation = vec.last_observation
    labels = vec.velocity_labels() if rollout.velocity else None
    for t in range(rollout.steps):
        normalizer.update(observation)
        normalized = torch.as_tensor(normalizer(observation), device=device)
        rollout.observations[t] = normalized
        rollout.hidden[t] = hidden
        rollout.episode_start[t] = episode_start
        if exploration is None:
            outputs = policy.act(normalized, hidden, episode_start, return_velocity=rollout.velocity)
            action, log_prob, value, hidden, raw = outputs[:5]
        else:
            kind = 'sde_noise' if isinstance(exploration, SDENoise) else 'noise'
            outputs = policy.act(normalized, hidden, episode_start, return_mean=True,
                                 return_velocity=rollout.velocity, **{kind: exploration(episode_start)})
            action, log_prob, value, hidden, raw, mean = outputs[:6]
            if exploration_stats is not None:
                exploration_stats.add(raw - mean, episode_start)
        rollout.raw_actions[t] = raw
        rollout.log_probs[t] = log_prob
        rollout.values[t] = value
        command = action.cpu().numpy()
        if rollout.velocity:
            prior = torch.as_tensor(velocity_prior(observation), device=device)
            sent = velocity_estimate(torch.as_tensor(observation, device=device), outputs[-1])
            rollout.velocity_prior[t] = prior
            rollout.velocity_label[t] = torch.as_tensor(labels, device=device)
            rollout.velocity_sent[t] = sent
            command = np.concatenate([command, sent.cpu().numpy()], axis=1)
        observation, rewards, terminated, truncated, infos = vec.step(command)
        if rollout.velocity:
            labels = np.stack([info['observation_velocity_label'] for info in infos])
        done = terminated | truncated
        rollout.raw_rewards[t] = torch.as_tensor(rewards, device=device)
        if reward_scaler is not None:
            rewards = reward_scaler(rewards, done)
        rollout.rewards[t] = torch.as_tensor(rewards, device=device)
        rollout.terminated[t] = torch.as_tensor(terminated.astype(np.float32), device=device)
        rollout.truncated[t] = torch.as_tensor(truncated.astype(np.float32), device=device)
        if truncated.any():
            finals = np.stack([infos[i]['final_observation'] if truncated[i] else observation[i]
                               for i in range(vec.num_envs)])
            final_normalized = torch.as_tensor(normalizer(finals), device=device)
            _, bootstrap_value, _ = policy(final_normalized, hidden, torch.zeros_like(episode_start))
            rollout.bootstrap[t] = bootstrap_value * torch.as_tensor(truncated.astype(np.float32), device=device)
        if component_out is not None:
            for info in infos:
                component_out.append(info['components'])
        if episodes_out is not None:
            for i, info in enumerate(infos):
                if done[i]:
                    episodes_out.append(info['episode'])
        episode_start = torch.as_tensor(done.astype(np.float32), device=device)
    normalized = torch.as_tensor(normalizer(observation), device=device)
    _, last_value, _ = policy(normalized, hidden, episode_start)
    return hidden, episode_start, last_value
