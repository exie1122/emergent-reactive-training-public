import math

import torch
from torch import nn

import observation as observation_module

ACTION_DIM = 2
OBSERVATION_DIM = observation_module.dimension()
STEREO_SHAPE = observation_module.shape()
STEREO_DIM = STEREO_SHAPE[0] * STEREO_SHAPE[1] * STEREO_SHAPE[2]
PROPRIO_DIM = OBSERVATION_DIM - STEREO_DIM
LATENT = 128
LOG_STD_BOUNDS = (-3.0, 0.5)
SDE_LOG_STD_BOUNDS = (-6.0, 0.0)
SDE_LOG_STD_INIT = math.log(math.exp(-0.7) / math.sqrt(128))
LOG_STD_INIT = -0.7


class Encoder(nn.Module):
    def __init__(self, latent=LATENT, observation=None, mode='legacy'):
        super().__init__()
        self.stereo_shape = observation_module.shape(observation)
        self.stereo_dim = math.prod(self.stereo_shape)
        self.observation_dim = self.stereo_dim + PROPRIO_DIM
        if mode not in ('legacy', 'multiscale'):
            raise ValueError(f'Unknown encoder mode: {mode}')
        if mode == 'legacy' and self.stereo_shape != STEREO_SHAPE:
            raise ValueError('Nonlegacy observations require encoder=multiscale')
        layers = [
            nn.Conv2d(self.stereo_shape[0], 16, 3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU()]
        self.extra_stride_stages = int(math.log2(self.stereo_shape[2] // 20))
        for _ in range(self.extra_stride_stages):
            layers.extend([nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU()])
        layers.append(nn.Flatten())
        self.vision = nn.Sequential(*layers)
        self.proprioception = nn.Sequential(nn.Linear(PROPRIO_DIM, 64), nn.ReLU())
        self.fuse = nn.Sequential(nn.Linear(32 * 3 * 5 + 64, latent), nn.ReLU())

    def forward(self, observation):
        if observation.shape[-1] != self.observation_dim:
            raise ValueError(f'Observation has {observation.shape[-1]} values; expected {self.observation_dim}')
        stereo = observation[..., :self.stereo_dim].reshape(-1, *self.stereo_shape)
        proprioception = observation[..., self.stereo_dim:].reshape(-1, PROPRIO_DIM)
        return self.fuse(torch.cat([self.vision(stereo), self.proprioception(proprioception)], dim=-1))


def resolve_log_std_init(log_std_init=None):
    if log_std_init is None:
        values = [LOG_STD_INIT] * ACTION_DIM
    elif isinstance(log_std_init, (int, float)):
        values = [float(log_std_init)] * ACTION_DIM
    else:
        values = [float(v) for v in log_std_init]
        if len(values) != ACTION_DIM:
            raise ValueError(f'log_std_init needs {ACTION_DIM} values, got {len(values)}')
    low, high = LOG_STD_BOUNDS
    for value in values:
        if not low <= value <= high:
            raise ValueError(f'log_std_init {value} is outside LOG_STD_BOUNDS {LOG_STD_BOUNDS}')
    return torch.tensor(values, dtype=torch.float32)


class Heads(nn.Module):
    def __init__(self, latent=LATENT, log_std_init=None, sde=False, velocity=False):
        super().__init__()
        self.actor = nn.Linear(latent, ACTION_DIM)
        self.critic = nn.Linear(latent, 1)
        self.log_std = nn.Parameter(resolve_log_std_init(log_std_init))
        if sde:
            self.sde_log_std = nn.Parameter(torch.full((latent, ACTION_DIM), SDE_LOG_STD_INIT))
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        if velocity:
            self.velocity = nn.Linear(latent, 2)
            nn.init.zeros_(self.velocity.weight)
            nn.init.zeros_(self.velocity.bias)


class Policy(nn.Module):
    def __init__(self, kind='gru', latent=LATENT, feedforward_width=None, observation=None, encoder='legacy',
                 memoryless=False, feedforward_layers=3, log_std_init=None, sde=False, velocity_head=False):
        super().__init__()
        assert kind in ('gru', 'feedforward'), kind
        if memoryless and kind != 'gru':
            raise ValueError('memoryless applies only to the GRU policy')
        if feedforward_layers not in (1, 3) or (feedforward_layers != 3 and kind != 'feedforward'):
            raise ValueError('feedforward_layers must be 3, or 1 for the feedforward policy')
        self.kind = kind
        self.latent = latent
        self.memoryless = bool(memoryless)
        self.encoder = Encoder(latent, observation, mode=encoder)
        if kind == 'gru':
            self.trunk = nn.GRUCell(latent, latent)
        elif feedforward_layers == 1:
            self.trunk = nn.Sequential(nn.Linear(latent, latent), nn.ReLU())
        else:
            width = feedforward_width or matched_width(latent)
            self.trunk = nn.Sequential(nn.Linear(latent, width), nn.ReLU(),
                                       nn.Linear(width, width), nn.ReLU(),
                                       nn.Linear(width, latent), nn.ReLU())
        self.sde = bool(sde)
        self.velocity_head = bool(velocity_head)
        self.heads = Heads(latent, log_std_init=log_std_init, sde=self.sde, velocity=self.velocity_head)

    @property
    def is_recurrent(self):
        return self.kind == 'gru'

    def initial_hidden(self, batch, device):
        return torch.zeros(batch, self.latent, device=device)

    def forward(self, observation, hidden, done=None):
        mean, value, hidden, _ = self.forward_features(observation, hidden, done)
        return mean, value, hidden

    def forward_features(self, observation, hidden, done=None):
        if self.is_recurrent and done is not None:
            hidden = hidden * (1.0 - done.reshape(-1, 1).to(hidden.dtype))
        features = self.encoder(observation)
        if self.is_recurrent:
            if self.memoryless:
                hidden = torch.zeros_like(hidden)
            hidden = self.trunk(features, hidden)
            trunk = hidden
        else:
            trunk = self.trunk(features)
        mean = self.heads.actor(trunk)
        value = self.heads.critic(trunk).squeeze(-1)
        return mean, value, hidden, trunk

    @staticmethod
    def sde_basis(features):
        features = features.detach()
        return features / torch.sqrt(features.square().mean(-1, keepdim=True) + 1e-6)

    def sde_std(self):
        return self.heads.sde_log_std.clamp(*SDE_LOG_STD_BOUNDS).exp()

    def distribution(self, mean, features=None):
        if not self.sde:
            log_std = self.heads.log_std.clamp(*LOG_STD_BOUNDS)
            return torch.distributions.Normal(mean, log_std.exp())
        variance = self.sde_std().square()
        if features is None:
            scale = torch.sqrt(variance.sum(0)).expand_as(mean)
        else:
            scale = torch.sqrt(self.sde_basis(features).square() @ variance + 1e-8)
        return torch.distributions.Normal(mean, scale)

    def velocity_correction(self, features):
        return self.heads.velocity(features)

    def act(self, observation, hidden, done=None, deterministic=False, noise=None, sde_noise=None,
            return_mean=False, return_velocity=False):
        mean, value, hidden, features = self.forward_features(observation, hidden, done)
        distribution = self.distribution(mean, features if self.sde else None)
        if deterministic:
            raw = mean
        elif sde_noise is not None:
            assert self.sde, 'sde_noise needs a policy built with gSDE'
            raw = mean + torch.einsum('bl,bla->ba', self.sde_basis(features), sde_noise * self.sde_std())
        elif noise is not None:
            raw = mean + distribution.scale * noise
        else:
            raw = distribution.rsample()
        action = torch.tanh(raw)
        result = (action, tanh_log_prob(distribution, raw), value, hidden, raw)
        result = result + (mean,) if return_mean else result
        return result + (self.velocity_correction(features),) if return_velocity else result

    def evaluate(self, observation, hidden, raw, done=None, return_mean=False, return_velocity=False):
        mean, value, hidden, features = self.forward_features(observation, hidden, done)
        distribution = self.distribution(mean, features if self.sde else None)
        result = (tanh_log_prob(distribution, raw), value, distribution.entropy().sum(-1), hidden)
        result = result + (mean,) if return_mean else result
        return result + (self.velocity_correction(features),) if return_velocity else result


VELOCITY_PRIOR_SLOTS = slice(-12, -10)


def velocity_prior(raw_observation):
    return raw_observation[..., VELOCITY_PRIOR_SLOTS] * 2


def velocity_estimate(raw_observation, correction):
    return velocity_prior(raw_observation) + correction


def tanh_log_prob(distribution, raw):
    correction = 2 * (math.log(2.) - raw - torch.nn.functional.softplus(-2 * raw))
    return (distribution.log_prob(raw) - correction).sum(-1)


def matched_width(latent=LATENT):
    target = 3 * (latent * latent + latent * latent + 2 * latent)
    best, best_error = latent, float('inf')
    for width in range(latent // 2, 8 * latent):
        count = (latent * width + width) + (width * width + width) + (width * latent + latent)
        error = abs(count - target)
        if error < best_error:
            best, best_error = width, error
    return best


def parameter_counts(policy):
    trunk = sum(p.numel() for p in policy.trunk.parameters())
    return dict(kind=policy.kind, total=sum(p.numel() for p in policy.parameters()),
                encoder=sum(p.numel() for p in policy.encoder.parameters()),
                trunk=trunk, heads=sum(p.numel() for p in policy.heads.parameters()))


def build(kind, config=None):
    config = config or {}
    return Policy(kind, latent=config.get('latent', LATENT),
                  feedforward_width=config.get('feedforward_width'),
                  observation=observation_module.from_config(config),
                  encoder=config.get('encoder', 'legacy'),
                  memoryless=config.get('gru_memoryless', False),
                  feedforward_layers=config.get('feedforward_layers', 3),
                  log_std_init=config.get('log_std_init'),
                  sde=config.get('gsde_sample_steps') is not None,
                  velocity_head=bool(config.get('velocity_head', False)))
