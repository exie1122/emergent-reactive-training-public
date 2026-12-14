"""CPU-only checks with random weights and synthetic observations."""
import json
from pathlib import Path

import torch

import forest_task
import models
import observation
import ppo
from normalizer import RunningNormalizer


@torch.no_grad()
def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    configs = sorted((Path(__file__).resolve().parents[3] / 'configs').glob('*.json'))
    assert configs
    for path in configs:
        observation.from_config(json.loads(path.read_text()))

    recurrent = models.Policy().eval()
    control = models.Policy(memoryless=True).eval()
    control.load_state_dict(recurrent.state_dict())
    inputs = torch.randn(2, observation.dimension())
    zero = recurrent.initial_hidden(2, 'cpu')
    prior = torch.randn_like(zero)
    baseline = recurrent(inputs, zero)[0]
    torch.testing.assert_close(control(inputs, prior)[0], baseline)
    torch.testing.assert_close(recurrent(inputs, prior, torch.ones(2))[0], baseline)
    assert not torch.allclose(recurrent(inputs, prior)[0], baseline)

    normalizer = RunningNormalizer()
    assert normalizer(inputs.numpy()).shape == tuple(inputs.shape)
    rollout = ppo.Rollout(2, 2, inputs.shape[1], 2, recurrent.latent, 'cpu')
    rollout.rewards.fill_(1)
    rollout.values.zero_()
    rollout.terminated.zero_()
    rollout.truncated.zero_()
    rollout.bootstrap.zero_()
    _, returns = rollout.compute_returns(torch.zeros(2), 1., 1.)
    torch.testing.assert_close(returns, torch.tensor([[2., 2.], [1., 1.]]))

    seed = forest_task.RANGES['dev'][0]
    scene = forest_task.make_case(seed, stand='doghair')['scene']
    assert scene['trunk_count'] > 0
    print(f"Passed policy, return and forest checks with {len(configs)} configuration files.")


if __name__ == '__main__':
    main()
