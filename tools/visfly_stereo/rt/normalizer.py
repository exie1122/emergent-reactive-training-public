import numpy as np

from models import OBSERVATION_DIM


class RunningNormalizer:
    def __init__(self, dim=OBSERVATION_DIM, clip=10.0):
        self.mean = np.zeros(dim, np.float64)
        self.var = np.ones(dim, np.float64)
        self.count = 1e-4
        self.clip = clip
        self.frozen = False

    def update(self, batch):
        if self.frozen:
            return
        batch = np.asarray(batch, np.float64).reshape(-1, self.mean.shape[0])
        count = batch.shape[0]
        mean, var = batch.mean(0), batch.var(0)
        delta = mean - self.mean
        total = self.count + count
        self.mean += delta * count / total
        m_a = self.var * self.count
        m_b = var * count
        self.var = (m_a + m_b + delta ** 2 * self.count * count / total) / total
        self.count = total

    def __call__(self, batch):
        normalized = (np.asarray(batch, np.float32) - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(normalized, -self.clip, self.clip).astype(np.float32)

    def state_dict(self):
        return dict(mean=self.mean.tolist(), var=self.var.tolist(),
                    count=float(self.count), clip=self.clip, frozen=self.frozen)

    def load_state_dict(self, state):
        self.mean = np.asarray(state['mean'], np.float64)
        self.var = np.asarray(state['var'], np.float64)
        self.count = float(state['count'])
        self.clip = float(state['clip'])
        self.frozen = bool(state.get('frozen', False))
