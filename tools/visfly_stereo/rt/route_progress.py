import numpy as np

from scenes import CEILING


class RouteDistance:
    def __init__(self, scene, body, targets):
        if scene.family != 'fork_task':
            raise ValueError('route_distance is currently validated only for fork_task scenes')
        self.body = float(body)
        if not np.isfinite(self.body) or self.body <= 0:
            raise ValueError('route body radius must be positive and finite')
        self.room = np.asarray(scene.room, float)
        centers = np.asarray([c for c, _ in scene.solids], float)
        halves = np.asarray([h for _, h in scene.solids], float)
        if (not len(centers) or np.any(centers[:, 2] - halves[:, 2] > 0)
                or np.any(centers[:, 2] + halves[:, 2] < CEILING)):
            raise ValueError('route_distance requires full-height divider solids')
        self.low, self.high = centers[:, :2] - halves[:, :2], centers[:, :2] + halves[:, :2]
        self.corners = np.stack([self.low, self.high,
                                 np.stack([self.low[:, 0], self.high[:, 1]], -1),
                                 np.stack([self.high[:, 0], self.low[:, 1]], -1)], axis=1)
        offset = self.body + 1e-6
        candidates = np.concatenate([centers[:, :2] + (halves[:, :2] + offset) * sign
                                     for sign in ((-1, -1), (-1, 1), (1, -1), (1, 1))])
        nodes = candidates[self.visible(candidates, candidates)]
        self.nodes = np.unique(nodes, axis=0)
        n = len(self.nodes)
        if not n:
            raise ValueError('No free route graph corners')
        a = np.repeat(self.nodes, n, axis=0)
        b = np.tile(self.nodes, (n, 1))
        graph = np.where(self.visible(a, b), np.linalg.norm(a - b, axis=1), np.inf).reshape(n, n)
        for k in range(n):
            graph = np.minimum(graph, graph[:, k, None] + graph[None, k, :])
        self.targets = np.asarray(targets, float)[:, :2]
        self.costs = []
        for target in self.targets:
            edges = np.where(self.visible(self.nodes, target), np.linalg.norm(self.nodes - target, axis=1), np.inf)
            self.costs.append(np.min(graph + edges[None, :], axis=1))
        self.costs = np.asarray(self.costs)

    def visible(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
        a, b = a.reshape(-1, 2), b.reshape(-1, 2)
        room_low = self.room[[0, 2]] + self.body
        room_high = self.room[[1, 3]] - self.body
        valid = ((a >= room_low) & (a <= room_high) & (b >= room_low) & (b <= room_high)).all(axis=1)
        delta = b - a
        aa, dd = a[:, None, :], delta[:, None, :]
        parallel = np.abs(dd) < 1e-15
        safe = np.where(parallel, 1., dd)
        t1, t2 = (self.low - aa) / safe, (self.high - aa) / safe
        lo = np.where(parallel, -np.inf, np.minimum(t1, t2)).max(axis=-1)
        hi = np.where(parallel, np.inf, np.maximum(t1, t2)).min(axis=-1)
        outside_parallel = (parallel & ((aa < self.low) | (aa > self.high))).any(axis=-1)
        intersects = ~outside_parallel & (np.maximum(lo, 0.) <= np.minimum(hi, 1.))
        endpoint_distances = []
        for point in (a, b):
            gap = np.maximum(np.maximum(self.low - point[:, None, :], point[:, None, :] - self.high), 0.)
            endpoint_distances.append(np.sum(gap * gap, axis=-1))
        rel = self.corners[None, :, :, :] - a[:, None, None, :]
        length2 = np.sum(delta * delta, axis=-1)
        t = np.clip(np.sum(rel * delta[:, None, None, :], axis=-1) / np.maximum(length2[:, None, None], 1e-30), 0., 1.)
        gap = rel - t[..., None] * delta[:, None, None, :]
        corner_distance = np.sum(gap * gap, axis=-1).min(axis=-1)
        distance2 = np.minimum(np.minimum(*endpoint_distances), corner_distance)
        return valid & (~intersects & (distance2 >= self.body ** 2 - 1e-12)).all(axis=-1)

    def distance(self, position, index):
        point = np.asarray(position, float)[:2]
        target = self.targets[index]
        candidates = np.vstack([target, self.nodes])
        costs = np.r_[0., self.costs[index]]
        lengths = np.linalg.norm(candidates - point, axis=1) + costs
        value = float(np.min(np.where(self.visible(point, candidates), lengths, np.inf)))
        if not np.isfinite(value):
            raise ValueError(f'No collision-free reward route at {point.tolist()} to waypoint {index}')
        return value

    def progress(self, before, after, index, active=True, collided=False, arrival_radius=0.):
        if collided:
            return 0.
        change = (max(0., self.distance(before, index) - arrival_radius)
                  - max(0., self.distance(after, index) - arrival_radius))
        return change if active else min(0., change)
