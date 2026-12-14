import numpy as np

from scenes import CEILING

GRID_SPACING = 0.10
SENSOR_HZ = 23.0


def _grid(scene, spacing, body):
    altitude = getattr(scene, 'flight_altitude', 1.5)
    cache = getattr(scene, '_reachability_cache', None)
    if (cache is not None and cache['spacing'] == spacing and cache['body'] == body
            and cache['altitude'] == altitude):
        return cache
    x0, x1, y0, y1 = scene.room
    xs = np.arange(x0, x1 + 1e-9, spacing)
    ys = np.arange(y0, y1 + 1e-9, spacing)
    xx, yy = np.meshgrid(xs, ys, indexing='ij')
    points = np.stack([xx, yy, np.full_like(xx, altitude)], axis=-1)
    free = np.minimum.reduce([xx - x0, x1 - xx, yy - y0, y1 - yy]) >= body
    free &= min(altitude, CEILING - altitude) >= body
    for center, half in scene.solids:
        distance = np.linalg.norm(np.maximum(np.abs(points - np.asarray(center)) - np.asarray(half), 0), axis=-1)
        free &= distance >= body
    try:
        from scipy import ndimage
        labels, _ = ndimage.label(free)          # 4-connectivity, C speed
    except Exception:
        labels = _label_fallback(free)
    cache = dict(spacing=spacing, body=body, altitude=altitude, xs=xs, ys=ys, free=free, labels=labels)
    scene._reachability_cache = cache
    return cache


def _label_fallback(free):
    from collections import deque
    labels = np.zeros(free.shape, np.int32)
    current = 0
    for seed in zip(*np.nonzero(free)):
        if labels[seed]:
            continue
        current += 1
        labels[seed] = current
        queue = deque([seed])
        while queue:
            i, j = queue.popleft()
            for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if (0 <= ni < free.shape[0] and 0 <= nj < free.shape[1]
                        and free[ni, nj] and not labels[ni, nj]):
                    labels[ni, nj] = current
                    queue.append((ni, nj))
    return labels


def connected_region(scene, start, spacing=GRID_SPACING, body=None):
    if body is None:
        from toothpick import radius
        body = radius('nominal')
    grid = _grid(scene, spacing, body)
    xs, ys, labels = grid['xs'], grid['ys'], grid['labels']
    physical_start = [float(start[0]), float(start[1]), grid['altitude']]
    if scene.clearance(physical_start) < body:
        return xs, ys, np.zeros_like(labels, bool)
    i = int(np.argmin(np.abs(xs - float(start[0]))))
    j = int(np.argmin(np.abs(ys - float(start[1]))))
    if not labels[i, j]:
        free_cells = np.argwhere(labels > 0)
        if not len(free_cells):
            return xs, ys, np.zeros_like(labels, bool)
        distances = ((xs[free_cells[:, 0]] - float(start[0])) ** 2
                     + (ys[free_cells[:, 1]] - float(start[1])) ** 2)
        found = False
        for candidate in np.argsort(distances):
            if distances[candidate] > 2 * spacing ** 2:
                break
            ni, nj = free_cells[candidate]
            target = np.array([xs[ni], ys[nj], grid['altitude']])
            if all(scene.clearance(p) >= body for p in np.linspace(physical_start, target, 21)):
                i, j = ni, nj
                found = True
                break
        if not found:
            return xs, ys, np.zeros_like(labels, bool)
    return xs, ys, labels == labels[i, j]


def geometric_reach(scene, start, heading, spacing=GRID_SPACING, body=None):
    xs, ys, region = connected_region(scene, start, spacing, body)
    if not region.any():
        return 0.0
    projection = np.add.outer((xs - float(start[0])) * np.cos(heading),
                              (ys - float(start[1])) * np.sin(heading))
    return float(max(projection[region].max(), 0.0))


def schedule_integral(base_value, changes, budget_seconds, dt=1.0 / SENSOR_HZ):
    schedule = [(float(t), float(v)) for t, v, _ in (changes or ())]
    total, time = 0.0, 0.0
    while time < budget_seconds - 1e-9:
        value = base_value
        for at, segment in schedule:
            if time + 1e-9 >= at:
                value = segment
        total += abs(value) * min(dt, budget_seconds - time)
        time += dt
    return total


def waypoint_path_length(start, waypoints):
    points = [np.asarray(start, float)[:2]] + [np.asarray(w, float)[:2] for w in waypoints]
    return float(sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:])))
