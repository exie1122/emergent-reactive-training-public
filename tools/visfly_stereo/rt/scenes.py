import copy
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image

REPO = Path(__file__).resolve().parents[3]

SCENE_ROOT = Path(REPO) / 'runs' / 'rt_scenes'
FAMILIES = ('room', 'corridor')
SANITY_FAMILIES = ('empty_room',)
ALIASING_FAMILIES = ('aliased_wall',)
OFFICE_FAMILIES = ('office',)
ALL_FAMILIES = FAMILIES + SANITY_FAMILIES + ALIASING_FAMILIES + OFFICE_FAMILIES
TEXTURES = ('rich', 'low_contrast', 'repeated')

SPLITS = dict(train=(0, 4000), dev=(100000, 100400), holdout=(200000, 200400))
APPEARANCE_OFFSET = 500000
NOISE_OFFSET = 900000

CEILING = 3.0
WALL = 0.2


def split_seeds(split):
    low, high = SPLITS[split]
    return range(low, high)


def box_distance(point, center, half):
    delta = np.abs(np.asarray(point, np.float64) - center) - half
    return float(np.linalg.norm(np.maximum(delta, 0.)))


class Scene:
    def __init__(self, family, geometry_seed, appearance_seed, room, solids,
                 start, waypoints, texture_walls, texture_obstacles, stripe_period_m, extra):
        self.family = family
        self.geometry_seed = int(geometry_seed)
        self.appearance_seed = int(appearance_seed)
        self.room = room                      # (x0, x1, y0, y1) interior of the shell
        self.solids = solids                  # [(center xyz, half-extent xyz), ...]
        self.start = np.asarray(start, np.float64)
        self.waypoints = [np.asarray(w, np.float64) for w in waypoints]
        self.texture_walls = texture_walls
        self.texture_obstacles = texture_obstacles
        self.stripe_period_m = stripe_period_m
        self.extra = extra

    @property
    def key(self):
        payload = json.dumps(self.record(), sort_keys=True).encode()
        return f'{self.family}_{hashlib.sha256(payload).hexdigest()[:16]}'

    def clearance(self, position):
        x, y, z = (float(v) for v in np.asarray(position)[:3])
        x0, x1, y0, y1 = self.room
        distances = [x - x0, x1 - x, y - y0, y1 - y, z, CEILING - z]
        for center, half in self.solids:
            distances.append(box_distance((x, y, z), center, half))
        if self.extra.get('branches'):
            distances.append(self._branch_distance((x, y, z)))
        return float(min(distances))

    def _branch_distance(self, point):
        if not hasattr(self, '_capsules'):
            limit = float(self.extra.get('branch_min_diameter_m', 0.)) / 2
            rows = []
            for a, b, ra, rb in self.extra['branches']:
                if ra < limit:
                    continue
                if rb < limit:
                    t = (ra - limit) / (ra - rb)
                    b, rb = [a[i] + t * (b[i] - a[i]) for i in range(3)], limit
                rows.append(list(a) + list(b) + [ra, rb])
            arr = np.array(rows, np.float64).reshape(-1, 8)
            self._capsules = (arr[:, :3], arr[:, 3:6] - arr[:, :3], arr[:, 6], arr[:, 7])
        a, ab, ra, rb = self._capsules
        if not len(a):
            return float('inf')
        p = np.asarray(point, np.float64)
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
        distance = np.linalg.norm(a + t[:, None] * ab - p, axis=1) - (ra + t * (rb - ra))
        return float(max(distance.min(), 0.))

    def record(self):
        return dict(family=self.family, geometry_seed=self.geometry_seed,
                    appearance_seed=self.appearance_seed, room=list(self.room),
                    solids=[[list(c), list(h)] for c, h in self.solids],
                    start=self.start.tolist(), waypoints=[w.tolist() for w in self.waypoints],
                    texture_walls=self.texture_walls, texture_obstacles=self.texture_obstacles,
                    stripe_period_m=self.stripe_period_m, **self.extra)

    @classmethod
    def from_record(cls, record):
        fields = ('family', 'geometry_seed', 'appearance_seed', 'room', 'solids',
                  'start', 'waypoints', 'texture_walls', 'texture_obstacles', 'stripe_period_m')
        values = {k: record[k] for k in fields}
        values['solids'] = [(np.asarray(c), np.asarray(h)) for c, h in record['solids']]
        return cls(**values, extra={k: v for k, v in record.items() if k not in fields})

    def with_render_hidden(self, indices):
        record = self.record()
        record['render_hidden'] = list(indices)
        return Scene.from_record(record)


def _texture(kind, rng, stripe_period_px):
    if kind == 'rich':
        tile = rng.integers(35, 220, (96, 96), dtype=np.uint8)
        return cv2.GaussianBlur(tile, (3, 3), .55)
    if kind == 'low_contrast':
        tile = 128 + rng.normal(0, 1.6, (96, 96))
        return cv2.GaussianBlur(np.clip(tile, 0, 255).astype(np.uint8), (5, 5), 1.3)
    if kind == 'low_contrast_mild':
        tile = 128 + rng.normal(0, 6.0, (96, 96))
        return cv2.GaussianBlur(np.clip(tile, 0, 255).astype(np.uint8), (5, 5), 1.3)
    if kind == 'repeated':
        columns = np.arange(96, dtype=np.float32)
        stripes = 96 + 92 * np.sin(2 * np.pi * columns / max(stripe_period_px, 2.))
        tile = np.repeat(stripes[None, :], 96, axis=0)
        tile += rng.normal(0, 1.2, tile.shape)     # a trace of noise, still ambiguous
        return np.clip(tile, 0, 255).astype(np.uint8)
    raise ValueError(kind)


def _mesh(extent, center, texture, uv_scale):
    mesh = trimesh.creation.box(extents=[extent[1], extent[2], extent[0]])
    mesh.apply_translation([-center[1], center[2], -center[0]])
    mesh.unmerge_vertices()
    uv = np.zeros((len(mesh.vertices), 2))
    for face, normal in zip(mesh.faces, mesh.face_normals):
        axes = [a for a in range(3) if a != np.argmax(np.abs(normal))]
        uv[face] = mesh.vertices[face][:, axes] / uv_scale
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, image=texture)
    return mesh


WAYPOINT_CLEARANCE = 0.35


def _blocks_waypoint(center, half, waypoints):
    return any(box_distance(np.asarray(w, float), center, half) < WAYPOINT_CLEARANCE
               for w in waypoints)


def _room_scene(rng):
    length = float(rng.uniform(7.0, 9.0))
    width = float(rng.uniform(5.0, 6.5))
    partition_x = float(rng.uniform(3.2, 4.6))
    gap = float(rng.uniform(1.1, 1.7))
    gap_y = float(rng.uniform(-1.2, 1.2))
    room = (-0.5, length, -width / 2, width / 2)
    solids = []
    low, high = gap_y - gap / 2, gap_y + gap / 2
    for a, b in ((-width / 2, low), (high, width / 2)):
        if b - a > 0.05:
            solids.append((np.array([partition_x, (a + b) / 2, CEILING / 2]),
                           np.array([WALL / 2, (b - a) / 2, CEILING / 2])))
    start = np.array([0., float(rng.uniform(-0.6, 0.6)), 1.5])
    goal_y = float(np.clip(gap_y + rng.uniform(-0.9, 0.9), -width / 2 + 0.9, width / 2 - 0.9))
    waypoints = [np.array([partition_x, gap_y, 1.5]), np.array([length - 0.8, goal_y, 1.5])]
    obstacles = []
    for _ in range(int(rng.integers(2, 5))):
        for _attempt in range(30):
            cx = float(rng.uniform(0.9, length - 0.7))
            cy = float(rng.uniform(-width / 2 + 0.5, width / 2 - 0.5))
            half = np.array([rng.uniform(.18, .45), rng.uniform(.18, .45), rng.uniform(.4, 1.5)])
            if abs(cx - partition_x) < half[0] + 0.7:
                continue                                   # keep the doorway approach clear
            if cx < 1.1 and abs(cy) < 0.8:
                continue                                   # keep the start clear
            if any(abs(cx - c[0]) < half[0] + h[0] + .35 and abs(cy - c[1]) < half[1] + h[1] + .35
                   for c, h in obstacles):
                continue
            center = np.array([cx, cy, float(half[2])])
            if _blocks_waypoint(center, half, waypoints):
                continue
            obstacles.append((center, half))
            break
    solids += obstacles
    extra = dict(room_length_m=length, room_width_m=width, partition_x_m=partition_x,
                 doorway_gap_m=gap, doorway_y_m=gap_y, obstacle_count=len(obstacles))
    return room, solids, start, waypoints, extra


def _empty_room_scene(rng):
    length = float(rng.uniform(8.0, 10.0))
    width = float(rng.uniform(5.0, 6.5))
    room = (-0.5, length, -width / 2, width / 2)
    start = np.array([0., float(rng.uniform(-0.6, 0.6)), 1.5])
    waypoints = [np.array([length - 1.0, float(rng.uniform(-1.2, 1.2)), 1.5])]
    return room, [], start, waypoints, dict(room_length_m=length, room_width_m=width,
                                            obstacle_count=0)


def _aliased_wall_scene(rng, variant=None):
    variant = variant or ('near' if rng.random() < .5 else 'far')
    corridor = float(rng.uniform(1.6, 2.2))
    half = corridor / 2
    wall_x = float(rng.uniform(2.6, 3.6))
    length = wall_x + (0.6 if variant == 'near' else float(rng.uniform(8.5, 10.0)))
    width = float(rng.uniform(4.5, 6.0))
    room = (-0.5, length, -width / 2, width / 2)
    solids = []

    def fill(x0, x1, y0, y1, z0=0., z1=CEILING):
        if x1 - x0 < 0.05 or y1 - y0 < 0.05:
            return None
        return (np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]),
                np.array([(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2]))

    for block in (fill(-0.5, length, half, width / 2), fill(-0.5, length, -width / 2, -half)):
        if block is not None:
            solids.append(block)
    if variant == 'near':
        block = fill(wall_x, wall_x + 0.25, -half, half, 0., 2.4)
        if block is not None:
            solids.append(block)
    start = np.array([0., float(rng.uniform(-.15, .15)) * half, 1.5])
    goal_x = wall_x - 0.55 if variant == 'near' else min(wall_x + 3.0, length - 0.8)
    waypoints = [np.array([goal_x, 0., 1.5])]
    extra = dict(room_length_m=length, room_width_m=width, corridor_width_m=corridor,
                 wall_x_m=wall_x, aliasing_variant=variant,
                 blocked=variant == 'near')
    return room, solids, start, waypoints, extra


def aliased_wall_pair(geometry_seed, appearance_seed=None):
    scenes = []
    for variant in ('near', 'far'):
        scene = make_scene('aliased_wall', geometry_seed, appearance_seed,
                           texture_walls='low_contrast', texture_obstacles='rich')
        room, solids, start, waypoints, extra = _aliased_wall_scene(
            np.random.default_rng(geometry_seed), variant=variant)
        scene.room, scene.solids, scene.start = room, solids, start
        scene.waypoints, scene.extra = waypoints, extra
        scenes.append(scene)
    return scenes


def _corridor_scene(rng):
    length = float(rng.uniform(7.0, 9.0))
    width = float(rng.uniform(5.5, 7.0))
    corridor = float(rng.uniform(1.5, 2.1))
    half_corridor = corridor / 2
    turn_x = float(rng.uniform(3.5, 5.0))
    side = 1. if rng.random() < .5 else -1.
    room = (-0.5, length, -width / 2, width / 2)

    def fill(x_low, x_high, y_low, y_high):
        if x_high - x_low < 0.05 or y_high - y_low < 0.05:
            return None
        return (np.array([(x_low + x_high) / 2, (y_low + y_high) / 2, CEILING / 2]),
                np.array([(x_high - x_low) / 2, (y_high - y_low) / 2, CEILING / 2]))

    junction_end = turn_x + corridor
    blocks = [fill(-0.5, turn_x, half_corridor, width / 2),
              fill(-0.5, turn_x, -width / 2, -half_corridor),
              fill(junction_end, length, -width / 2, width / 2)]
    blocks.append(fill(turn_x, junction_end, -width / 2, -half_corridor) if side > 0
                  else fill(turn_x, junction_end, half_corridor, width / 2))
    solids = [b for b in blocks if b is not None]
    start = np.array([0., float(rng.uniform(-.25, .25)) * (corridor / 2), 1.5])
    corner = np.array([turn_x + half_corridor, 0., 1.5])
    goal = np.array([turn_x + half_corridor, side * (width / 2 - 0.9), 1.5])
    occluder = False
    if rng.random() < .6:
        for _attempt in range(20):
            half = np.array([rng.uniform(.16, .30), rng.uniform(.16, .30), rng.uniform(.35, .9)])
            cx = float(rng.uniform(turn_x + .25, junction_end - .25))
            cy = float(side * rng.uniform(half_corridor + .45, width / 2 - .75))
            center = np.array([cx, cy, float(half[2])])
            if _blocks_waypoint(center, half, [corner, goal]):
                continue
            solids.append((center, half))
            occluder = True
            break
    extra = dict(room_length_m=length, room_width_m=width, corridor_width_m=corridor,
                 turn_x_m=turn_x, turn_side=int(side), has_occluder=occluder)
    return room, solids, start, [corner, goal], extra


AISLE_HALF_WIDTH = 0.40
OFFICE_START_CLEAR = 1.2


def _box(x0, x1, y0, y1, z0, z1):
    return (np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]),
            np.array([(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2]))


def _pole(x, y, diameter, z0, z1):
    r = diameter / 2
    return _box(x - r, x + r, y - r, y + r, z0, z1)


def _desk(x0, x1, y0, y1, back):
    parts = [_box(x0, x1, y0, y1, .72, .75),
             _box(x0, x0 + .03, y0, y1, 0., .72), _box(x1 - .03, x1, y0, y1, 0., .72)]
    edge = y1 - .12 if back > 0 else y0 + .12
    mid = (x0 + x1) / 2
    parts.append(_box(mid - .28, mid + .28, edge - .025, edge + .025, .85, 1.2))
    return parts


def _transform(parts, cx, cy, rotate):
    placed = []
    for center, half in parts:
        if rotate:
            center, half = center[[1, 0, 2]], half[[1, 0, 2]]
        placed.append((center + np.array([cx, cy, 0.]), half.copy()))
    return placed


def _footprint(parts):
    low = np.min([c[:2] - h[:2] for c, h in parts], axis=0)
    high = np.max([c[:2] + h[:2] for c, h in parts], axis=0)
    return low, high


def _rect_distance(point, low, high):
    return float(np.linalg.norm(np.maximum(np.maximum(low - point, point - high), 0.)))


def _office_aisle(scene, goal):
    import reachability
    xs, ys, region = reachability.connected_region(scene, scene.start, body=AISLE_HALF_WIDTH)
    cell = lambda p: (int(np.argmin(np.abs(xs - p[0]))), int(np.argmin(np.abs(ys - p[1]))))
    if not region[cell(scene.start)] or not region[cell(goal)]:
        return None
    return xs, ys, region, cell


def _clearances(scene, points):
    points = np.asarray(points, float)
    x0, x1, y0, y1 = scene.room
    distances = [points[:, 0] - x0, x1 - points[:, 0], points[:, 1] - y0, y1 - points[:, 1],
                 points[:, 2], CEILING - points[:, 2]]
    for center, half in scene.solids:
        delta = np.maximum(np.abs(points - center) - half, 0.)
        distances.append(np.linalg.norm(delta, axis=1))
    return np.min(distances, axis=0)


def _office_route(scene, goal):
    from collections import deque
    aisle = _office_aisle(scene, goal)
    if aisle is None:
        return None
    xs, ys, region, cell = aisle
    start, end = cell(scene.start), cell(goal)
    previous = {start: None}
    queue = deque([start])
    while queue and end not in previous:
        i, j = queue.popleft()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                n = (i + di, j + dj)
                if (n not in previous and 0 <= n[0] < len(xs) and 0 <= n[1] < len(ys)
                        and region[n]):
                    previous[n] = (i, j)
                    queue.append(n)
    if end not in previous:
        return None
    path, node = [], end
    while node is not None:
        path.append(np.array([xs[node[0]], ys[node[1]], scene.start[2]]))
        node = previous[node]
    path = [scene.start.copy()] + path[::-1][1:-1] + [np.asarray(goal, float)]

    def clear(a, b):
        steps = max(int(np.linalg.norm(b - a) / .05), 1)
        return bool(np.all(_clearances(scene, np.linspace(a, b, steps + 1))
                           >= WAYPOINT_CLEARANCE + .02))

    corners, i = [], 0
    while i < len(path) - 1:
        j = i + 1
        while j < len(path) - 1 and clear(path[i], path[j + 1]):
            j += 1
        if j < len(path) - 1:
            corners.append(path[j])
        i = j
    pruned = True
    while pruned:
        pruned = False
        points = [path[0]] + corners + [path[-1]]
        for k in range(1, len(points) - 1):
            if clear(points[k - 1], points[k + 1]):
                del corners[k - 1]
                pruned = True
                break
    return corners


def _office_scene(rng):
    length = float(rng.uniform(9.0, 12.0))
    width = float(rng.uniform(6.0, 8.0))
    room = (-0.5, length, -width / 2, width / 2)
    start = np.array([0., float(rng.uniform(-0.5, 0.5)), 1.5])
    goal = np.array([length - 0.9, float(rng.uniform(-width / 2 + 1.0, width / 2 - 1.0)), 1.5])
    solids, footprints, counts = [], [], {}
    wall_y = width / 2

    def try_place(kind, parts, gap):
        low, high = _footprint(parts)
        if _rect_distance(start[:2], low, high) < OFFICE_START_CLEAR:
            return False
        if _rect_distance(goal[:2], low, high) < WAYPOINT_CLEARANCE + .45:
            return False
        if low[0] < room[0] or high[0] > room[1] or low[1] < room[2] or high[1] > room[3]:
            return False
        for other_low, other_high, other_gap in footprints:
            margin = max(gap, other_gap)
            if np.all(low < other_high + margin) and np.all(high > other_low - margin):
                return False
        trial = Scene('office', 0, 0, room, solids + parts, start, [goal], 'rich', 'rich', .14, {})
        trial.flight_altitude = float(start[2])
        if _office_aisle(trial, goal) is None:
            return False
        solids.extend(parts)
        footprints.append((low, high, gap))
        counts[kind] = counts.get(kind, 0) + 1
        return True

    def attempts(kind, count, make, gap, tries=25):
        for _ in range(count):
            for _attempt in range(tries):
                if try_place(kind, make(), gap):
                    break

    def against_wall(depth, along, height):
        side = 1. if rng.random() < .5 else -1.
        x = float(rng.uniform(1.0, length - along - 0.3))
        y0, y1 = (wall_y - depth, wall_y) if side > 0 else (-wall_y, -wall_y + depth)
        return [_box(x, x + along, y0, y1, 0., height)]

    attempts('bookcase', int(rng.integers(1, 5)),
             lambda: against_wall(float(rng.uniform(.30, .40)), float(rng.uniform(.8, 1.2)),
                                  float(rng.uniform(1.8, 2.2))), gap=0.)
    attempts('filing_cabinet', int(rng.integers(0, 3)),
             lambda: against_wall(.60, .45, float(rng.uniform(1.0, 1.35))), gap=0.)

    def wall_workstation():
        side = 1. if rng.random() < .5 else -1.
        depth, desk = float(rng.uniform(.6, .75)), float(rng.uniform(1.2, 1.6))
        panel_length = float(rng.uniform(1.2, 2.2))
        x = float(rng.uniform(1.5, length - desk - 1.0))
        flip = 1. if rng.random() < .5 else -1.
        parts = _desk(0., desk, -depth, 0., back=1)
        parts.append(_box(-.03, .03, -panel_length, 0., 0., float(rng.uniform(1.5, 1.7))))
        placed = []
        for center, half in parts:
            c = center.copy()
            c[0] = x + (c[0] if flip > 0 else desk - c[0])
            c[1] = side * (wall_y + c[1])
            placed.append((c, half.copy()))
        return placed

    attempts('wall_workstation', int(rng.integers(1, 5)), wall_workstation, gap=.05)

    def column():
        size = float(rng.uniform(.4, .6))
        x = float(rng.choice(np.arange(3.0, length - 1.5, 3.0)))
        y = float(rng.choice([-width / 4, 0., width / 4]))
        return [_box(x - size / 2, x + size / 2, y - size / 2, y + size / 2, 0., CEILING)]

    attempts('column', int(rng.integers(0, 3)), column, gap=.5, tries=6)

    def island():
        spine, depth = float(rng.uniform(2.4, 3.2)), float(rng.uniform(.6, .75))
        parts = _desk(-spine / 2, spine / 2, .03, .03 + depth, back=-1)
        parts += _desk(-spine / 2, spine / 2, -.03 - depth, -.03, back=1)
        parts.append(_box(-spine / 2, spine / 2, -.03, .03, 0., float(rng.uniform(1.1, 1.6))))
        cx = float(rng.uniform(2.5, length - 2.0))
        cy = float(rng.uniform(-width / 2 + 1.5, width / 2 - 1.5))
        return _transform(parts, cx, cy, rotate=rng.random() < .5)

    attempts('desk_island', int(rng.integers(0, 3)), island, gap=.8)

    def free_spot(margin=0.6):
        return (float(rng.uniform(1.0, length - 0.5)),
                float(rng.uniform(-wall_y + margin, wall_y - margin)))

    def floor_lamp():
        x, y = free_spot()
        top = float(rng.uniform(1.45, 1.75))
        return [_box(x - .13, x + .13, y - .13, y + .13, 0., .03), _pole(x, y, .03, .03, top - .3),
                _box(x - .18, x + .18, y - .18, y + .18, top - .3, top)]

    def coat_stand():
        x, y = free_spot()
        return [_box(x - .2, x + .2, y - .2, y + .2, 0., .04),
                _pole(x, y, .04, .04, float(rng.uniform(1.7, 1.8)))]

    def plant():
        x, y = free_spot(.4)
        top = float(rng.uniform(1.3, 1.8))
        return [_box(x - .18, x + .18, y - .18, y + .18, 0., .4),
                _box(x - .27, x + .27, y - .27, y + .27, .4, top)]

    def whiteboard():
        x, y = free_spot(1.0)
        board = float(rng.uniform(1.2, 1.8))
        parts = [_box(-.015, .015, -board / 2, board / 2, .9, 1.9),
                 _pole(0., -board / 2 - .02, .03, 0., 1.9), _pole(0., board / 2 + .02, .03, 0., 1.9)]
        return _transform(parts, x, y, rotate=rng.random() < .3)

    attempts('floor_lamp', int(rng.integers(0, 3)), floor_lamp, gap=.3)
    attempts('coat_stand', int(rng.integers(0, 2)), coat_stand, gap=.3)
    attempts('plant', int(rng.integers(0, 4)), plant, gap=.3)
    attempts('whiteboard', int(rng.integers(0, 2)), whiteboard, gap=.5)

    scene = Scene('office', 0, 0, room, solids, start, [goal], 'rich', 'rich', .14, {})
    scene.flight_altitude = float(start[2])
    route = _office_route(scene, goal)
    waypoints = [np.asarray(w, float) for w in route] + [goal]
    extra = dict(room_length_m=length, room_width_m=width, furniture=counts,
                 obstacle_count=len(footprints), route_waypoints=len(route),
                 aisle_half_width_m=AISLE_HALF_WIDTH)
    return room, solids, start, waypoints, extra


_OFFICE_LAYOUTS = {}


def make_scene(family, geometry_seed, appearance_seed=None, texture_walls=None,
               texture_obstacles=None):
    assert family in ALL_FAMILIES, family
    geometry_rng = np.random.default_rng(geometry_seed)
    appearance_seed = int(APPEARANCE_OFFSET + geometry_seed if appearance_seed is None else appearance_seed)
    appearance_rng = np.random.default_rng(appearance_seed)
    builder = dict(room=_room_scene, corridor=_corridor_scene, empty_room=_empty_room_scene,
                   aliased_wall=_aliased_wall_scene, office=_office_scene)[family]
    if family == 'office':
        if geometry_seed not in _OFFICE_LAYOUTS:
            _OFFICE_LAYOUTS[geometry_seed] = builder(geometry_rng)
        room, solids, start, waypoints, extra = copy.deepcopy(_OFFICE_LAYOUTS[geometry_seed])
    else:
        room, solids, start, waypoints, extra = builder(geometry_rng)
    texture_walls = texture_walls or TEXTURES[int(appearance_rng.integers(len(TEXTURES)))]
    texture_obstacles = texture_obstacles or TEXTURES[int(appearance_rng.integers(len(TEXTURES)))]
    # Illustrative texture for the public scene generator.
    stripe_period_m = 0.20
    return Scene(family, geometry_seed, appearance_seed, room, solids, start, waypoints,
                 texture_walls, texture_obstacles, stripe_period_m, extra)


def build_assets(scene, root=None):
    folder = (SCENE_ROOT if root is None else Path(root)) / scene.key
    stage = folder / 'scene.stage_config.json'
    if stage.exists():
        return stage
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(scene.appearance_seed)
    x0, x1, y0, y1 = scene.room
    uv_scale = 0.7
    stripe_px = scene.stripe_period_m / uv_scale * 96 / 1.0
    wall_texture = Image.fromarray(np.repeat(_texture(scene.texture_walls, rng, stripe_px)[..., None], 3, axis=2))
    obstacle_texture = Image.fromarray(np.repeat(_texture(scene.texture_obstacles, rng, stripe_px)[..., None], 3, axis=2))
    mesh_scene = trimesh.Scene()
    shell = [([x1 - x0 + 2 * WALL, y1 - y0 + 2 * WALL, WALL], [(x0 + x1) / 2, (y0 + y1) / 2, -WALL / 2]),
             ([x1 - x0 + 2 * WALL, y1 - y0 + 2 * WALL, WALL], [(x0 + x1) / 2, (y0 + y1) / 2, CEILING + WALL / 2]),
             ([WALL, y1 - y0 + 2 * WALL, CEILING], [x0 - WALL / 2, (y0 + y1) / 2, CEILING / 2]),
             ([WALL, y1 - y0 + 2 * WALL, CEILING], [x1 + WALL / 2, (y0 + y1) / 2, CEILING / 2]),
             ([x1 - x0 + 2 * WALL, WALL, CEILING], [(x0 + x1) / 2, y0 - WALL / 2, CEILING / 2]),
             ([x1 - x0 + 2 * WALL, WALL, CEILING], [(x0 + x1) / 2, y1 + WALL / 2, CEILING / 2])]
    for i, (extent, center) in enumerate(shell):
        mesh_scene.add_geometry(_mesh(extent, center, wall_texture, uv_scale), node_name=f'shell{i}')
    hidden = set(scene.extra.get('render_hidden', ()) or ())
    for i, (center, half) in enumerate(scene.solids):
        if i in hidden:
            continue
        is_wall = float(half[2]) >= CEILING / 2 - 1e-6
        texture = wall_texture if is_wall else obstacle_texture
        mesh_scene.add_geometry(_mesh(2 * half, center, texture, uv_scale), node_name=f'solid{i}')
    if scene.extra.get('branches'):
        import tree_generator
        to_habitat = np.array([[0, -1, 0, 0], [0, 0, 1, 0], [-1, 0, 0, 0], [0, 0, 0, 1.]])
        for k, (a, b, ra, rb) in enumerate(scene.extra['branches']):
            tube = tree_generator.tube(a, b, ra, rb, obstacle_texture, uv_scale)
            tube.apply_transform(to_habitat)
            mesh_scene.add_geometry(tube, node_name=f'branch{k}')
    glb = folder / 'scene.glb'
    mesh_scene.export(glb)
    stage.write_text(json.dumps({'render_asset': str(glb), 'collision_asset': str(glb),
                                 'up': [0, 1, 0], 'front': [0, 0, -1], 'units_to_meters': 1.0}))
    (folder / 'scene.json').write_text(json.dumps(scene.record(), indent=2))
    return stage


def sample_scene(rng, split, families=FAMILIES, textures=None):
    seeds = split_seeds(split)
    family = families[int(rng.integers(len(families)))]
    geometry_seed = int(seeds[int(rng.integers(len(seeds)))])
    walls, obstacles = (None, None) if textures is None else textures
    appearance_seed = int(APPEARANCE_OFFSET + geometry_seed * 7 + rng.integers(1000))
    return make_scene(family, geometry_seed, appearance_seed, walls, obstacles)


if __name__ == '__main__':
    import sys
    for family in FAMILIES:
        scene = make_scene(family, 0)
        build_assets(scene)
        print(family, scene.key, json.dumps(scene.extra), scene.texture_walls, scene.texture_obstacles)
        print('  clearance at start', round(scene.clearance(scene.start), 3),
              'waypoints', [w.round(2).tolist() for w in scene.waypoints])
