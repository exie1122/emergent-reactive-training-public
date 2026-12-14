import math

import numpy as np

from scenes import CEILING, Scene

VERSION = 'forest_corridor_v2'

RANGES = dict(train=(3800000, 3804000), dev=(3900000, 3900400), holdout=(3950000, 3950400))

ROOM = (-2.0, 26.0, -4.5, 4.5)
START = (0.0, 0.0, 1.5)
TRUNK_HALF = 0.15              # 0.30 m square trunks
TRUNK_HALF_Z = CEILING / 2 - 0.02
FIELD_X = (4.0, 23.0)
FIELD_Y = (-4.0, 4.0)
RUNUP_CLEAR_M = 1.2            # no trunk within this radius of the start
REQUIRED_TRAVEL_M = 20.0
SPEEDS = (0.5, 1.0)
STEP_MARGIN = 1.4
TEXTURES = ('rich', 'low_contrast', 'repeated')
KNOWN_TEXTURES = TEXTURES + ('low_contrast_mild',)
SPACINGS = (1.25, 1.75)


def basal_area_m2_per_ha(spacing, trunk_half):
    stems_per_ha = 10000.0 / (float(spacing) ** 2)
    return stems_per_ha * math.pi * float(trunk_half) ** 2


STANDS = dict(
    doghair=dict(spacing=1.00, trunk_half=0.035),
    regen=dict(spacing=1.60, trunk_half=0.050),
    second_growth=dict(spacing=2.50, trunk_half=0.100),
    mkrf_young=dict(spacing=2.20, trunk_half=0.050),
)

BRANCH_DEFAULTS = dict(min_diameter_m=0.01, top_m=2.9, random_phase=True, require_blocked=True)
BRANCHED_EXPERIMENT = 'forest_branched_v1'


def trunks(seed, spacing, trunk_half=None, phase=0.0):
    trunk_half = TRUNK_HALF if trunk_half is None else float(trunk_half)
    rng = np.random.default_rng(seed)
    jitter = 0.25 * spacing
    solids = []
    y_first = FIELD_Y[0] + float(phase) - (spacing if phase else 0.)
    nx = int(math.floor((FIELD_X[1] - FIELD_X[0]) / spacing)) + 1
    ny = int(math.floor((FIELD_Y[1] - FIELD_Y[0]) / spacing)) + 1 + (1 if phase else 0)
    for i in range(nx):
        for j in range(ny):
            x = FIELD_X[0] + i * spacing + float(rng.uniform(-jitter, jitter))
            y = y_first + j * spacing + float(rng.uniform(-jitter, jitter))
            if not (FIELD_X[0] - spacing / 2 <= x <= FIELD_X[1] + spacing / 2):
                continue
            if not (FIELD_Y[0] <= y <= FIELD_Y[1]):
                continue
            if math.hypot(x - START[0], y - START[1]) < RUNUP_CLEAR_M + trunk_half:
                continue
            solids.append((np.array([x, y, TRUNK_HALF_Z]),
                           np.array([trunk_half, trunk_half, TRUNK_HALF_Z])))
    return solids


def max_steps_for(speed):
    from reachability import SENSOR_HZ
    return int(math.ceil(SENSOR_HZ * REQUIRED_TRAVEL_M / float(speed) * STEP_MARGIN))


def straight_line_trivial(scene_record, body_radius):
    y0 = float(scene_record['start'][1])
    for (_, cy, _), (_, hy, _) in scene_record['solids']:
        if abs(cy - y0) < hy + body_radius:
            return False
    return True


def widest_clear_lane_m(scene_record, body_radius, samples=600):
    import numpy as np
    fy = scene_record['field_y']
    ys = np.linspace(float(fy[0]), float(fy[1]), samples)
    blocked = np.zeros_like(ys, bool)
    for (_, cy, _), (_, hy, _) in scene_record['solids']:
        blocked |= np.abs(ys - cy) < hy + body_radius
    best = current = 0
    for b in blocked:
        current = 0 if b else current + 1
        best = max(best, current)
    centre_freedom = best * (ys[1] - ys[0])
    return float(centre_freedom + 2 * body_radius if centre_freedom > 0 else 0.0)


def dead_branches(seed, solids, top_m):
    import tree_generator
    out = []
    for i, (center, half) in enumerate(solids):
        tree = tree_generator.generate(int(seed) * 1000 + i)
        base = np.array([float(center[0]), float(center[1]), 0.])
        for c in tree['capsules']:
            if c['kind'] != 'dead' or max(c['a'][2], c['b'][2]) > top_m:
                continue
            a, b = np.asarray(c['a'], float), np.asarray(c['b'], float)
            direction = (b - a)[:2] / max(np.linalg.norm((b - a)[:2]), 1e-9)
            shift = np.r_[direction * (float(half[0]) * .9) - a[:2], 0.]      # start at the square trunk's surface
            out.append([(a + shift + base).tolist(), (b + shift + base).tolist(), float(c['ra']), float(c['rb'])])
    return out


def straight_line_blocked(scene, body_radius):
    start = np.asarray(scene.start, float)
    xs = np.arange(start[0], start[0] + REQUIRED_TRAVEL_M + 0.5, 0.025)
    return any(scene.clearance((x, start[1], start[2])) <= body_radius for x in xs)


def make_case(seed, spacing=SPACINGS[0], texture='rich', speed=SPEEDS[0], trunk_half=None,
              stand=None, branches=None):
    if stand is not None:
        if stand not in STANDS:
            raise ValueError(f'unknown stand {stand!r}; known are {sorted(STANDS)}')
        if trunk_half is not None:
            raise ValueError('pass stand or trunk_half, not both')
        spacing, trunk_half = STANDS[stand]['spacing'], STANDS[stand]['trunk_half']
    if texture not in KNOWN_TEXTURES:
        raise ValueError(f'unknown trunk texture {texture!r}')
    if float(spacing) <= 0 or float(speed) <= 0:
        raise ValueError('spacing and speed must be positive')
    if trunk_half is not None and float(trunk_half) <= 0:
        raise ValueError('trunk_half must be positive')
    options = dict(BRANCH_DEFAULTS, **branches) if branches is not None else None
    phase = float(np.random.default_rng([int(seed), 0xb7a2]).uniform(0, spacing)) \
        if options and options['random_phase'] else 0.
    solids = trunks(seed, float(spacing), trunk_half, phase)
    scene = Scene(VERSION, seed, 9200000 + seed, list(ROOM), solids,
                  list(START), [[START[0] + REQUIRED_TRAVEL_M, 0.0, START[2]]],
                  'rich', texture, .14,
                  dict(experiment=VERSION, spacing_m=float(spacing),
                       trunk_half_m=float(TRUNK_HALF if trunk_half is None else trunk_half),
                       stand=stand,
                       basal_area_m2_per_ha=basal_area_m2_per_ha(
                           spacing, TRUNK_HALF if trunk_half is None else trunk_half),
                       trunk_half_z_m=TRUNK_HALF_Z,
                       trunk_count=len(solids), required_travel_m=REQUIRED_TRAVEL_M,
                       field_x=list(FIELD_X), field_y=list(FIELD_Y)))
    if options:
        scene.extra.update(experiment=BRANCHED_EXPERIMENT, grid_phase_m=phase,
                           branches=dead_branches(seed, solids, options['top_m']),
                           branch_min_diameter_m=float(options['min_diameter_m']))
        if options['require_blocked']:
            from toothpick import radius
            if not straight_line_blocked(scene, radius('nominal')):
                return None
    return dict(
        scene=scene.record(),
        guidance=dict(mode='constant_direction', speed=float(speed), direction_mode='start_heading',
                      travel_distance=REQUIRED_TRAVEL_M),
        start_yaw=0.0, noise_seed=12200000 + seed, pair_id=seed,
        max_steps=max_steps_for(speed),
        condition=dict(texture=texture, spacing_m=float(spacing), speed_mps=float(speed),
                       version=VERSION))


BC_SPACINGS = (3.2, 4.5, 6.4)


def suite(path, split='dev', seeds=4, spacings=None, speeds=None, stand=None, textures=None, branches=None,
          first_seed=None):
    import json
    from pathlib import Path
    specs = []
    seed = RANGES[split][0] if first_seed is None else int(first_seed)
    kept = 0
    while kept < seeds:
        layout_specs = []
        for spacing in ([STANDS[stand]['spacing']] if stand else (spacings or SPACINGS)):
            for texture in (textures or TEXTURES):
                for speed in (speeds or SPEEDS):
                    case = make_case(seed, spacing, texture, speed,
                                     trunk_half=STANDS[stand]['trunk_half'] if stand else None, branches=branches)
                    if case is not None:
                        layout_specs.append(case)
        seed += 1
        if not layout_specs:
            continue
        kept += 1
        for case in layout_specs:
            case['index'] = len(specs)
            specs.append(case)
    payload = dict(version=1, experiment=VERSION, split=split,
                   max_steps=max(max_steps_for(s) for s in (speeds or SPEEDS)),
                   episodes=len(specs), specs=specs,
                   note=('Tree-trunk corridor. Neither frozen policy was trained on it. '
                         'Success is %.1f m made good along +x without collision, at a '
                         'commanded %s m/s, inside our 1.5 m/s action cap. Each case '
                         'carries its own max_steps.'
                         % (REQUIRED_TRAVEL_M, ' and '.join(str(s) for s in SPEEDS))))
    with Path(path).open('x') as handle:
        json.dump(payload, handle, indent=2)
    return payload


def sample(rng, split, speed=None, spacings=None, textures=None, corridors=None, stand=None, branches=None):
    low, high = RANGES[split]
    seed = int(rng.integers(low, high))
    if stand is not None:
        if spacings is not None:
            raise ValueError('pass forest_task_stand or forest_task_spacings, not both')
        spacing = float(STANDS[stand]['spacing'])
    else:
        spacing = float(rng.choice(list(spacings or SPACINGS)))
    texture = str(rng.choice(list(textures or TEXTURES)))
    chosen = float(speed) if speed is not None else float(rng.choice(list(SPEEDS)))
    if corridors:
        length = float(rng.choice(list(corridors)))
        global FIELD_X, ROOM, REQUIRED_TRAVEL_M
        FIELD_X = (4.0, length - 3.0)
        ROOM = (-2.0, length, -4.5, 4.5)
        REQUIRED_TRAVEL_M = length - 10.0
    case = make_case(seed, spacing, texture, chosen, trunk_half=STANDS[stand]['trunk_half'] if stand else None,
                     branches=branches)
    while case is None:
        seed = low + (seed - low + 1) % (high - low)
        case = make_case(seed, spacing, texture, chosen, trunk_half=STANDS[stand]['trunk_half'] if stand else None,
                         branches=branches)
    return case
