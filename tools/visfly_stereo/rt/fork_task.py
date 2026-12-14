import json
import numpy as np
from scenes import CEILING, WALL, Scene

VERSION = 'fork_task_v1'
VERSION_GUIDED = 'fork_task_v2'
VERSION_NEAR_DOORS = 'fork_task_v3_near_doors'
VERSION_HIDDEN_DOORS = 'fork_task_v4_hidden_doors'
LAYOUTS = ('standard', 'near_doors', 'hidden_doors')
PLUG_TEXTURES = ('rich', 'low_contrast', 'repeated')
GUIDED_EXIT = 0.5
RANGES = dict(train=(3600000, 3604000), dev=(3700000, 3700400), holdout=(3800000, 3800400))
FORKS = ('near', 'far')
HIDDEN_FORK = 'hidden'
HALF_WIDTH = 2.3
FORK_RADIUS = 0.15
GOAL_RADIUS = 0.35
V_CRUISE = 0.5
V_COMMAND = 0.6
FAR_FORK_X = 1.0
NEAR_FORK_SETBACK = 0.8
HIDDEN_FORK_SETBACK = 0.50
HIDDEN_SETBACK_RUNGS = (0.80, 0.62, 0.50)
HIDDEN_SETBACK_LIMITS = (0.40, 1.50)
DOOR_APPROACH = 0.45
HIDDEN_DOOR_APPROACH = 0.3


def layout(seed, variant='standard'):
    rng = np.random.default_rng(seed)
    if variant == 'hidden_doors':
        return dict(wall_x=float(rng.uniform(2.95, 3.05)), door_y=float(rng.uniform(0.78, 0.84)),
                    door_width=float(rng.uniform(0.80, 0.86)))
    if variant == 'near_doors':
        return dict(wall_x=float(rng.uniform(2.95, 3.05)), door_y=float(rng.uniform(0.50, 0.56)),
                    door_width=float(rng.uniform(0.62, 0.68)))
    if variant != 'standard':
        raise ValueError('Unknown fork layout')
    return dict(wall_x=float(rng.uniform(2.95, 3.05)), door_y=float(rng.uniform(1.15, 1.25)),
                door_width=float(rng.uniform(0.78, 0.86)))


def make_case(seed, blocked=1, fork='near', texture='rich', guided=None, layout_variant='standard',
              plug_texture=None, hidden_setback=None, guidance_mode='waypoint', velocity_speed=None):
    allowed = FORKS + (HIDDEN_FORK,) if layout_variant == 'hidden_doors' else FORKS
    if blocked not in (-1, 1) or fork not in allowed or guided not in (None, -1, 1):
        raise ValueError('Unknown fork condition')
    if layout_variant == 'near_doors' and fork != 'far':
        raise ValueError('near_doors cannot hide the doorways at a near fork; use the far fork')
    if layout_variant == 'hidden_doors' and fork != HIDDEN_FORK:
        raise ValueError("hidden_doors needs its own decision point; use fork='hidden'")
    if layout_variant == 'hidden_doors' and guided is not None:
        raise ValueError('hidden_doors guidance is door-agnostic; a guided doorway would leak the answer')
    if plug_texture is not None and plug_texture not in PLUG_TEXTURES:
        raise ValueError('Unknown plug texture')
    if hidden_setback is not None:
        if layout_variant != 'hidden_doors':
            raise ValueError('hidden_setback applies only to the hidden_doors layout')
        low, high = HIDDEN_SETBACK_LIMITS
        if not low <= float(hidden_setback) <= high:
            raise ValueError(f'hidden_setback must lie in [{low}, {high}] m')
    geometry = layout(seed, layout_variant)
    wall_x, door_y, width = geometry['wall_x'], geometry['door_y'], geometry['door_width']
    inner, outer = door_y - width / 2, door_y + width / 2

    def slab(y0, y1):
        return (np.array([wall_x, (y0 + y1) / 2, CEILING / 2]), np.array([WALL / 2, (y1 - y0) / 2, CEILING / 2]))

    solids = [slab(-HALF_WIDTH, -outer), slab(-inner, inner), slab(outer, HALF_WIDTH)]
    plug = slab(*sorted((blocked * inner, blocked * outer)))
    if plug_texture is not None:
        plug = (plug[0] - np.array([0., 0., .005]), plug[1] - np.array([0., 0., .005]))
    solids.append(plug)
    if fork == HIDDEN_FORK:
        setback = HIDDEN_FORK_SETBACK if hidden_setback is None else float(hidden_setback)
        fork_x = wall_x - setback
    else:
        fork_x = wall_x - NEAR_FORK_SETBACK if fork == 'near' else FAR_FORK_X
    waypoints, radii = [[fork_x, 0., 1.5]], [FORK_RADIUS]
    if guided is not None:
        waypoints.append([wall_x + GUIDED_EXIT, guided * door_y, 1.5]); radii.append(GOAL_RADIUS)
    waypoints.append([wall_x + 1.3, 0., 1.5]); radii.append(GOAL_RADIUS)
    experiment = VERSION if guided is None else VERSION_GUIDED
    if layout_variant == 'near_doors':
        experiment = VERSION_NEAR_DOORS
    elif layout_variant == 'hidden_doors':
        experiment = VERSION_HIDDEN_DOORS
    extra = dict(experiment=experiment, blocked_side=blocked, fork=fork, **geometry)
    condition = dict(blocked=blocked, fork=fork, texture=texture)
    if layout_variant != 'standard':
        extra['layout'] = condition['layout'] = layout_variant
    if plug_texture is not None:
        extra['plug_texture'] = condition['plug_texture'] = plug_texture
    if fork == HIDDEN_FORK:
        extra['hidden_setback'] = condition['hidden_setback'] = setback
    if guided is not None:
        extra['guided_side'] = guided
        condition['guided'] = guided
    scene = Scene('fork_task', seed, 9700000 + seed, [-0.5, wall_x + 2.1, -HALF_WIDTH, HALF_WIDTH], solids,
                  [0., 0., 1.5], waypoints, texture, plug_texture or texture, .14, extra)
    if guidance_mode == 'velocity':
        speed = V_COMMAND if velocity_speed is None else float(velocity_speed)
        guidance = dict(mode='constant_direction', speed=speed,
                        direction_mode='start_heading', heading_offset=0.,
                        travel_distance=float(wall_x + 1.3),
                        goal=[float(wall_x + 1.3), 0.], goal_radius=GOAL_RADIUS)
        condition['guidance_mode'] = 'velocity'
        condition['velocity_speed'] = speed
    else:
        guidance = dict(mode='waypoint', waypoints=waypoints, v_cruise=V_CRUISE,
                        waypoint_radii=radii, hold=[0])
        if guided is not None:
            guidance['fixed_yaw'] = 0.
    return dict(scene=scene.record(),
                guidance=guidance,
                start_yaw=0., noise_seed=12700000 + seed, pair_id=seed, sensor_frame_seeded=True,
                condition=condition)


def sample(rng, split, variant='mixed', guided=False, layout_variant='standard', plug_textures=None,
           hidden_setback=None, guidance_mode='waypoint', velocity_speed=None):
    allowed = ('mixed',) + FORKS + ((HIDDEN_FORK,) if layout_variant == 'hidden_doors' else ())
    if variant not in allowed:
        raise ValueError('Unknown fork task variant')
    seed = int(rng.integers(*RANGES[split]))
    blocked = int(rng.choice([-1, 1]))
    fork = FORKS[int(rng.integers(2))] if variant == 'mixed' else variant
    side = int(rng.choice([-1, 1])) if guided else None
    plug = str(plug_textures[int(rng.integers(len(plug_textures)))]) if plug_textures else None
    return make_case(seed, blocked, fork, guided=side, layout_variant=layout_variant, plug_texture=plug,
                     hidden_setback=hidden_setback, guidance_mode=guidance_mode,
                     velocity_speed=velocity_speed)


def suite(path, layouts=4, guided=False, layout_variant='standard', plug_textures=None, hidden_setback=None,
          guidance_mode='waypoint', velocity_speed=None):
    specs = []
    forks = dict(standard=FORKS, near_doors=('far',), hidden_doors=(HIDDEN_FORK,))[layout_variant]
    for layout_index in range(layouts):
        for fork in forks:
            for plug in (plug_textures or (None,)):
                for side in ((-1, 1) if guided else (None,)):
                    for blocked in (-1, 1):
                        case = make_case(RANGES['dev'][0] + layout_index, blocked, fork, guided=side,
                                         layout_variant=layout_variant, plug_texture=plug,
                                         hidden_setback=hidden_setback, guidance_mode=guidance_mode,
                                         velocity_speed=velocity_speed)
                        case['index'] = len(specs)
                        specs.append(case)
    if layout_variant != 'standard':
        version, experiment = ((4, VERSION_HIDDEN_DOORS) if layout_variant == 'hidden_doors'
                               else (3, VERSION_NEAR_DOORS))
        payload = dict(version=version, experiment=experiment, split='dev', max_steps=800, episodes=len(specs), specs=specs,
                       note='Layouts x fork x plug texture x guided doorway x blocked side. Pairs index^1. Final holdout reserved.')
        with open(path, 'x') as handle:
            json.dump(payload, handle, indent=2)
        return payload
    note = ('Layouts x near/far fork x guided doorway x blocked side. Pairs index^1 share the guided doorway. '
            'Final holdout reserved.' if guided else 'Layouts x near/far fork x blocked side. Pairs index^1. Final holdout reserved.')
    payload = dict(version=2 if guided else 1, experiment=VERSION_GUIDED if guided else VERSION, split='dev',
                   max_steps=800, episodes=len(specs), specs=specs, note=note)
    with open(path, 'x') as handle:
        json.dump(payload, handle, indent=2)
    return payload


def geometry(case):
    scene = case['scene']
    return scene['wall_x'], scene['door_y'], scene['door_width']


def diagnostic_route(case, first='correct'):
    wall_x, door_y, _ = geometry(case)
    free, blocked = -case['condition']['blocked'], case['condition']['blocked']
    waypoints = case['guidance']['waypoints']
    approach = (HIDDEN_DOOR_APPROACH if case['condition']['fork'] == HIDDEN_FORK else DOOR_APPROACH)
    route = [waypoints[0][:2]]
    if first == 'wrong':
        route.append([wall_x - approach, blocked * door_y])
    route += [[wall_x - approach, free * door_y], [wall_x + approach, free * door_y]]
    guided = case['condition'].get('guided')
    if guided is not None and guided != free:
        route.append(waypoints[1][:2])
    route.append(waypoints[-1][:2])
    return route


def first_door(positions, case):
    wall_x, door_y, width = geometry(case)
    threshold = max(door_y - width / 2 - 0.2, 0.1)
    for x, y, *_ in positions:
        if x < wall_x and abs(y) > threshold:
            return int(np.sign(y))
    return None
