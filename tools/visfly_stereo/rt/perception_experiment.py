import json
import math
from pathlib import Path
import numpy as np
from scenes import Scene

VERSION='perception_history_v1'
RANGES=dict(train=(3000000,3004000),dev=(3100000,3100400),holdout=(3200000,3200400))
TEXTURES=('rich','low_contrast','repeated')


def make_case(seed, texture='rich', occluded=True, hazard=True, side=1):
    if texture not in TEXTURES or side not in (-1,1):raise ValueError('Unknown condition')
    rng=np.random.default_rng(seed)
    screen_x=float(rng.uniform(1.95,2.05)); screen_half=float(rng.uniform(.49,.51))
    hazard_x=float(rng.uniform(3.4,3.6)); hazard_y=side*float(rng.uniform(.42,.46))
    solids=[]
    if occluded:solids.append((np.array([screen_x,0,1.5]),np.array([.12,screen_half,1.5])))
    if hazard:solids.append((np.array([hazard_x,hazard_y,1.25]),np.array([.25,.22,.75])))
    scene=Scene('perception_history',seed,9100000+seed,[-.8,7.,-2.8,2.8],solids,
                [0.,side*1.6,1.5],[[.8,0.,1.5],[6.,side*.6,1.5]],'rich',texture,.14,
                dict(experiment=VERSION,hazard_present=bool(hazard),occluded=bool(occluded),side=side,
                     screen_x=screen_x,hazard_center=[hazard_x,hazard_y,1.25]))
    return dict(scene=scene.record(),guidance=dict(mode='waypoint',waypoints=[w.tolist() for w in scene.waypoints],
                v_cruise=1.1),start_yaw=float(math.atan2(hazard_y-side*1.6,hazard_x)),
                noise_seed=12100000+seed,pair_id=seed,condition=dict(texture=texture,occluded=bool(occluded),hazard=bool(hazard),side=side))


def sample(rng,split):
    low,high=RANGES[split];seed=int(rng.integers(low,high))
    case=make_case(seed,TEXTURES[int(rng.integers(3))],bool(rng.integers(2)),bool(rng.integers(2)),int(rng.choice([-1,1])))
    case['guidance']['v_cruise']=float(rng.uniform(1.0,1.3))
    return case


def make_suite(path):
    specs=[]
    for layout in range(4):
        seed=RANGES['dev'][0]+layout;side=1 if layout%2==0 else -1
        for texture in TEXTURES:
            for occluded in (False,True):
                for hazard in (False,True):
                    case=make_case(seed,texture,occluded,hazard,side);case['index']=len(specs);specs.append(case)
    payload=dict(version=1,experiment=VERSION,split='dev',max_steps=400,episodes=len(specs),specs=specs,
                 note='Four layout clusters × three surface textures × visible/occluded × clear/hazard. Final holdout reserved.')
    with Path(path).open('x') as f:json.dump(payload,f,indent=2)
    return payload
