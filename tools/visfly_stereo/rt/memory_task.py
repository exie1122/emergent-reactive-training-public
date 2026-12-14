import copy
import json
import numpy as np
from perception_experiment import make_case as original_case

RANGES=dict(train=(3300000,3304000),dev=(3400000,3400400),holdout=(3500000,3500400))
VERSION='memory_task_v2'


def make_case(seed,texture='rich',occluded=True,hazard=True,side=1):
    case=original_case(seed,texture,occluded,hazard,side)
    case['scene']['experiment']=VERSION
    case['scene']['waypoints'][-1]=[5.,side*.6,1.5]
    case['guidance']['waypoints']=copy.deepcopy(case['scene']['waypoints'])
    case['guidance']['v_cruise']=.5
    case['sensor_frame_seeded']=True
    return case


def sample(rng,split,variant='mixed'):
    if variant not in ('mixed','visible'):raise ValueError('Unknown memory task variant')
    seed=int(rng.integers(*RANGES[split]));texture=('rich','low_contrast','repeated')[int(rng.integers(3))]
    occluded=bool(rng.integers(2));hazard=bool(rng.integers(2));side=int(rng.choice([-1,1]))
    if variant=='visible':texture='rich';occluded=False
    return make_case(seed,texture,occluded,hazard,side)


def suite(path,variant='mixed'):
    specs=[]
    for layout in range(4):
        for texture in (('rich',) if variant=='visible' else ('rich','low_contrast','repeated')):
            for occluded in ((False,) if variant=='visible' else (False,True)):
                for hazard in (False,True):
                    case=make_case(RANGES['dev'][0]+layout,texture,occluded,hazard,1 if layout%2==0 else -1)
                    case['index']=len(specs);specs.append(case)
    payload=dict(version=2,experiment=VERSION,split='dev',max_steps=800,episodes=len(specs),specs=specs)
    with open(path,'x') as f:json.dump(payload,f,indent=2)
    return payload


def diagnostic_route(case):
    side=case['condition']['side'];goal=case['guidance']['waypoints'][-1]
    return [[.5,side*1.25],[4.25,side*1.25],goal[:2]]
