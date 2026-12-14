import math

import numpy as np
import trimesh

TRUNK = dict(dbh_radius=(0.025, 0.050), height=(6.0, 9.0), taper_to=0.25)   # radius at the top, fraction of base
CROWN_BASE = (3.2, 4.5)            # height where live branches start
WHORL_SPACING = (0.28, 0.45)       # metres between whorls
DEAD = dict(per_whorl=(3, 6), survival=(0.15, 0.75), length=(0.12, 0.70), radius=(0.004, 0.012),
            elevation_deg=(-25, 15))
LIVE = dict(per_whorl=(4, 6), length=(0.5, 1.4), radius=(0.008, 0.018), elevation_deg=(-10, 25),
            droop_deg=(10, 35), twigs=(2, 4), clumps=(2, 4))
FOLIAGE_RADIUS = (0.12, 0.25)
SECTIONS = 12                      # facets around a round section


def generate(seed):
    rng = np.random.default_rng(seed)
    u = lambda bounds: float(rng.uniform(*bounds))
    base_radius, height = u(TRUNK['dbh_radius']), u(TRUNK['height'])
    top_radius = base_radius * TRUNK['taper_to']
    trunk_radius = lambda z: base_radius + (top_radius - base_radius) * np.clip(z / height, 0, 1)
    crown_base = u(CROWN_BASE)
    survival = u(DEAD['survival'])
    capsules, clumps = [], []
    z = u((0.25, 0.55))
    whorl_index = 0
    while z < height - 0.4:
        live = z >= crown_base
        spec = LIVE if live else DEAD
        slots = int(rng.integers(spec['per_whorl'][0], spec['per_whorl'][1] + 1))
        phase = u((0, 2 * math.pi))
        for k in range(slots):
            if not live and rng.random() > survival:
                continue
            azimuth = phase + 2 * math.pi * k / slots + u((-0.35, 0.35))
            direction = np.array([math.cos(azimuth), math.sin(azimuth), 0.])
            elevation = math.radians(u(spec['elevation_deg']))
            radius = u(spec['radius'])
            start = direction * trunk_radius(z) * 0.8 + [0, 0, z]
            if live:
                length = u(spec['length']) * float(np.clip(1.15 - (z - crown_base) / max(height - crown_base, 1), .3, 1))
                droop = math.radians(u(spec['droop_deg']))
                mid = start + _ray(direction, elevation) * length * .5
                end = mid + _ray(direction, elevation - droop) * length * .5
                capsules += [dict(a=start, b=mid, ra=radius, rb=radius * .7, kind='live'),
                             dict(a=mid, b=end, ra=radius * .7, rb=radius * .35, kind='live')]
                side = np.cross(direction, [0, 0, 1.])
                for t in range(int(rng.integers(LIVE['twigs'][0], LIVE['twigs'][1] + 1))):
                    at = start + (end - start) * u((.3, .9))
                    twig_dir = _normalise((end - start) / length + side * rng.choice([-1, 1]) * u((.6, 1.2)))
                    capsules.append(dict(a=at, b=at + twig_dir * length * u((.2, .4)), ra=radius * .35,
                                         rb=radius * .2, kind='twig'))
                for c in range(int(rng.integers(LIVE['clumps'][0], LIVE['clumps'][1] + 1))):
                    centre = start + (end - start) * u((.35, 1.0)) + rng.normal(0, .05, 3)
                    clumps.append(dict(centre=centre, radius=u(FOLIAGE_RADIUS)))
            else:
                length = u(spec['length'])
                capsules.append(dict(a=start, b=start + _ray(direction, elevation) * length, ra=radius,
                                     rb=radius * u((.35, .8)), kind='dead'))
        z += u(WHORL_SPACING)
        whorl_index += 1
    return dict(seed=int(seed), base_radius=base_radius, top_radius=top_radius, height=height,
                crown_base=crown_base, dead_survival=survival, capsules=capsules, clumps=clumps,
                counts=dict(dead=sum(c['kind'] == 'dead' for c in capsules),
                            live=sum(c['kind'] == 'live' for c in capsules) // 2,
                            twigs=sum(c['kind'] == 'twig' for c in capsules), clumps=len(clumps)))


def _ray(direction, elevation):
    return direction * math.cos(elevation) + np.array([0, 0, math.sin(elevation)])


def _normalise(v):
    return v / np.linalg.norm(v)


def tube(a, b, ra, rb, texture, uv_scale, sections=SECTIONS):
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = b - a
    length = float(np.linalg.norm(axis))
    w = axis / length
    u = _normalise(np.cross(w, [0, 0, 1.]) if abs(w[2]) < .95 else np.cross(w, [1., 0, 0]))
    v = np.cross(w, u)
    angles = np.linspace(0, 2 * math.pi, sections + 1)          # seam vertex duplicated for the UV wrap
    ring = np.c_[np.cos(angles), np.sin(angles)]
    vertices, uv = [], []
    for end, r, t in ((a, ra, 0.), (b, rb, length)):
        vertices += [end + r * (c * u + s * v) for c, s in ring]
        uv += [[angles[i] * max(ra, rb) / uv_scale, t / uv_scale] for i in range(len(angles))]
    n = len(angles)
    faces = [[i, i + 1, n + i + 1] for i in range(n - 1)] + [[i, n + i + 1, n + i] for i in range(n - 1)]
    mesh = trimesh.Trimesh(vertices=np.array(vertices), faces=np.array(faces), process=False)
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=np.array(uv), image=texture)
    return mesh


def clump(centre, radius, texture, uv_scale):
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    rng = np.random.default_rng(int(abs(hash(tuple(np.round(centre, 3)))) % 2 ** 32))
    vertices = mesh.vertices * radius * (1 + rng.normal(0, .12, (len(mesh.vertices), 1)))
    vertices[:, 2] *= .6
    uv = np.c_[np.arctan2(mesh.vertices[:, 1], mesh.vertices[:, 0]) * radius, mesh.vertices[:, 2] * radius] / uv_scale
    mesh = trimesh.Trimesh(vertices=vertices + centre, faces=mesh.faces, process=False)
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, image=texture)
    return mesh


def tree_meshes(tree, bark, foliage, uv_scale=0.7, branches=True, rotate=0.0, offset=(0., 0., 0.)):
    turn = trimesh.transformations.rotation_matrix(rotate, [0, 0, 1])
    turn[:3, 3] = offset
    meshes = [tube([0, 0, 0], [0, 0, tree['height']], tree['base_radius'], tree['top_radius'], bark, uv_scale, 16)]
    if branches:
        meshes += [tube(c['a'], c['b'], c['ra'], c['rb'], bark, uv_scale, 8 if c['kind'] == 'twig' else SECTIONS)
                   for c in tree['capsules']]
        meshes += [clump(c['centre'], c['radius'], foliage, uv_scale) for c in tree['clumps']]
    for mesh in meshes:
        mesh.apply_transform(turn)
    return meshes


STD_TO_HABITAT = np.array([[0, -1, 0, 0], [0, 0, 1, 0], [-1, 0, 0, 0], [0, 0, 0, 1.]])   # x->-z, y->-x, z->y
