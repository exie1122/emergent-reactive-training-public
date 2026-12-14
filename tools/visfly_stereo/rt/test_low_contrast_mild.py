import json
import tempfile
from pathlib import Path

import numpy as np

import forest_task
import scenes


def test_texture():
    mild = scenes._texture('low_contrast_mild', np.random.default_rng(0), 8)
    harsh = scenes._texture('low_contrast', np.random.default_rng(0), 8)
    assert mild.shape == harsh.shape == (96, 96) and mild.dtype == harsh.dtype == np.uint8
    assert 1.3 < mild.std() < 1.8 and .4 < harsh.std() < .65, (mild.std(), harsh.std())
    a, b = np.random.default_rng(1), np.random.default_rng(1)
    scenes._texture('low_contrast_mild', a, 8)
    scenes._texture('low_contrast', b, 8)
    assert a.random() == b.random(), 'the mild texture consumes different RNG draws'
    print(f'PASS: mild tile std {mild.std():.2f} DN against {harsh.std():.2f}; same RNG consumption')


def test_opt_in():
    assert forest_task.TEXTURES == ('rich', 'low_contrast', 'repeated'), 'default texture set changed'
    case = forest_task.make_case(forest_task.RANGES['dev'][0], texture='low_contrast_mild', stand='doghair')
    assert case['scene']['texture_obstacles'] == 'low_contrast_mild'
    try:
        forest_task.make_case(forest_task.RANGES['dev'][0], texture='nonsense', stand='doghair')
    except ValueError:
        pass
    else:
        raise AssertionError('unknown texture accepted')
    rng = np.random.default_rng(0)
    drawn = {forest_task.sample(rng, 'train', textures=['low_contrast_mild'], stand='doghair')['scene']['texture_obstacles']
             for _ in range(5)}
    assert drawn == {'low_contrast_mild'}
    with tempfile.TemporaryDirectory() as folder:
        default = forest_task.suite(Path(folder) / 'a.json', 'dev', seeds=2, stand='doghair', speeds=(1.0,))
        mild = forest_task.suite(Path(folder) / 'b.json', 'dev', seeds=2, stand='doghair', speeds=(1.0,),
                                 textures=('rich', 'low_contrast_mild', 'repeated'))
    assert [c['scene']['texture_obstacles'] for c in default['specs']][:3] == ['rich', 'low_contrast', 'repeated']
    assert [c['scene']['texture_obstacles'] for c in mild['specs']][:3] == ['rich', 'low_contrast_mild', 'repeated']
    for d, m in zip(default['specs'], mild['specs']):
        if d['scene']['texture_obstacles'] != 'low_contrast':
            assert json.dumps(d, sort_keys=True) == json.dumps(m, sort_keys=True), 'a non-low-contrast case changed'
    print('PASS: default textures unchanged; mild texture only when named (make_case, sample, suite)')


if __name__ == '__main__':
    test_texture()
    test_opt_in()
    print('all low-contrast-mild guards passed')
