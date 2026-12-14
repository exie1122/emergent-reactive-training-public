"""Shapes of precomputed policy inputs. No image processing is required."""
import math

PROPRIO_DIM = 15


def specification(value=None):
    value = dict(value or {})
    unknown = set(value) - {'width', 'height', 'variance'}
    if unknown:
        raise ValueError(f'Unknown observation settings {unknown}')
    width, height = value.get('width', 20), value.get('height', 10)
    variance = value.get('variance', False)
    if type(width) is not int or type(height) is not int or not isinstance(variance, bool):
        raise ValueError('Expected integer dimensions and a boolean variance flag')
    scale, remainder = divmod(width, 20)
    if remainder or scale < 1 or scale & (scale - 1) or height * 2 != width:
        raise ValueError('The encoder requires a 20 by 10 grid scaled by a power of two')
    return dict(width=width, height=height, variance=variance)


def shape(value=None):
    spec = specification(value)
    return (3 if spec['variance'] else 2, spec['height'], spec['width'])


def dimension(value=None):
    return int(math.prod(shape(value))) + PROPRIO_DIM


def from_config(config):
    return specification(config.get('env', {}).get('observation'))
