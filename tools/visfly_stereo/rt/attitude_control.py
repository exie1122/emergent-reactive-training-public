import math
import numpy as np

MODE = 'attitude_baro_v1'
DEFAULTS = dict(tilt_limit_deg=10.0, attitude_gain=4.0, rate_limit=2.0,
                altitude_kp=2.0, altitude_kd=2.0, altitude_ki=0.5,
                baro_noise_m=0.02, baro_period_s=0.02,
                height_tau_s=0.10, derivative_tau_s=0.25,
                acceleration_limit=3.0)


def contract(environment):
    mode = environment.get('control_mode', 'velocity')
    if mode == 'velocity':
        if environment.get('attitude_control'):
            raise ValueError('attitude_control requires attitude_baro_v1')
        return dict(control_mode=mode)
    if mode != MODE:
        raise ValueError(f'Unknown control_mode: {mode}')
    supplied = environment.get('attitude_control', {})
    if set(supplied) - set(DEFAULTS):
        raise ValueError('Unknown attitude_control settings')
    settings = dict(DEFAULTS, **supplied)
    for key, value in settings.items():
        if isinstance(value, bool) or not np.isfinite(value) or value < 0:
            raise ValueError(f'Invalid attitude_control {key}')
    for key in ('tilt_limit_deg', 'attitude_gain', 'rate_limit', 'baro_period_s',
                'height_tau_s', 'derivative_tau_s', 'acceleration_limit'):
        if settings[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if settings['tilt_limit_deg'] > 30 or settings['acceleration_limit'] >= 9.81:
        raise ValueError('Tilt must be <=30 degrees and vertical correction < gravity')
    if environment.get('task_action_limits'):
        raise ValueError('Velocity task_action_limits do not apply to attitude actions')
    return dict(control_mode=mode, attitude_control=settings)


def require_same(saved, requested):
    if contract(saved) != contract(requested):
        raise ValueError('Cannot change the control/velocity-input contract; start a fresh run')


def rotation(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError('Expected finite nonzero wxyz quaternion')
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def setpoint(action, yaw, tilt_limit_deg=10.):
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (2,) or not np.isfinite(action).all() or not np.isfinite(yaw):
        raise ValueError('Expected two finite attitude actions and finite yaw')
    pitch, left = np.clip(action, -1, 1) * math.radians(tilt_limit_deg)
    roll = -left
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    desired = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                        [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                        [-sp, cp*sr, cp*cr]])
    return desired


class Controller:
    def __init__(self, settings):
        self.settings = dict(settings)
        self.height = self.height_rate = self.integral = 0.0

    def barometer(self, relative_height, dt):
        if not np.isfinite(relative_height) or not np.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid barometer sample or interval')
        c = self.settings
        old = self.height
        self.height += dt / (c['height_tau_s'] + dt) * (relative_height - self.height)
        self.height_rate += dt / (c['derivative_tau_s'] + dt) * ((self.height-old)/dt - self.height_rate)

    def command(self, action, quaternion, yaw, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid controller interval')
        c = self.settings
        current = rotation(quaternion)
        desired = setpoint(action, yaw, c['tilt_limit_deg'])
        skew = 0.5 * (current.T @ desired - desired.T @ current)
        rates = c['attitude_gain'] * np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
        rates = np.clip(rates, -c['rate_limit'], c['rate_limit'])
        self.integral = float(np.clip(self.integral - self.height*dt, -1., 1.))
        correction = np.clip(-c['altitude_kp']*self.height-c['altitude_kd']*self.height_rate
                             +c['altitude_ki']*self.integral,
                             -c['acceleration_limit'], c['acceleration_limit'])
        thrust = (9.81 + correction) / max(float(current[2, 2]), 0.5)
        return np.asarray([thrust, *rates], np.float32)


def encode_bodyrate(dynamics, command):
    import torch
    params = dynamics._normal_params
    value = torch.as_tensor(command, dtype=torch.float32).reshape(1, 4)
    return torch.cat([(value[:, :1]-params['acc'].mean)/params['acc'].half,
                      (value[:, 1:]-params['bodyrate'].mean)/params['bodyrate'].half], dim=1)
