import numpy as np

EPSILON = 1e-6


def yaw_from_quaternion(quaternion):
    w, x, y, z = (float(v) for v in quaternion)
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def roll_pitch_from_quaternion(quaternion):
    w, x, y, z = (float(v) for v in quaternion)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1., 1.))
    return float(roll), float(pitch)


def to_policy_frame(vector_world_xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = float(vector_world_xy[0]), float(vector_world_xy[1])
    return np.array([c * x + s * y, -s * x + c * y], np.float32)


def to_world_frame(vector_policy_xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = float(vector_policy_xy[0]), float(vector_policy_xy[1])
    return np.array([c * x - s * y, s * x + c * y], np.float32)


def horizontal_azimuth(vector_world_xy):
    x, y = float(vector_world_xy[0]), float(vector_world_xy[1])
    return 0. if (abs(x) < EPSILON and abs(y) < EPSILON) else float(np.arctan2(y, x))


def gps_adapter_boundary(*_args, **_kwargs):
    raise NotImplementedError(
        'GPS waypoint conversion is a declared future adapter, not implemented. '
        'Convert (lat, lon, alt) to a local metric ENU/NED frame with a declared '
        'origin and altitude datum before calling guidance; never subtract degrees as metres.')
