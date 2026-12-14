import numpy as np

from frames import EPSILON, horizontal_azimuth, to_world_frame

V_CRUISE = 1.0
K_ARRIVAL = 1.0
ARRIVAL_RADIUS = 0.35
ARRIVAL_SPEED = 0.25


class Guidance:
    mode = 'abstract'

    def reset(self, position, yaw):
        self.start_position = np.asarray(position, np.float64).copy()
        self.start_yaw = float(yaw)
        self.time = 0.
        self._segment = 0

    def advance(self, position, velocity, dt):
        self.time += dt

    def _schedule(self):
        speed, turn = self.base_speed, 0.
        for time_s, segment_speed, segment_turn in self.changes:
            if self.time + 1e-9 >= time_s:
                speed, turn = segment_speed, segment_turn
        return float(speed), float(turn)

    def reference_direction(self, position, yaw):
        direction, _ = self._reference(position, yaw)
        return direction

    def desired_velocity(self, position, yaw):
        direction, speed = self._reference(position, yaw)
        return direction * speed

    def record(self):
        raise NotImplementedError


class WaypointGuidance(Guidance):
    mode = 'waypoint'

    def __init__(self, waypoints, v_cruise=V_CRUISE, k_arrival=K_ARRIVAL,
                 arrival_radius=ARRIVAL_RADIUS, arrival_speed=ARRIVAL_SPEED, changes=(),
                 waypoint_radii=None, hold=(), fixed_yaw=None):
        self.waypoints = [np.asarray(w, np.float64) for w in waypoints]
        assert self.waypoints, 'at least one waypoint is required'
        self.v_cruise = float(v_cruise)
        self.k_arrival = float(k_arrival)
        self.arrival_radius = float(arrival_radius)
        self.arrival_speed = float(arrival_speed)
        self.base_speed = 1.0
        self.changes = list(changes)
        if waypoint_radii is not None and len(waypoint_radii) != len(self.waypoints):
            raise ValueError('waypoint_radii needs one radius per waypoint')
        self.waypoint_radii = None if waypoint_radii is None else [float(r) for r in waypoint_radii]
        self.hold = tuple(int(i) for i in hold)
        if any(not 0 <= i < len(self.waypoints) - 1 for i in self.hold):
            raise ValueError('hold lists intermediate waypoint indices')
        self.fixed_yaw = None if fixed_yaw is None else float(fixed_yaw)

    def radius(self):
        if self.waypoint_radii is None:
            return self.arrival_radius
        return self.waypoint_radii[min(self.index, len(self.waypoints) - 1)]

    def reset(self, position, yaw):
        super().reset(position, yaw)
        self.index = 0
        self._arrived = False

    @property
    def target(self):
        return self.waypoints[min(self.index, len(self.waypoints) - 1)]

    def distance(self, position):
        delta = self.target[:2] - np.asarray(position, np.float64)[:2]
        return float(np.linalg.norm(delta)), delta

    def _reference(self, position, yaw):
        speed_scale, _ = self._schedule()
        distance, delta = self.distance(position)
        if (self._arrived or abs(speed_scale) < EPSILON
                or distance < self.radius() or distance < EPSILON):
            return np.zeros(2), 0.
        speed = min(self.v_cruise, self.k_arrival * distance) * speed_scale
        return delta / max(distance, EPSILON), float(speed)

    def advance(self, position, velocity, dt):
        super().advance(position, velocity, dt)
        distance, _ = self.distance(position)
        if distance >= self.radius():
            return
        slow = float(np.linalg.norm(np.asarray(velocity)[:2])) < self.arrival_speed
        if self.index < len(self.waypoints) - 1:
            if self.index in self.hold and not slow:
                return                            # a held waypoint must be reached slowly
            self.index += 1                       # pass through intermediate waypoints
        elif slow:
            self._arrived = True                  # final waypoint also needs to be stopped

    def arrived(self):
        return bool(self._arrived)

    def remaining_distance(self, position):
        points = [np.asarray(position, np.float64)[:2]] + [w[:2] for w in self.waypoints[self.index:]]
        return float(sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:])))

    def record(self):
        record = dict(mode=self.mode, waypoints=[w.tolist() for w in self.waypoints],
                      v_cruise_mps=self.v_cruise, k_arrival_per_s=self.k_arrival,
                      arrival_radius_m=self.arrival_radius, arrival_speed_mps=self.arrival_speed,
                      changes=[list(c) for c in self.changes])
        if self.waypoint_radii is not None:
            record['waypoint_radii_m'] = list(self.waypoint_radii)
        if self.hold:
            record['hold'] = list(self.hold)
        if self.fixed_yaw is not None:
            record['fixed_yaw_rad'] = self.fixed_yaw
        return record


class ConstantDirectionGuidance(Guidance):
    mode = 'constant_direction'

    def __init__(self, speed=V_CRUISE, direction_mode='start_heading',
                 heading_offset=0., travel_distance=7.0, changes=(),
                 goal=None, goal_radius=None):
        assert direction_mode in ('start_heading', 'body_forward'), direction_mode
        self.base_speed = float(speed)
        self.direction_mode = direction_mode
        self.heading_offset = float(heading_offset)
        self.travel_distance = float(travel_distance)
        self.changes = list(changes)
        self.goal = None if goal is None else np.asarray(goal, np.float64)[:2].copy()
        self.goal_radius = None if goal_radius is None else float(goal_radius)
        self._at_goal = False

    def reset(self, position, yaw):
        super().reset(position, yaw)
        self.fixed_heading = float(yaw) + self.heading_offset

    def _heading(self, yaw):
        _, turn = self._schedule()
        base = self.fixed_heading if self.direction_mode == 'start_heading' else float(yaw) + self.heading_offset
        return base + turn

    def _reference(self, position, yaw):
        speed, _ = self._schedule()
        if abs(speed) < EPSILON:
            return np.zeros(2), 0.                 # an explicit zero command
        heading = self._heading(yaw)
        return np.array([np.cos(heading), np.sin(heading)]), float(speed)

    def advance(self, position, velocity, dt):
        super().advance(position, velocity, dt)
        if self.goal is not None and self.goal_radius is not None:
            delta = np.asarray(position, np.float64)[:2] - self.goal
            self._at_goal = bool(float(np.linalg.norm(delta)) <= self.goal_radius)

    def arrived(self):
        return bool(self._at_goal)

    def travelled(self, position):
        delta = np.asarray(position, np.float64)[:2] - self.start_position[:2]
        heading = self.fixed_heading
        return float(delta @ np.array([np.cos(heading), np.sin(heading)]))

    def record(self):
        return dict(mode=self.mode, speed_mps=self.base_speed,
                    direction_mode=self.direction_mode, heading_offset_rad=self.heading_offset,
                    fixed_heading_rad=getattr(self, 'fixed_heading', None),
                    travel_distance_m=self.travel_distance,
                    goal_xy=None if self.goal is None else self.goal.tolist(),
                    goal_radius_m=self.goal_radius,
                    changes=[list(c) for c in self.changes])


def build(spec):
    spec = dict(spec)
    spec.pop('feasibility', None)
    mode = spec.pop('mode')
    if mode == 'waypoint':
        return WaypointGuidance(**spec)
    if mode == 'constant_direction':
        return ConstantDirectionGuidance(**spec)
    raise ValueError(f'unknown guidance mode {mode!r}')


def yaw_command(guidance, position, yaw):
    fixed = getattr(guidance, 'fixed_yaw', None)
    if fixed is not None:
        return fixed
    direction = guidance.reference_direction(position, yaw)
    if float(np.linalg.norm(direction)) < EPSILON:
        return float(yaw)
    return horizontal_azimuth(direction)
