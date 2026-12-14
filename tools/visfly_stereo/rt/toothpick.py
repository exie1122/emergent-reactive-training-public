TOOTHPICK_PROP_M, TOOTHPICK_MOTORS_KG, TOOTHPICK_ARMS_KG = .0635, .016, .008
TOOTHPICK_BODY_BOX_M = (.05, .04, .03)
TOOTHPICK_CROSS_SECTIONS = [.003, .003, .009]

PROFILES = {
    'nominal': dict(mass=.1075, wheelbase=.115, max_thrust_n=1.6, motor_tau=.025, inertia_scale=1., drag_scale=1.),
    'heavy_weak_slow': dict(mass=.110, wheelbase=.115, max_thrust_n=1.1, motor_tau=.05, inertia_scale=1.3, drag_scale=1.3),
    'light_strong_fast': dict(mass=.105, wheelbase=.105, max_thrust_n=2.2, motor_tau=.015, inertia_scale=.8, drag_scale=.8),
    'wide_high_drag': dict(mass=.110, wheelbase=.130, max_thrust_n=1.3, motor_tau=.04, inertia_scale=1.3, drag_scale=1.5),
    'diffphys_roma3': dict(mass=.365, wheelbase=.145, max_thrust_n=13.7 / 4, motor_tau=.015,
                           inertia_scale=1., drag_scale=1., prop_diameter_m=.0762,
                           motors_kg=.080, arms_kg=.030, body_box_m=(.09, .07, .04),
                           cross_sections=[.00477, .00477, .01431],
                           quad_drag_coeffs=[7.653] * 3, linear_drag_coeffs=[.0015] * 3,
                           attitude_gain=13.0,
                           source='arXiv:2407.10648: mass 365 g, 13.7 N max thrust, attitude '
                                  'gain 13, drag >5 m/s2 at 9 m/s. motor_tau/wheelbase/inertia '
                                  'lumps assumed; quadratic drag FITTED to the stated drag.'),
}


def radius(name):
    p = PROFILES[name]
    return p['wheelbase'] / 2 + p.get('prop_diameter_m', TOOTHPICK_PROP_M) / 2 + .01
