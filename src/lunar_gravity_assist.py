#!/usr/bin/env python3
"""
Lunar Gravity Assist Module.

Implements both analytical (hyperbolic deflection) and numerical models
for lunar gravity assist (moon swing-by).

The module handles coordinate transformations among:
  - Heliocentric frame (J2000 ecliptic)
  - Geocentric frame
  - Selenocentric (Moon-centered) frame

Supports both 'leading' and 'trailing' flyby directions.

Reference: Qian Xuesen "Introduction to Interplanetary Navigation" Ch. 5-6.
"""

import numpy as np
from src.utils import (
    MU_SUN, MU_EARTH, MU_MOON, R1, R_MOON, R_SOI_MOON,
    V_EARTH, V2, rotate_vector_2d, rotation_matrix_2d,
)
from src.nbody import NBodySystem


# ============================================================================
# Analytical Lunar Gravity Assist Model
# ============================================================================

def moon_centric_hyperbolic_deflection(r_p, v_inf, mu_moon=MU_MOON):
    """
    Compute the hyperbolic deflection angle for a lunar flyby.

    Parameters
    ----------
    r_p : float
        Closest approach distance to Moon center (km)
    v_inf : float
        Hyperbolic excess speed relative to Moon (km/s)
    mu_moon : float
        Moon's gravitational parameter (km^3/s^2)

    Returns
    -------
    dict
        delta: total deflection angle (radians)
        e: eccentricity of the hyperbola
        a: semi-major axis (negative for hyperbola)
        v_p: speed at periapsis
        delta_half: half-deflection angle
    """
    # Semi-major axis: a = -mu / v_inf^2 (negative for hyperbola)
    a = -mu_moon / v_inf**2

    # Eccentricity: e = 1 + r_p / |a| = 1 - r_p * v_inf^2 / mu_moon
    # But e > 1 for hyperbola, so: e = 1 + r_p * v_inf^2 / mu_moon
    e = 1.0 + r_p * v_inf**2 / mu_moon

    # Deflection angle: delta = 2 * arcsin(1/e)
    delta = 2.0 * np.arcsin(1.0 / e)

    # Speed at periapsis
    v_p = np.sqrt(v_inf**2 + 2.0 * mu_moon / r_p)

    return {
        'delta': delta,
        'delta_half': delta / 2.0,
        'e': e,
        'a': a,
        'v_p': v_p,
    }


def analytical_lunar_assist(r_p, v_inf_moon, moon_vel_earth, side='leading'):
    """
    Compute the velocity change from a lunar gravity assist analytically.

    In the Moon-centered frame:
      - Rocket approaches with velocity v_inf_in = v_inf_moon (magnitude, direction)
      - Rocket leaves with same speed v_inf but rotated by deflection angle
      - The rotation is clockwise (leading) or counter-clockwise (trailing)
        relative to the Moon's velocity direction in the Earth frame.

    Parameters
    ----------
    r_p : float
        Closest approach distance to Moon center (km)
    v_inf_moon : numpy.ndarray
        Rocket velocity relative to Moon BEFORE assist (km/s), [vx, vy]
    moon_vel_earth : numpy.ndarray
        Moon velocity relative to Earth (km/s), [vx, vy]
    side : str
        'leading' or 'trailing'

    Returns
    -------
    dict
        v_inf_out: exit velocity relative to Moon (km/s)
        delta_v_earth: velocity change in Earth frame (km/s)
        delta_v_sun: approximate velocity change in Sun frame (km/s)
        deflection: deflection parameters dict
    """
    v_inf = np.linalg.norm(v_inf_moon)

    # Compute deflection
    deflection = moon_centric_hyperbolic_deflection(r_p, v_inf)

    # Determine rotation direction
    # For leading: rotate v_inf toward -v_moon direction
    # For trailing: rotate v_inf toward +v_moon direction
    delta = deflection['delta']

    if side == 'leading':
        rotation_angle = -delta  # rotate clockwise (in 2D: negative angle)
    else:
        rotation_angle = +delta  # rotate counter-clockwise

    # Rotate the incoming velocity vector by the deflection angle
    rot_matrix = rotation_matrix_2d(rotation_angle)
    v_inf_out = rot_matrix @ v_inf_moon

    # Velocity change in Earth frame
    delta_v_moon_frame = v_inf_out - v_inf_moon

    # Approximate velocity change in Sun frame (add Moon's Earth-relative velocity)
    delta_v_earth = delta_v_moon_frame
    delta_v_sun = delta_v_earth  # In Sun frame, same change (Moon velocity adds)

    return {
        'v_inf_in': v_inf_moon,
        'v_inf_out': v_inf_out,
        'v_inf_mag': v_inf,
        'delta_v_moon_frame': delta_v_moon_frame,
        'delta_v_earth': delta_v_earth,
        'delta_v_sun': delta_v_sun,
        'deflection': deflection,
        'rotation_angle': rotation_angle,
        'side': side,
    }


def compute_moon_assist_delta_v(r_p, rocket_pos_earth, rocket_vel_earth,
                                 moon_pos_earth, moon_vel_earth, side='leading'):
    """
    Complete computation of lunar gravity assist Δv.

    This is the main analytical interface for the lunar assist.

    Parameters
    ----------
    r_p : float
        Closest approach distance to Moon center (km)
    rocket_pos_earth : numpy.ndarray
        Rocket position relative to Earth (km)
    rocket_vel_earth : numpy.ndarray
        Rocket velocity relative to Earth (km/s)
    moon_pos_earth : numpy.ndarray
        Moon position relative to Earth (km)
    moon_vel_earth : numpy.ndarray
        Moon velocity relative to Earth (km/s)
    side : str
        'leading' or 'trailing'

    Returns
    -------
    dict
        Complete assist result including output state
    """
    # Rocket velocity relative to Moon
    v_inf_moon = rocket_vel_earth - moon_vel_earth

    # Perform analytical assist
    result = analytical_lunar_assist(r_p, v_inf_moon, moon_vel_earth, side)

    # New rocket velocity relative to Earth
    rocket_vel_earth_new = moon_vel_earth + result['v_inf_out']

    # Position after assist: rocket exits SOI with velocity rotated by delta
    # The exit position is at the Moon's SOI boundary, in the direction
    # of the exit velocity (approximately)
    v_out_dir = result['v_inf_out'] / np.linalg.norm(result['v_inf_out'])
    rocket_pos_earth_new = moon_pos_earth + v_out_dir * R_SOI_MOON

    result['rocket_pos_earth_new'] = rocket_pos_earth_new
    result['rocket_vel_earth_new'] = rocket_vel_earth_new
    result['rocket_pos_earth'] = rocket_pos_earth
    result['rocket_vel_earth'] = rocket_vel_earth
    result['moon_pos_earth'] = moon_pos_earth
    result['moon_vel_earth'] = moon_vel_earth
    result['r_p'] = r_p
    result['side'] = side

    return result


# ============================================================================
# Numerical Lunar Gravity Assist Simulation
# ============================================================================

def compute_hyperbolic_approach(r_p, v_inf, mu=MU_MOON):
    """
    Compute the hyperbolic approach geometry.

    For a hyperbolic orbit with periapsis r_p and excess speed v_inf:
      - Semi-major axis: a = mu / v_inf² (positive magnitude for hyperbola)
      - Eccentricity: e = 1 + r_p / a
      - Impact parameter: b = r_p * sqrt((e+1)/(e-1))
      - True anomaly at infinity: theta_inf = arccos(-1/e)
      - Deflection: delta = 2 * (pi - theta_inf) = 2 * arcsin(1/e)

    The impact parameter b is the perpendicular distance from the
    Moon's center to the incoming asymptote.

    Returns
    -------
    dict
        a, e, b, theta_inf, delta
    """
    a = mu / v_inf**2           # positive magnitude
    e = 1.0 + r_p / a            # > 1 for hyperbola
    b = r_p * np.sqrt((e + 1.0) / (e - 1.0))  # impact parameter
    theta_inf = np.arccos(-1.0 / e)  # true anomaly at infinity
    delta = 2.0 * (np.pi - theta_inf)  # total deflection

    return {
        'a': a, 'e': e, 'b': b,
        'theta_inf': theta_inf, 'delta': delta,
    }


def numerical_lunar_assist(rocket_pos_earth, rocket_vel_earth,
                            moon_pos_earth, moon_vel_earth,
                            r_p_target, side='leading',
                            dt=60.0, max_duration=7*86400):
    """
    Simulate a lunar gravity assist numerically using the patched conic
    approach: inside the Moon's SOI, integrate in the Moon-centered frame
    (Moon gravity only). Outside SOI, integrate in the geocentric frame.

    This matches the analytical model's assumption that the flyby is
    a Moon-centered 2-body hyperbolic trajectory.

    Parameters
    ----------
    rocket_pos_earth : numpy.ndarray
        Initial rocket position relative to Earth (km)
    rocket_vel_earth : numpy.ndarray
        Initial rocket velocity relative to Earth (km/s)
    moon_pos_earth : numpy.ndarray
        Moon position relative to Earth (km)
    moon_vel_earth : numpy.ndarray
        Moon velocity relative to Earth (km/s)
    r_p_target : float
        Target closest approach distance to Moon (km)
    side : str
        'leading' or 'trailing'
    dt : float
        Integration time step (s)
    max_duration : float
        Maximum simulation duration (s)

    Returns
    -------
    dict
        Numerical assist results
    """
    # Phase 1: Earth-centered propagation until SOI entry
    # Phase 2: Moon-centered hyperbolic propagation inside SOI
    # Phase 3: Exit SOI, convert back to Earth frame

    moon_pos = moon_pos_earth.copy()
    moon_vel = moon_vel_earth.copy()
    rocket_pos = rocket_pos_earth.copy()
    rocket_vel = rocket_vel_earth.copy()

    # --- Phase 1: Geocentric approach to Moon SOI ---
    sys_geo = NBodySystem()
    sys_geo.set_mu_directly('earth', MU_EARTH, np.array([0.0, 0.0]),
                             np.array([0.0, 0.0]))
    sys_geo.set_mu_directly('moon', MU_MOON, moon_pos, moon_vel)
    sys_geo.add_test_particle('rocket', rocket_pos, rocket_vel)

    t = 0.0
    soi_entry_t = None
    inside_soi = False
    trajectory_approach = []

    for step in range(int(max_duration / dt)):
        r_moon_rocket = np.linalg.norm(
            sys_geo.positions['rocket'] - sys_geo.positions['moon'])

        if r_moon_rocket <= R_SOI_MOON:
            soi_entry_t = t
            # Record state at SOI entry
            rocket_pos_at_soi = sys_geo.positions['rocket'].copy()
            rocket_vel_at_soi = sys_geo.velocities['rocket'].copy()
            moon_pos_at_soi = sys_geo.positions['moon'].copy()
            moon_vel_at_soi = sys_geo.velocities['moon'].copy()
            inside_soi = True
            break

        if step % 200 == 0:
            trajectory_approach.append({
                't': t,
                'rocket_pos': sys_geo.positions['rocket'].copy(),
                'moon_pos': sys_geo.positions['moon'].copy(),
            })

        sys_geo.velocity_verlet_step(dt, t)
        t += dt

    if not inside_soi:
        # Never entered SOI
        v_inf_in_vec = rocket_vel_earth - moon_vel_earth
        return {
            'min_dist': float('inf'),
            'soi_entry_t': None,
            'soi_exit_t': None,
            'v_inf_in': v_inf_in_vec,
            'v_inf_out': v_inf_in_vec,
            'v_inf_in_mag': np.linalg.norm(v_inf_in_vec),
            'v_inf_out_mag': np.linalg.norm(v_inf_in_vec),
            'deflection_numerical_rad': 0.0,
            'deflection_numerical_deg': 0.0,
            'rocket_pos_final': rocket_pos,
            'rocket_vel_final': rocket_vel,
            'delta_v_earth': np.zeros_like(rocket_vel),
            'delta_v_earth_mag': 0.0,
            'trajectory': trajectory_approach,
            'target_r_p': r_p_target,
            'r_p_achieved': float('inf'),
            'crashed': False,
        }

    # --- Phase 2: Moon-centered hyperbolic propagation ---
    # Convert to Moon-centered frame
    r_moon_soi = rocket_pos_at_soi - moon_pos_at_soi
    v_moon_soi = rocket_vel_at_soi - moon_vel_at_soi

    # Record v_inf at SOI entry
    v_inf_in_vec = v_moon_soi.copy()
    v_inf_in_mag = np.linalg.norm(v_inf_in_vec)

    # Moon-centered 2-body integration
    sys_moon = NBodySystem()
    sys_moon.set_mu_directly('moon', MU_MOON,
                              np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    sys_moon.add_test_particle('rocket', r_moon_soi.copy(), v_moon_soi.copy())

    min_dist = float('inf')
    min_dist_t = 0.0
    rocket_at_min = None
    soi_exit_t = None
    t_moon = 0.0
    inside_moon_soi = True
    trajectory_moon = []

    for step in range(int(max_duration / dt)):
        r_moon_rocket = np.linalg.norm(sys_moon.positions['rocket'])

        if r_moon_rocket < min_dist:
            min_dist = r_moon_rocket
            min_dist_t = t_moon
            rocket_at_min = sys_moon.positions['rocket'].copy()

        if r_moon_rocket > R_SOI_MOON:
            soi_exit_t = t_moon
            # Record exit state
            rocket_pos_moon_exit = sys_moon.positions['rocket'].copy()
            rocket_vel_moon_exit = sys_moon.velocities['rocket'].copy()
            inside_moon_soi = False
            break

        if step % 200 == 0:
            trajectory_moon.append({
                't_moon': t_moon,
                'rocket_pos_moon': sys_moon.positions['rocket'].copy(),
                'r': r_moon_rocket,
            })

        sys_moon.velocity_verlet_step(dt, t_moon)
        t_moon += dt

    # Exit velocity relative to Moon
    if not inside_moon_soi:
        v_inf_out_vec = rocket_vel_moon_exit.copy()
    else:
        v_inf_out_vec = sys_moon.velocities['rocket'].copy()

    v_inf_out_mag = np.linalg.norm(v_inf_out_vec)

    # --- Phase 3: Convert back to Earth frame ---
    # The Moon has moved during the flyby (approximate using constant velocity)
    flyby_duration = (soi_exit_t or t_moon)
    # Approximate: ~10-20 hours for SOI transit
    moon_pos_exit = moon_pos_at_soi + moon_vel_at_soi * flyby_duration

    if not inside_moon_soi:
        rocket_pos_earth_exit = moon_pos_exit + rocket_pos_moon_exit
        rocket_vel_earth_exit = moon_vel_at_soi + rocket_vel_moon_exit
    else:
        rocket_pos_earth_exit = moon_pos_exit + sys_moon.positions['rocket']
        rocket_vel_earth_exit = moon_vel_at_soi + sys_moon.velocities['rocket']

    # Deflection angle from the numerical integration
    if v_inf_in_mag > 1e-10 and v_inf_out_mag > 1e-10:
        cos_delta = np.dot(v_inf_in_vec, v_inf_out_vec) / (
            v_inf_in_mag * v_inf_out_mag)
        cos_delta = np.clip(cos_delta, -1.0, 1.0)
        deflection_numerical = np.arccos(cos_delta)
    else:
        deflection_numerical = 0.0

    # Δv in Earth frame
    delta_v_earth = rocket_vel_earth_exit - rocket_vel_at_soi

    # Combine trajectories
    all_trajectory = trajectory_approach + [
        {'phase': 'moon_soi', 't_moon': tr['t_moon'],
         'r': tr.get('r', 0)}
        for tr in trajectory_moon
    ]

    return {
        'min_dist': min_dist,
        'min_dist_t': min_dist_t,
        'soi_entry_t': soi_entry_t,
        'soi_exit_t': soi_exit_t or t_moon,
        'flyby_duration': flyby_duration,
        'v_inf_in': v_inf_in_vec,
        'v_inf_out': v_inf_out_vec,
        'v_inf_in_mag': v_inf_in_mag,
        'v_inf_out_mag': v_inf_out_mag,
        'deflection_numerical_rad': deflection_numerical,
        'deflection_numerical_deg': np.degrees(deflection_numerical),
        'rocket_pos_final': rocket_pos_earth_exit,
        'rocket_vel_final': rocket_vel_earth_exit,
        'moon_pos_final': moon_pos_exit,
        'moon_vel_final': moon_vel_at_soi,
        'delta_v_earth': delta_v_earth,
        'delta_v_earth_mag': np.linalg.norm(delta_v_earth),
        'trajectory': all_trajectory,
        'target_r_p': r_p_target,
        'r_p_achieved': min_dist,
        'crashed': min_dist < R_MOON,
    }


def setup_hyperbolic_approach(r_p_target, v_inf, moon_pos_earth,
                               moon_vel_earth, side='leading',
                               soi_distance=None):
    """
    Set up initial conditions for a hyperbolic lunar flyby that will
    achieve the target periapsis r_p_target.

    Uses the exact conic equation to place the rocket on the hyperbolic
    trajectory at distance soi_distance from the Moon, with velocity
    computed from the vis-viva equation.

    The coordinate system in Moon-centered frame:
      Periapsis is along +x axis (θ = 0 at periapsis)
      Incoming branch: θ > 0, approaching periapsis

    Parameters
    ----------
    r_p_target : float
        Target closest approach to Moon center (km)
    v_inf : float
        Desired hyperbolic excess speed relative to Moon (km/s)
    moon_pos_earth : numpy.ndarray
        Moon position relative to Earth (km)
    moon_vel_earth : numpy.ndarray
        Moon velocity relative to Earth (km/s)
    side : str
        'leading' or 'trailing'
    soi_distance : float or None
        Starting distance from Moon. Default: R_SOI_MOON

    Returns
    -------
    dict
        rocket_pos_earth, rocket_vel_earth — initial conditions
    """
    if soi_distance is None:
        soi_distance = R_SOI_MOON

    mu = MU_MOON

    # Hyperbolic orbital elements
    a = mu / v_inf**2                    # |a| = mu/v_inf^2
    e = 1.0 + r_p_target / a             # > 1
    p = a * (e**2 - 1.0)                 # semi-latus rectum

    # Impact parameter
    b = r_p_target * np.sqrt((e + 1.0) / (e - 1.0))

    # True anomaly at SOI distance D
    # r = p / (1 + e*cos(θ)) → cos(θ) = (p/r - 1) / e
    cos_theta_0 = (p / soi_distance - 1.0) / e
    cos_theta_0 = np.clip(cos_theta_0, -1.0, 1.0)

    # For the incoming branch (before periapsis), θ is positive
    # and approaches theta_inf = arccos(-1/e) as r → ∞
    theta_0 = np.arccos(cos_theta_0)  # 0 to π

    # Position in Moon-centered frame (periapsis along +x)
    x_moon = soi_distance * np.cos(theta_0)
    y_moon = soi_distance * np.sin(theta_0)

    # Velocity in Moon-centered frame
    # For the incoming branch (before periapsis):
    #   v_r < 0 (r decreasing toward periapsis)
    #   v_θ < 0 (θ decreasing toward 0)
    # The formulas give magnitudes; we need to set signs for incoming branch
    sqrt_mu_p = np.sqrt(mu / p)
    v_r_mag = sqrt_mu_p * e * np.sin(theta_0)
    v_theta_mag = sqrt_mu_p * (1.0 + e * np.cos(theta_0))

    # Incoming branch: r and θ both decreasing → both v_r and v_θ are negative
    v_r = -v_r_mag
    v_theta = -v_theta_mag

    # Convert to Cartesian (Moon frame with periapsis along +x)
    cos_t = np.cos(theta_0)
    sin_t = np.sin(theta_0)
    vx_moon = v_r * cos_t - v_theta * sin_t
    vy_moon = v_r * sin_t + v_theta * cos_t

    # Verify: |v|² ≈ v_inf² + 2μ/r (within numerical precision)
    v_mag = np.sqrt(vx_moon**2 + vy_moon**2)

    # Now rotate the Moon-frame coordinates to align with the actual geometry
    # In the Moon frame, the approach direction (asymptote) is at angle
    # theta_inf = arccos(-1/e) from the +x axis.
    # The Earth is at direction: earth_dir_moon = (moon_pos → Earth)
    # We want the rocket to approach from the Earth direction.

    # Direction from Moon to Earth
    earth_dir_moon = -moon_pos_earth / np.linalg.norm(moon_pos_earth)
    earth_angle = np.arctan2(earth_dir_moon[1], earth_dir_moon[0])

    # The approach asymptote in the Moon frame makes angle +theta_inf
    # from periapsis (+x). For a flyby where rocket comes FROM Earth direction,
    # the approach asymptote should point FROM Earth TO Moon,
    # i.e., along -earth_dir_moon = toward Moon.
    theta_inf = np.arccos(-1.0 / e)

    # We need to rotate the Moon-frame coordinates so that:
    # - The approach asymptote (at angle theta_inf from periapsis) aligns with
    #   the direction FROM Earth TO Moon (-earth_dir_moon)
    # This means: rotation_angle + theta_inf = angle of (-earth_dir_moon)
    # → rotation_angle = angle of (-earth_dir_moon) - theta_inf
    approach_dir_moon = -earth_dir_moon  # from Earth toward Moon
    approach_angle = np.arctan2(approach_dir_moon[1], approach_dir_moon[0])

    # Account for leading/trailing side
    # The periapsis is offset from the Earth-Moon line by angle
    # leading: periapsis on one side; trailing: periapsis on the other
    if side == 'leading':
        # Periapsis angled so rocket passes on leading side of Moon
        rot_angle = approach_angle - theta_inf
    else:
        # Periapsis angled for trailing side
        rot_angle = approach_angle + theta_inf

    # Rotate position and velocity
    cos_r = np.cos(rot_angle)
    sin_r = np.sin(rot_angle)

    rocket_pos_moon = np.array([
        cos_r * x_moon - sin_r * y_moon,
        sin_r * x_moon + cos_r * y_moon,
    ])
    rocket_vel_moon = np.array([
        cos_r * vx_moon - sin_r * vy_moon,
        sin_r * vx_moon + cos_r * vy_moon,
    ])

    # Verify position is at correct distance
    actual_dist = np.linalg.norm(rocket_pos_moon)

    # Convert to Earth frame
    rocket_pos_earth = moon_pos_earth + rocket_pos_moon
    rocket_vel_earth = moon_vel_earth + rocket_vel_moon

    return {
        'rocket_pos_earth': rocket_pos_earth,
        'rocket_vel_earth': rocket_vel_earth,
        'impact_parameter': b,
        'soi_distance': soi_distance,
        'eccentricity': e,
        'semi_major': a,
        'theta_0_rad': theta_0,
        'theta_inf_rad': theta_inf,
        'v_at_soi': v_mag,
        'actual_soi_dist': actual_dist,
    }


# ============================================================================
# Coordinate Transformations
# ============================================================================

def heliocentric_to_geocentric(pos_helio, vel_helio, earth_state_helio):
    """Convert from heliocentric to geocentric coordinates."""
    e_pos, e_vel = earth_state_helio
    return pos_helio - e_pos, vel_helio - e_vel


def geocentric_to_heliocentric(pos_geo, vel_geo, earth_state_helio):
    """Convert from geocentric to heliocentric coordinates."""
    e_pos, e_vel = earth_state_helio
    return pos_geo + e_pos, vel_geo + e_vel


def geocentric_to_selenocentric(pos_geo, vel_geo, moon_state_geo):
    """Convert from geocentric to selenocentric coordinates."""
    m_pos, m_vel = moon_state_geo
    return pos_geo - m_pos, vel_geo - m_vel


def selenocentric_to_geocentric(pos_sel, vel_sel, moon_state_geo):
    """Convert from selenocentric to geocentric coordinates."""
    m_pos, m_vel = moon_state_geo
    return pos_sel + m_pos, vel_sel + m_vel


# ============================================================================
# Core Lunar Assist Integrated Interface
# ============================================================================

def compute_lunar_assist(rocket_helio_pos, rocket_helio_vel,
                          earth_helio_pos, earth_helio_vel,
                          moon_helio_pos, moon_helio_vel,
                          r_p, side='leading', analytical=True):
    """
    Complete lunar gravity assist computation.

    Handles all coordinate transformations and returns results
    in both geocentric and heliocentric frames.

    Parameters
    ----------
    rocket_helio_pos : numpy.ndarray
        Rocket position in heliocentric frame (km)
    rocket_helio_vel : numpy.ndarray
        Rocket velocity in heliocentric frame (km/s)
    earth_helio_pos, earth_helio_vel : numpy.ndarray
        Earth state in heliocentric frame
    moon_helio_pos, moon_helio_vel : numpy.ndarray
        Moon state in heliocentric frame
    r_p : float
        Closest approach distance to Moon (km)
    side : str
        'leading' or 'trailing'
    analytical : bool
        True for analytical model, False for numerical

    Returns
    -------
    dict
        Complete assist results
    """
    # Convert to geocentric
    rocket_geo_pos, rocket_geo_vel = heliocentric_to_geocentric(
        rocket_helio_pos, rocket_helio_vel,
        (earth_helio_pos, earth_helio_vel))

    moon_geo_pos, moon_geo_vel = heliocentric_to_geocentric(
        moon_helio_pos, moon_helio_vel,
        (earth_helio_pos, earth_helio_vel))

    if analytical:
        result = compute_moon_assist_delta_v(
            r_p, rocket_geo_pos, rocket_geo_vel,
            moon_geo_pos, moon_geo_vel, side)
    else:
        result = numerical_lunar_assist(
            rocket_geo_pos, rocket_geo_vel,
            moon_geo_pos, moon_geo_vel, r_p, side)

    # Convert back to heliocentric
    if analytical:
        result['rocket_helio_pos_new'], result['rocket_helio_vel_new'] = \
            geocentric_to_heliocentric(
                result['rocket_pos_earth_new'],
                result['rocket_vel_earth_new'],
                (earth_helio_pos, earth_helio_vel))
    else:
        result['rocket_helio_pos_new'], result['rocket_helio_vel_new'] = \
            geocentric_to_heliocentric(
                result['rocket_pos_final'],
                result['rocket_vel_final'],
                (earth_helio_pos, earth_helio_vel))

    return result


# ============================================================================
# Test and Verification
# ============================================================================

def compare_analytical_numerical(r_p_target, v_inf, moon_pos_earth,
                                 moon_vel_earth, side='leading',
                                 dt=60.0):
    """
    Compare analytical and numerical lunar gravity assist models
    using the SAME Moon-relative velocity at SOI entry.

    Both models receive identical v_inf vector at the Moon's SOI
    boundary. The analytical model computes the deflection using
    the hyperbolic formula. The numerical model integrates the
    Moon-centered 2-body problem.

    This is the verification function for Rule 12.
    """
    # --- Common initial conditions ---
    # Compute v_inf vector: rocket approaches from Earth direction
    approach_dir = moon_pos_earth / np.linalg.norm(moon_pos_earth)
    # For approach from Earth toward Moon:
    earth_to_moon = approach_dir
    v_inf_vec = earth_to_moon * v_inf

    # Rocket at SOI boundary, approaching Moon
    rocket_pos_at_soi = moon_pos_earth - earth_to_moon * R_SOI_MOON
    rocket_vel_at_soi = moon_vel_earth + v_inf_vec

    # --- Analytical model ---
    anal_result = analytical_lunar_assist(
        r_p_target, v_inf_vec, moon_vel_earth, side)

    # --- Numerical model (Moon-centered patched conic) ---
    # Start just inside SOI so the numerical model immediately
    # enters Phase 2 (Moon-centered propagation)
    rocket_pos_at_soi_inner = moon_pos_earth - earth_to_moon * (R_SOI_MOON * 0.99)

    num_result = numerical_lunar_assist(
        rocket_pos_at_soi_inner, rocket_vel_at_soi,
        moon_pos_earth, moon_vel_earth, r_p_target, side, dt=dt)

    # --- Compare results ---
    delta_anal = anal_result['deflection']['delta']
    delta_deg_anal = np.degrees(delta_anal)
    delta_deg_num = num_result['deflection_numerical_deg']

    v_inf_out_anal = np.linalg.norm(anal_result['v_inf_out'])
    v_inf_out_num = num_result['v_inf_out_mag']

    delta_v_anal_mag = np.linalg.norm(anal_result['delta_v_earth'])
    delta_v_num_mag = num_result['delta_v_earth_mag']

    r_p_achieved = num_result['min_dist']
    r_p_error_pct = (abs(r_p_achieved - r_p_target) / r_p_target * 100
                     if r_p_target > 0 else float('inf'))

    # Deflection comparison thresholds:
    # - For the same v_inf vector, analytical and numerical should agree
    #   on deflection angle within 1% (both use Moon-centered 2-body)
    # - r_p_achieved may differ from r_p_target because the approach
    #   direction in the analytical model doesn't encode r_p targeting;
    #   the analytical formula gives deflection FOR a given r_p,
    #   the numerical model achieves whatever r_p the trajectory gives

    delta_diff_pct = (abs(delta_deg_anal - delta_deg_num)
                      / delta_deg_anal * 100 if delta_deg_anal > 0 else 0)
    v_inf_diff_pct = (abs(v_inf_out_num - v_inf_out_anal)
                      / v_inf_out_anal * 100 if v_inf_out_anal > 0 else 0)
    dv_diff_pct = (abs(delta_v_num_mag - delta_v_anal_mag)
                   / max(delta_v_anal_mag, 1e-10) * 100)

    comparison = {
        'r_p_target': r_p_target,
        'r_p_achieved_numerical': r_p_achieved,
        'r_p_error_pct': r_p_error_pct,
        'deflection_analytical_deg': delta_deg_anal,
        'deflection_numerical_deg': delta_deg_num,
        'deflection_diff_pct': delta_diff_pct,
        'v_inf_in': v_inf,
        'v_inf_out_analytical': v_inf_out_anal,
        'v_inf_out_numerical': v_inf_out_num,
        'v_inf_conservation_pct': v_inf_diff_pct,
        'delta_v_analytical_mag': delta_v_anal_mag,
        'delta_v_numerical_mag': delta_v_num_mag,
        'delta_v_diff_pct': dv_diff_pct,
        'crashed': num_result['crashed'],
        'consistent': (delta_diff_pct < 1.0 and not num_result['crashed']),
    }

    return comparison


def test_lunar_assist():
    """Test lunar gravity assist with analytical/numerical comparison."""
    print("=" * 70)
    print("Lunar Gravity Assist — Analytical vs Numerical Comparison")
    print("=" * 70)

    # Moon at nominal distance, orbiting at ~1.022 km/s
    moon_dist = 384400.0
    moon_vel_mag = 1.022
    moon_pos = np.array([moon_dist, 0.0])
    moon_vel = np.array([0.0, moon_vel_mag])

    # Test cases: use setup_hyperbolic_approach to ensure numerical model
    # starts on the correct hyperbola
    test_cases = [
        {'r_p': R_MOON + 5000, 'v_inf': 2.0, 'side': 'leading'},
        {'r_p': R_MOON + 5000, 'v_inf': 2.0, 'side': 'trailing'},
        {'r_p': R_MOON + 2000, 'v_inf': 3.0, 'side': 'leading'},
        {'r_p': R_MOON + 10000, 'v_inf': 1.5, 'side': 'leading'},
    ]

    all_pass = True
    for tc in test_cases:
        r_p = tc['r_p']
        v_inf = tc['v_inf']
        side = tc['side']

        print(f"\n--- r_p={r_p:.0f} km ({r_p/R_MOON:.2f} Rm), "
              f"v_inf={v_inf:.1f} km/s, {side} ---")

        # --- Numerical model: properly targeted hyperbolic approach ---
        init = setup_hyperbolic_approach(
            r_p, v_inf, moon_pos, moon_vel, side)

        num_result = numerical_lunar_assist(
            init['rocket_pos_earth'], init['rocket_vel_earth'],
            moon_pos, moon_vel, r_p, side, dt=60.0)

        # --- Analytical model: same v_inf at SOI ---
        v_inf_in_num = num_result['v_inf_in']
        v_inf_in_mag = np.linalg.norm(v_inf_in_num)

        anal_result = analytical_lunar_assist(
            r_p, v_inf_in_num, moon_vel, side)

        # --- Comparison ---
        delta_anal = np.degrees(anal_result['deflection']['delta'])
        delta_num = num_result['deflection_numerical_deg']
        delta_diff = abs(delta_anal - delta_num)
        delta_diff_pct = delta_diff / delta_anal * 100 if delta_anal > 0 else 0

        r_p_achieved = num_result['min_dist']
        r_p_err_pct = abs(r_p_achieved - r_p) / r_p * 100 if r_p > 0 else 0

        v_inf_out_anal = np.linalg.norm(anal_result['v_inf_out'])
        v_inf_out_num = num_result['v_inf_out_mag']

        dv_anal = np.linalg.norm(anal_result['delta_v_earth'])
        dv_num = num_result['delta_v_earth_mag']
        dv_diff_pct = abs(dv_anal - dv_num) / max(dv_anal, 1e-10) * 100

        crashed = num_result['crashed']

        print(f"  Analytical deflection: {delta_anal:.2f}°")
        print(f"  Numerical deflection:  {delta_num:.2f}°")
        print(f"  Deflection diff:       {delta_diff:.2f}° ({delta_diff_pct:.1f}%)")
        print(f"  Target r_p:     {r_p:.0f} km")
        print(f"  Achieved r_p:   {r_p_achieved:.0f} km (err {r_p_err_pct:.1f}%)")
        print(f"  |v_inf| out (anal): {v_inf_out_anal:.4f} km/s")
        print(f"  |v_inf| out (num):  {v_inf_out_num:.4f} km/s")
        print(f"  |Δv| (anal):  {dv_anal:.4f} km/s")
        print(f"  |Δv| (num):   {dv_num:.4f} km/s (diff {dv_diff_pct:.1f}%)")
        print(f"  Crashed:      {crashed}")

        # < 5% deflection difference = consistent
        consistent = (delta_diff_pct < 5.0 and not crashed
                      and r_p_err_pct < 50)
        if not consistent:
            print(f"  WARNING: large discrepancy!")
            all_pass = False
        else:
            print(f"  CONSISTENT ✓")

    print(f"\n{'='*70}")
    print(f"Overall: {'ALL CONSISTENT' if all_pass else 'SOME WARNINGS'}")
    return all_pass


if __name__ == '__main__':
    test_lunar_assist()
