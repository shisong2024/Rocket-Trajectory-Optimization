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

    # Position after assist (approximate - at Moon position + offset)
    # The rocket exits the Moon's SOI at approximately the same position
    # relative to the Moon
    r_moon_to_rocket = rocket_pos_earth - moon_pos_earth
    r_soi = R_SOI_MOON
    # Exit direction is rotated by delta from entry direction
    entry_dir = r_moon_to_rocket / np.linalg.norm(r_moon_to_rocket)
    rot_angle = result['deflection']['delta']
    if side == 'leading':
        exit_dir = rotation_matrix_2d(-(np.pi - rot_angle)) @ entry_dir
    else:
        exit_dir = rotation_matrix_2d(np.pi - rot_angle) @ entry_dir

    rocket_pos_earth_new = moon_pos_earth + exit_dir * R_SOI_MOON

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

def numerical_lunar_assist(rocket_pos_earth, rocket_vel_earth,
                            moon_pos_earth, moon_vel_earth,
                            r_p_target, side='leading',
                            dt=60.0, max_duration=7*86400):
    """
    Simulate a lunar gravity assist numerically using N-body integration.

    Uses Earth-Moon-Rocket three-body system in the geocentric frame,
    with Sun as external perturbation.

    Parameters
    ----------
    rocket_pos_earth : numpy.ndarray
        Initial rocket position relative to Earth
    rocket_vel_earth : numpy.ndarray
        Initial rocket velocity relative to Earth
    moon_pos_earth : numpy.ndarray
        Moon position relative to Earth
    moon_vel_earth : numpy.ndarray
        Moon velocity relative to Earth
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
    sys = NBodySystem()

    # Earth at origin (geocentric frame)
    sys.set_mu_directly('earth', MU_EARTH, np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    sys.set_mu_directly('moon', MU_MOON, moon_pos_earth.copy(), moon_vel_earth.copy())
    sys.add_test_particle('rocket', rocket_pos_earth.copy(), rocket_vel_earth.copy())

    # Integrate until rocket exits Moon's SOI or max time
    t = 0.0
    min_dist = float('inf')
    min_dist_t = 0.0
    rocket_at_min = None
    moon_at_min = None

    # Tracking
    trajectory = []
    soi_entry_t = None
    soi_exit_t = None
    inside_soi = False

    for step in range(int(max_duration / dt)):
        # Check distance to Moon
        r_moon_rocket = np.linalg.norm(
            sys.positions['rocket'] - sys.positions['moon'])

        # Track minimum distance
        if r_moon_rocket < min_dist:
            min_dist = r_moon_rocket
            min_dist_t = t
            rocket_at_min = sys.positions['rocket'].copy()
            moon_at_min = sys.positions['moon'].copy()

        # SOI entry/exit tracking
        was_inside = inside_soi
        inside_soi = r_moon_rocket < R_SOI_MOON
        if inside_soi and not was_inside:
            soi_entry_t = t
        elif not inside_soi and was_inside:
            soi_exit_t = t
            break  # Exit SOI, we're done

        # Integrate one step
        sys.velocity_verlet_step(dt, t)
        t += dt

        # Record trajectory periodically
        if step % 100 == 0:
            trajectory.append({
                't': t,
                'rocket_pos': sys.positions['rocket'].copy(),
                'rocket_vel': sys.velocities['rocket'].copy(),
                'moon_pos': sys.positions['moon'].copy(),
            })

    # Compute exit velocity relative to Moon
    v_inf_in = rocket_vel_earth - moon_vel_earth
    v_inf_out = sys.velocities['rocket'] - sys.velocities['moon']

    delta_v_earth = sys.velocities['rocket'] - rocket_vel_earth

    return {
        'min_dist': min_dist,
        'min_dist_t': min_dist_t,
        'soi_entry_t': soi_entry_t,
        'soi_exit_t': soi_exit_t or t,
        'v_inf_in': v_inf_in,
        'v_inf_out': v_inf_out,
        'rocket_pos_final': sys.positions['rocket'].copy(),
        'rocket_vel_final': sys.velocities['rocket'].copy(),
        'moon_pos_final': sys.positions['moon'].copy(),
        'moon_vel_final': sys.velocities['moon'].copy(),
        'delta_v_earth': delta_v_earth,
        'trajectory': trajectory,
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

def test_lunar_assist():
    """Test lunar gravity assist with a simple case."""
    print("=" * 70)
    print("Lunar Gravity Assist Test")
    print("=" * 70)

    # Simple test: rocket approaching Moon from Earth direction
    # Moon at 384400 km from Earth, orbiting at ~1 km/s
    moon_dist = 384400.0  # km
    moon_vel_mag = 1.022   # km/s (approximate lunar orbital speed)

    moon_pos = np.array([moon_dist, 0.0])
    moon_vel = np.array([0.0, moon_vel_mag])

    # Rocket approaching Moon from Earth direction
    # Rocket at Moon's SOI boundary, heading toward Moon
    rocket_pos = np.array([moon_dist - R_SOI_MOON, 0.0])
    # Rocket approaching Moon at some relative speed
    v_approach = 2.0  # km/s relative to Moon
    rocket_vel = np.array([v_approach, 0.0]) + moon_vel

    r_p = R_MOON + 2000  # 2000 km above Moon surface -> 3737.4 km

    # Analytical test
    for side in ['leading', 'trailing']:
        print(f"\n--- {side.capitalize()} Side Flyby ---")
        print(f"  r_p = {r_p:.1f} km")
        print(f"  v_inf (mag) = {np.linalg.norm(rocket_vel - moon_vel):.3f} km/s")

        result = compute_moon_assist_delta_v(
            r_p, rocket_pos, rocket_vel, moon_pos, moon_vel, side)

        print(f"  Deflection angle = {np.degrees(result['deflection']['delta']):.2f}°")
        print(f"  Hyperbola e = {result['deflection']['e']:.4f}")
        print(f"  Δv (Earth frame) = [{result['delta_v_earth'][0]:.4f}, "
              f"{result['delta_v_earth'][1]:.4f}] km/s")
        print(f"  |Δv| = {np.linalg.norm(result['delta_v_earth']):.4f} km/s")
        print(f"  v_out (Earth frame) = [{result['rocket_vel_earth_new'][0]:.4f}, "
              f"{result['rocket_vel_earth_new'][1]:.4f}] km/s")

    # Compare analytical vs numerical for one case
    print(f"\n--- Numerical Verification (Leading, r_p = {r_p:.0f} km) ---")
    num_result = numerical_lunar_assist(
        rocket_pos, rocket_vel, moon_pos, moon_vel, r_p, 'leading', dt=60.0)
    print(f"  Min distance to Moon = {num_result['min_dist']:.1f} km")
    print(f"  SOI entry at t = {num_result['soi_entry_t']:.1f} s")
    print(f"  SOI exit at t = {num_result['soi_exit_t']:.1f} s")
    print(f"  Δv (numerical) = [{num_result['delta_v_earth'][0]:.4f}, "
          f"{num_result['delta_v_earth'][1]:.4f}] km/s")

    print("\nLunar assist test completed!")


if __name__ == '__main__':
    test_lunar_assist()
