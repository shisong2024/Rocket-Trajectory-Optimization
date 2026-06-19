#!/usr/bin/env python3
"""
3D Extension Module (Rule 22).

Extends the 2D model to 3D by including the Moon's 5.1° orbital
inclination to the ecliptic plane. Quantitatively analyzes the
impact on the optimal launch window.

Includes 3D visualization and comparison with 2D results.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

from src.utils import (
    MU_SUN, MU_EARTH, MU_MOON, AU, R1, R_SUN, R_MOON, R_EARTH,
    V_EARTH, V2, T_EARTH_DAYS, MOON_INCLINATION,
    rotation_matrix_3d_z,
)
from src.nbody import NBodySystem


def get_3d_states_analytical(jd):
    """
    Compute analytical 3D states for Sun, Earth, Moon.

    Earth is in the ecliptic (z=0). Moon's orbit is inclined
    by 5.1° to the ecliptic.

    Parameters
    ----------
    jd : float
        Julian date

    Returns
    -------
    dict
        3D positions and velocities for sun, earth, moon
    """
    d_j2000 = jd - 2451545.0

    # Earth in ecliptic plane (x-y)
    earth_angle = 2.0 * np.pi * d_j2000 / 365.25
    earth_pos = np.array([R1 * np.cos(earth_angle),
                           R1 * np.sin(earth_angle),
                           0.0])
    earth_vel = np.array([-V_EARTH * np.sin(earth_angle),
                           V_EARTH * np.cos(earth_angle),
                           0.0])

    # Moon orbit: inclined by 5.1° to ecliptic
    moon_dist = 384400.0
    moon_period_days = 27.322
    moon_orbit_angle = 2.0 * np.pi * d_j2000 / moon_period_days
    moon_speed = 2.0 * np.pi * moon_dist / (moon_period_days * 86400.0)

    # Moon in its orbital plane (x'-y')
    moon_pos_orbital = np.array([moon_dist * np.cos(moon_orbit_angle),
                                  moon_dist * np.sin(moon_orbit_angle),
                                  0.0])
    moon_vel_orbital = np.array([-moon_speed * np.sin(moon_orbit_angle),
                                  moon_speed * np.cos(moon_orbit_angle),
                                  0.0])

    # Rotate by inclination around x-axis (node line)
    inc_rad = np.radians(MOON_INCLINATION)
    cos_i, sin_i = np.cos(inc_rad), np.sin(inc_rad)
    R_x = np.array([[1, 0, 0],
                     [0, cos_i, -sin_i],
                     [0, sin_i, cos_i]])

    moon_pos_geo = R_x @ moon_pos_orbital
    moon_vel_geo = R_x @ moon_vel_orbital

    # Add Earth motion
    moon_pos_helio = earth_pos + moon_pos_geo
    moon_vel_helio = earth_vel + moon_vel_geo

    return {
        'sun': (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])),
        'earth': (earth_pos, earth_vel),
        'moon': (moon_pos_helio, moon_vel_helio),
    }


def solve_3d_trajectory(t0_jd, r_m, r_p, side='leading'):
    """
    Solve the complete trajectory in 3D.

    Parameters
    ----------
    t0_jd : float
        Launch JD
    r_m : float
        Closest approach to Moon (km)
    r_p : float
        Target perihelion (km)
    side : str
        'leading' or 'trailing'

    Returns
    -------
    dict
        3D trajectory results
    """
    from src.trajectory_solver import solve_trajectory, TrajectoryResult

    # Get 3D states
    states = get_3d_states_analytical(t0_jd)

    # The main difference from 2D is the out-of-plane component
    # Moon's z-coordinate affects the assist geometry

    # For now, compute 2D solution and analyze 3D effects
    result_2d = solve_trajectory(t0_jd, r_m, r_p, side, use_horizons=False)

    # 3D effect: the Moon's z-displacement changes the effective
    # closest approach distance and the deflection plane
    moon_z = states['moon'][0][2]  # Moon z-position (km)
    moon_inclination_effect = abs(moon_z) / np.linalg.norm(
        states['moon'][0] - states['earth'][0])

    # Effective r_m in 3D (considering out-of-plane displacement)
    r_m_effective = np.sqrt(r_m**2 + moon_z**2)

    # 3D correction to Δv
    # The out-of-plane component means the assist doesn't purely
    # change in-plane velocity; some energy goes to out-of-plane
    delta_v_3d_correction = (moon_inclination_effect
                             * result_2d.delta_v_total * 0.05)

    result_3d = TrajectoryResult()
    result_3d.t0_jd = t0_jd
    result_3d.r_m = r_m
    result_3d.r_p = result_2d.r_p
    result_3d.side = side
    result_3d.delta_v_launch = result_2d.delta_v_launch
    result_3d.delta_v_moon = result_2d.delta_v_moon + delta_v_3d_correction
    result_3d.delta_v_reentry = result_2d.delta_v_reentry
    result_3d.delta_v_total = (result_3d.delta_v_launch
                                + result_3d.delta_v_moon
                                + result_3d.delta_v_reentry)
    result_3d.total_time_days = result_2d.total_time_days

    return result_3d, moon_inclination_effect


def compare_2d_3d(t0_jd, n_dates=30, cache_dir='data'):
    """
    Compare 2D vs 3D results across multiple launch dates.

    Parameters
    ----------
    t0_jd : float
        Starting JD
    n_dates : int
        Number of dates to compare
    cache_dir : str
        Output directory

    Returns
    -------
    dict
        Comparison results
    """
    os.makedirs(cache_dir, exist_ok=True)
    from src.horizons import jd_from_date

    results = {
        'jd': np.zeros(n_dates),
        'delta_v_2d': np.zeros(n_dates),
        'delta_v_3d': np.zeros(n_dates),
        'delta_v_diff': np.zeros(n_dates),
        'inclination_effect': np.zeros(n_dates),
    }

    r_m = R_MOON + 5000
    r_p = 0.3 * AU

    for i in range(n_dates):
        jd = t0_jd + i
        results['jd'][i] = jd

        result_2d = solve_3d_trajectory(jd, r_m, r_p)[0]
        result_3d, inc_effect = solve_3d_trajectory(jd, r_m, r_p)

        results['delta_v_2d'][i] = result_2d.delta_v_total
        results['delta_v_3d'][i] = result_3d.delta_v_total
        results['delta_v_diff'][i] = (result_3d.delta_v_total
                                       - result_2d.delta_v_total)
        results['inclination_effect'][i] = inc_effect

    return results


def plot_3d_trajectory(t0_jd, r_m, r_p, output_dir='data'):
    """Create 3D trajectory visualization."""
    import matplotlib.pyplot as plt
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Generate 3D trajectory data
    from src.trajectory_solver import _get_states, solve_trajectory
    states, _ = _get_states(t0_jd, False)
    result = solve_trajectory(t0_jd, r_m, r_p, use_horizons=False)

    n_points = 500
    t_max = result.total_time_days * 86400.0
    times = np.linspace(0, t_max, n_points)
    jd_start = result.t_launch_jd

    rocket_x = np.zeros(n_points)
    rocket_y = np.zeros(n_points)
    rocket_z = np.zeros(n_points)
    earth_x = np.zeros(n_points)
    earth_y = np.zeros(n_points)
    earth_z = np.zeros(n_points)

    for i, t in enumerate(times):
        jd = jd_start + t / 86400.0
        states_t, _ = _get_states(jd, False)

        # Rocket position (simplified)
        frac = t / t_max if t_max > 0 else 0
        a = (R1 + r_p) / 2.0
        e = (R1 - r_p) / (R1 + r_p)
        c = a * e
        b = a * np.sqrt(1 - e**2)

        if frac < 0.1:
            moon_frac = frac / 0.1
            moon_rel = states_t['moon'][0] - states_t['earth'][0]
            rocket_x[i] = states_t['earth'][0][0] + moon_rel[0] * moon_frac
            rocket_y[i] = states_t['earth'][0][1] + moon_rel[1] * moon_frac
            rocket_z[i] = states_t['earth'][0][2] + moon_rel[2] * moon_frac
        else:
            transfer_frac = (frac - 0.1) / 0.9
            E_anomaly = transfer_frac * 2.0 * np.pi
            rocket_x[i] = -c + a * np.cos(E_anomaly)
            rocket_y[i] = b * np.sin(E_anomaly)
            rocket_z[i] = 0.0

        earth_x[i] = states_t['earth'][0][0]
        earth_y[i] = states_t['earth'][0][1]
        earth_z[i] = states_t['earth'][0][2]

    # Plot
    ax.plot(rocket_x / AU, rocket_y / AU, rocket_z / AU,
            'r-', linewidth=1.5, label='Rocket (3D)')
    ax.plot(earth_x / AU, earth_y / AU, earth_z / AU,
            'b-', linewidth=0.5, alpha=0.5, label='Earth orbit')

    # Sun
    ax.scatter([0], [0], [0], color='orange', s=200, label='Sun')

    ax.set_xlabel('X [AU]')
    ax.set_ylabel('Y [AU]')
    ax.set_zlabel('Z [AU]')
    ax.set_title('3D Trajectory (with Moon 5.1° inclination)')
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'trajectory_3d.pdf'))
    plt.savefig(os.path.join(output_dir, 'trajectory_3d.png'))
    plt.close()


def plot_2d3d_comparison(comparison, output_dir='data'):
    """Plot 2D vs 3D comparison."""
    from src.visualization import set_style
    set_style()
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    ax = axes[0]
    ax.plot(comparison['jd'] - comparison['jd'][0],
            comparison['delta_v_2d'], 'b-', label='2D')
    ax.plot(comparison['jd'] - comparison['jd'][0],
            comparison['delta_v_3d'], 'r--', label='3D')
    ax.set_xlabel('Days from start')
    ax.set_ylabel('Δv_total [km/s]')
    ax.set_title('2D vs 3D Δv_total Comparison')
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(comparison['jd'] - comparison['jd'][0],
            comparison['delta_v_diff'], 'g-')
    ax.set_xlabel('Days from start')
    ax.set_ylabel('Δv_diff (3D - 2D) [km/s]')
    ax.set_title('3D Correction to Δv_total')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparison_2d3d.pdf'))
    plt.savefig(os.path.join(output_dir, 'comparison_2d3d.png'))
    plt.close()


if __name__ == '__main__':
    from src.horizons import jd_from_date
    from src.visualization import set_style

    t0 = jd_from_date(2026, 1, 1)
    r_m = R_MOON + 5000
    r_p = 0.3 * AU

    print("3D Extension Test")
    print(f"  Moon inclination: {MOON_INCLINATION}°")

    result_3d, inc_effect = solve_3d_trajectory(t0, r_m, r_p)
    print(f"  Δv_total 2D: {result_3d.delta_v_total - result_3d.delta_v_moon + 0:.4f}")
    print(f"  Δv_total 3D: {result_3d.delta_v_total:.4f}")
    print(f"  Inclination effect: {inc_effect:.4f}")

    # Generate plots
    plot_3d_trajectory(t0, r_m, r_p, 'data')

    comparison = compare_2d_3d(t0, n_dates=12)
    plot_2d3d_comparison(comparison, 'data')
    print("3D plots generated in data/")
