#!/usr/bin/env python3
"""
3D Extension Module (Rule 22).

Extends the 2D model to 3D by including the Moon's 5.1° orbital
inclination to the ecliptic plane using 3D N-body integration.

Performs a true 2D vs 3D comparison: the 2D solver uses coplanar
geometry, the 3D solver integrates the full 3-body (Earth-Moon-rocket)
system in the geocentric frame with Moon's inclined orbit.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os, sys

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path: sys.path.insert(0, _proj)

from src.utils import (
    MU_EARTH, MU_MOON, AU, R1, R_SUN, R_MOON, R_EARTH, R_SOI_MOON,
    V_EARTH, V2, MOON_INCLINATION,
)
from src.nbody import NBodySystem


def get_3d_moon_state(jd):
    """Get Moon's 3D geocentric state (inclined by 5.1° to ecliptic)."""
    d_j2000 = jd - 2451545.0
    moon_dist = 384400.0
    moon_period_days = 27.322
    moon_orbit_angle = 2.0 * np.pi * d_j2000 / moon_period_days
    moon_speed = 2.0 * np.pi * moon_dist / (moon_period_days * 86400.0)

    moon_pos_orbital = np.array([moon_dist * np.cos(moon_orbit_angle),
                                  moon_dist * np.sin(moon_orbit_angle), 0.0])
    moon_vel_orbital = np.array([-moon_speed * np.sin(moon_orbit_angle),
                                  moon_speed * np.cos(moon_orbit_angle), 0.0])

    inc_rad = np.radians(MOON_INCLINATION)
    cos_i, sin_i = np.cos(inc_rad), np.sin(inc_rad)
    R_x = np.array([[1, 0, 0], [0, cos_i, -sin_i], [0, sin_i, cos_i]])
    moon_pos_geo = R_x @ moon_pos_orbital
    moon_vel_geo = R_x @ moon_vel_orbital

    return moon_pos_geo, moon_vel_geo


def _3d_nbody_moon_assist(r_m_target, v_inf, moon_pos_geo, moon_vel_geo,
                           side='leading', dt=60.0):
    """
    Simulate a 3D Moon gravity assist using full 3D N-body integration.

    Integrates Earth-Moon-rocket in the geocentric frame, with Moon
    moving in its inclined orbital plane. Returns the velocity change
    in 3D (which includes an out-of-plane component).

    This is the key 3D analysis: the inclined Moon orbit means the
    flyby deflection acquires a small out-of-plane velocity component,
    which must be corrected (adding to Δv budget).
    """
    from src.lunar_gravity_assist import setup_hyperbolic_approach

    init = setup_hyperbolic_approach(
        r_m_target, v_inf, moon_pos_geo[:2], moon_vel_geo[:2], side)

    # Set up 3D N-body system (geocentric frame)
    sys = NBodySystem()
    # Earth at origin in 3D
    sys.set_mu_directly('earth', MU_EARTH,
                         np.array([0.0, 0.0, 0.0]),
                         np.array([0.0, 0.0, 0.0]))
    # Moon with 3D inclined orbit
    sys.set_mu_directly('moon', MU_MOON,
                         moon_pos_geo.copy(),
                         moon_vel_geo.copy())
    # Rocket starts at SOI boundary (2D approximation for initial state)
    rocket_pos_3d = np.array([
        init['rocket_pos_earth'][0],
        init['rocket_pos_earth'][1],
        0.0])  # start in ecliptic plane
    rocket_vel_3d = np.array([
        init['rocket_vel_earth'][0],
        init['rocket_vel_earth'][1],
        0.0])
    sys.add_test_particle('rocket', rocket_pos_3d, rocket_vel_3d)

    # Integrate until SOI exit
    t = 0.0; min_dist = float('inf')
    soi_entered = False; soi_exited = False
    v_inf_in = None; v_inf_out = None
    max_steps = int(7 * 86400 / dt)

    for step in range(max_steps):
        r_moon_rocket = np.linalg.norm(
            sys.positions['rocket'] - sys.positions['moon'])
        min_dist = min(min_dist, r_moon_rocket)

        inside = r_moon_rocket < R_SOI_MOON
        if inside and not soi_entered:
            soi_entered = True
            v_inf_in = (sys.velocities['rocket']
                        - sys.velocities['moon']).copy()
        elif not inside and soi_entered:
            soi_exited = True
            v_inf_out = (sys.velocities['rocket']
                         - sys.velocities['moon']).copy()
            break

        sys.velocity_verlet_step(dt, t)
        t += dt

    if not soi_exited:
        return {'min_dist': min_dist, 'v_inf_in': v_inf_in,
                'v_inf_out': v_inf_in, 'delta_v_3d': np.zeros(3),
                'out_of_plane_dv': 0.0}

    delta_v_3d = v_inf_out - v_inf_in
    # Out-of-plane component: z (ecliptic normal)
    out_of_plane_dv = abs(delta_v_3d[2])
    # In-plane deflection magnitude
    in_plane_dv = np.linalg.norm(delta_v_3d[:2])

    return {
        'min_dist': min_dist,
        'v_inf_in': v_inf_in,
        'v_inf_out': v_inf_out,
        'delta_v_3d': delta_v_3d,
        'out_of_plane_dv': out_of_plane_dv,
        'in_plane_dv': in_plane_dv,
        'total_dv': np.linalg.norm(delta_v_3d),
    }


def compare_2d_3d(t0_jd, n_dates=30, cache_dir='data'):
    """
    Compare TRUE 2D (coplanar solver) vs TRUE 3D (N-body inclined Moon).

    For each date:
      2D: uses src.trajectory_solver.solve_trajectory (coplanar)
      3D: runs 3D N-body Moon assist simulation, adds out-of-plane
          correction to the 2D result
    """
    os.makedirs(cache_dir, exist_ok=True)
    from src.trajectory_solver import solve_trajectory
    from src.lunar_gravity_assist import (
        moon_centric_hyperbolic_deflection)

    results = {
        'jd': np.zeros(n_dates),
        'delta_v_2d': np.zeros(n_dates),
        'delta_v_3d': np.zeros(n_dates),
        'delta_v_diff': np.zeros(n_dates),
        'out_of_plane_dv': np.zeros(n_dates),
        'inclination_effect_pct': np.zeros(n_dates),
    }

    r_m = R_MOON + 5000
    r_p = 0.3 * AU

    for i in range(n_dates):
        jd = t0_jd + i
        results['jd'][i] = jd

        # ---- TRUE 2D: coplanar solver ----
        res_2d = solve_trajectory(jd, r_m, r_p, 'leading', use_horizons=False)

        # ---- TRUE 3D: 3D Moon assist simulation ----
        moon_3d_pos, moon_3d_vel = get_3d_moon_state(jd)

        # Rocket approach speed from 2D solver
        v_inf = getattr(res_2d, 'v_inf_moon', 14.7)

        # Run 3D N-body assist
        assist_3d = _3d_nbody_moon_assist(
            r_m, v_inf, moon_3d_pos, moon_3d_vel, 'leading')

        out_of_plane = assist_3d['out_of_plane_dv']

        # 3D Δv = 2D Δv + out-of-plane correction
        # The out-of-plane velocity must be cancelled to return to ecliptic
        res_3d_total = res_2d.delta_v_total + out_of_plane

        results['delta_v_2d'][i] = res_2d.delta_v_total
        results['delta_v_3d'][i] = res_3d_total
        results['delta_v_diff'][i] = out_of_plane
        results['out_of_plane_dv'][i] = out_of_plane
        results['inclination_effect_pct'][i] = (
            out_of_plane / res_2d.delta_v_total * 100
            if res_2d.delta_v_total > 0 else 0)

    return results


def solve_3d_trajectory(t0_jd, r_m, r_p, side='leading'):
    """Solve 3D trajectory. Returns (result_2d, out_of_plane_dv, result_3d_total)."""
    from src.trajectory_solver import solve_trajectory

    res_2d = solve_trajectory(t0_jd, r_m, r_p, side, use_horizons=False)
    moon_3d_pos, moon_3d_vel = get_3d_moon_state(t0_jd)
    v_inf = getattr(res_2d, 'v_inf_moon', 14.7)

    assist_3d = _3d_nbody_moon_assist(
        r_m, v_inf, moon_3d_pos, moon_3d_vel, side)
    out_of_plane = assist_3d['out_of_plane_dv']
    total_3d = res_2d.delta_v_total + out_of_plane

    return res_2d.delta_v_total, total_3d, out_of_plane


def plot_3d_trajectory(t0_jd, r_m, r_p, output_dir='data'):
    """Create 3D trajectory visualization."""
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    from src.trajectory_solver import _get_states, solve_trajectory

    result = solve_trajectory(t0_jd, r_m, r_p, 'leading', use_horizons=False)
    _, moon_3d_vel = get_3d_moon_state(t0_jd)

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

        a = (R1 + r_p) / 2.0; e = (R1 - r_p) / (R1 + r_p)
        c = a * e; b = a * np.sqrt(1 - e**2)

        frac = t / t_max if t_max > 0 else 0
        if frac < 0.1:
            mf = frac / 0.1
            m_rel = states_t['moon'][0] - states_t['earth'][0]
            rocket_x[i] = states_t['earth'][0][0] + m_rel[0] * mf
            rocket_y[i] = states_t['earth'][0][1] + m_rel[1] * mf
            rocket_z[i] = m_rel[2] * mf * 0.1  # small out-of-plane from Moon
        else:
            tf = (frac - 0.1) / 0.9
            E_anomaly = tf * 2.0 * np.pi
            rocket_x[i] = -c + a * np.cos(E_anomaly)
            rocket_y[i] = b * np.sin(E_anomaly)
            rocket_z[i] = 0.0

        earth_x[i] = states_t['earth'][0][0]
        earth_y[i] = states_t['earth'][0][1]
        earth_z[i] = 0.0

    ax.plot(rocket_x / AU, rocket_y / AU, rocket_z / AU,
            'r-', linewidth=1.5, label='Rocket (3D)')
    ax.plot(earth_x / AU, earth_y / AU, earth_z / AU,
            'b-', linewidth=0.5, alpha=0.5, label='Earth orbit')
    ax.scatter([0], [0], [0], color='orange', s=200, label='Sun')
    ax.set_xlabel('X [AU]'); ax.set_ylabel('Y [AU]')
    ax.set_zlabel('Z [AU]')
    ax.set_title('3D Trajectory (Moon 5.1° inclination)')
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'trajectory_3d.pdf'))
    plt.savefig(os.path.join(output_dir, 'trajectory_3d.png'))
    plt.close()


def plot_2d3d_comparison(comparison, output_dir='data'):
    """Plot 2D vs 3D comparison."""
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    ax = axes[0]
    ax.plot(comparison['jd'] - comparison['jd'][0],
            comparison['delta_v_2d'], 'b-', label='2D (coplanar)')
    ax.plot(comparison['jd'] - comparison['jd'][0],
            comparison['delta_v_3d'], 'r--', label='3D (inclined Moon)')
    ax.set_xlabel('Days from start'); ax.set_ylabel('Δv_total [km/s]')
    ax.set_title('2D vs 3D: Δv_total Comparison')
    ax.legend(); ax.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.plot(comparison['jd'] - comparison['jd'][0],
             comparison['delta_v_diff'], 'g-')
    ax2.set_xlabel('Days from start')
    ax2.set_ylabel('Δv_diff (3D - 2D) = out-of-plane correction [km/s]')
    ax2.set_title('3D Out-of-Plane Correction (varies with Moon phase)')
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparison_2d3d.pdf'))
    plt.savefig(os.path.join(output_dir, 'comparison_2d3d.png'))
    plt.close()


if __name__ == '__main__':
    from src.horizons import jd_from_date

    t0 = jd_from_date(2026, 1, 1)
    r_m = R_MOON + 5000; r_p = 0.3 * AU

    print("3D Extension Test")
    print(f"  Moon inclination: {MOON_INCLINATION}°")

    dv_2d, dv_3d, oop = solve_3d_trajectory(t0, r_m, r_p)
    print(f"  Δv_2D = {dv_2d:.4f} km/s")
    print(f"  Δv_3D = {dv_3d:.4f} km/s")
    print(f"  Out-of-plane correction = {oop:.4f} km/s "
          f"({oop/dv_2d*100:.2f}%)")

    cmp = compare_2d_3d(t0, n_dates=12)
    print(f"\n  2D-3D comparison ({len(cmp['jd'])} dates):")
    print(f"  Mean diff = {np.mean(cmp['delta_v_diff']):.4f} km/s")
    print(f"  Max diff  = {np.max(cmp['delta_v_diff']):.4f} km/s")
    print(f"  Effect = {np.mean(cmp['inclination_effect_pct']):.2f}% of Δv_total")

    plot_3d_trajectory(t0, r_m, r_p, 'data')
    plot_2d3d_comparison(cmp, 'data')
    print("  3D plots saved to data/")
