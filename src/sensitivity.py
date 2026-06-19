#!/usr/bin/env python3
"""
Sensitivity Analysis Module (Rules 20, 21).

Performs three types of sensitivity analysis around the optimal solution:
1. Perihelion distance sensitivity (r_p variation)
2. Launch date offset sensitivity
3. Integration step size convergence
"""

import numpy as np
import json
import os

from src.utils import AU, R_MOON, R_SUN
from src.trajectory_solver import solve_trajectory
from src.horizons import jd_from_date


def sensitivity_r_p(t0_jd, r_m_opt, r_p_opt, side='leading',
                     use_horizons=True, n_points=20):
    """
    Sensitivity analysis: vary perihelion distance around optimal.

    Parameters
    ----------
    t0_jd, r_m_opt, r_p_opt : float
        Optimal parameters
    n_points : int
        Number of perturbation points

    Returns
    -------
    dict
        Sensitivity results
    """
    # Vary r_p by ±50% around optimal
    r_p_min = max(2.0 * R_SUN, r_p_opt * 0.5)
    r_p_max = min(0.45 * AU, r_p_opt * 1.5)
    r_p_vals = np.linspace(r_p_min, r_p_max, n_points)

    delta_v_vals = np.zeros(n_points)
    r_p_actual_vals = np.zeros(n_points)
    total_time_vals = np.zeros(n_points)

    for i, r_p in enumerate(r_p_vals):
        result = solve_trajectory(t0_jd, r_m_opt, r_p, side, use_horizons)
        delta_v_vals[i] = result.delta_v_total
        r_p_actual_vals[i] = result.r_p
        total_time_vals[i] = result.total_time_days

    return {
        'r_p_vals': r_p_vals,
        'r_p_AU': r_p_vals / AU,
        'delta_v_total': delta_v_vals,
        'r_p_actual': r_p_actual_vals,
        'total_time_days': total_time_vals,
        'r_p_opt': r_p_opt,
    }


def sensitivity_launch_date(t0_jd, r_m_opt, r_p_opt, side='leading',
                              use_horizons=True, n_points=20):
    """
    Sensitivity analysis: vary launch date around optimal.

    Parameters
    ----------
    t0_jd, r_m_opt, r_p_opt : float
        Optimal parameters
    n_points : int
        Number of perturbation points

    Returns
    -------
    dict
        Sensitivity results
    """
    # Vary launch date by ±15 days around optimal
    jd_offsets = np.linspace(-15, 15, n_points)
    jd_vals = t0_jd + jd_offsets

    delta_v_vals = np.zeros(n_points)

    for i, jd in enumerate(jd_vals):
        result = solve_trajectory(jd, r_m_opt, r_p_opt, side, use_horizons)
        delta_v_vals[i] = result.delta_v_total

    return {
        'jd_offsets': jd_offsets,
        'jd_vals': jd_vals,
        'delta_v_total': delta_v_vals,
        't0_opt_jd': t0_jd,
    }


def sensitivity_step_size(t0_jd, r_m_opt, r_p_opt, side='leading',
                           use_horizons=True):
    """
    Convergence analysis: test integration step sizes using the
    N-body numerical integrator for the Moon-assist phase.

    Varies dt in numerical_lunar_assist and measures Δv convergence.

    Parameters
    ----------
    t0_jd, r_m_opt, r_p_opt : float
        Optimal parameters

    Returns
    -------
    dict
        Convergence results
    """
    from src.lunar_gravity_assist import numerical_lunar_assist
    from src.utils import R_SOI_MOON

    # Set up test case: Moon at 384400 km, rocket approaching at 2 km/s
    moon_dist = 384400.0
    moon_vel_mag = 1.022
    moon_pos = np.array([moon_dist, 0.0])
    moon_vel = np.array([0.0, moon_vel_mag])

    # Use setup_hyperbolic_approach for proper initial conditions
    from src.lunar_gravity_assist import setup_hyperbolic_approach
    init = setup_hyperbolic_approach(
        r_m_opt, 2.0, moon_pos, moon_vel, side)

    step_sizes = np.array([3600, 1800, 900, 450, 225, 120, 60])
    delta_v_vals = np.zeros(len(step_sizes))
    r_p_achieved = np.zeros(len(step_sizes))
    deflection_deg = np.zeros(len(step_sizes))

    for i, dt in enumerate(step_sizes):
        num = numerical_lunar_assist(
            init['rocket_pos_earth'], init['rocket_vel_earth'],
            moon_pos, moon_vel, r_m_opt, side, dt=dt)
        delta_v_vals[i] = num['delta_v_earth_mag']
        r_p_achieved[i] = num['r_p_achieved']
        deflection_deg[i] = num['deflection_numerical_deg']

    # Compute relative convergence (use finest step as reference)
    dv_ref = delta_v_vals[-1]
    rp_ref = r_p_achieved[-1]
    rel_errors_dv = np.abs(delta_v_vals - dv_ref) / max(dv_ref, 1e-10)
    rel_errors_rp = np.abs(r_p_achieved - rp_ref) / max(rp_ref, 1e-10)

    return {
        'step_sizes': step_sizes,
        'delta_v_total': delta_v_vals,
        'r_p_achieved': r_p_achieved,
        'deflection_deg': deflection_deg,
        'rel_errors_dv': rel_errors_dv,
        'rel_errors_rp': rel_errors_rp,
        'dv_ref': dv_ref,
    }


def run_sensitivity_analysis(t0_jd, r_m_opt, r_p_opt, side='leading',
                              use_horizons=True, cache_dir='data'):
    """
    Run full sensitivity analysis around optimal solution.

    Returns all three sensitivity analysis results.
    """
    os.makedirs(cache_dir, exist_ok=True)

    print("Running sensitivity analysis...")
    print(f"  Optimal: t0=JD{t0_jd:.1f}, r_m={r_m_opt:.0f} km, "
          f"r_p={r_p_opt/AU:.4f} AU")

    # 1. r_p sensitivity
    print("\n  1. Perihelion distance sensitivity...")
    rp_sens = sensitivity_r_p(t0_jd, r_m_opt, r_p_opt, side, use_horizons)
    print(f"     r_p range: {rp_sens['r_p_AU'][0]:.4f} - {rp_sens['r_p_AU'][-1]:.4f} AU")
    print(f"     Δv range:  {rp_sens['delta_v_total'].min():.3f} - "
          f"{rp_sens['delta_v_total'].max():.3f} km/s")

    # 2. Launch date sensitivity
    print("\n  2. Launch date sensitivity...")
    date_sens = sensitivity_launch_date(t0_jd, r_m_opt, r_p_opt, side,
                                          use_horizons)
    print(f"     Date range: JD {date_sens['jd_vals'][0]:.1f} - "
          f"{date_sens['jd_vals'][-1]:.1f}")
    print(f"     Δv range:  {date_sens['delta_v_total'].min():.3f} - "
          f"{date_sens['delta_v_total'].max():.3f} km/s")

    # 3. Step size convergence
    print("\n  3. Integration step size convergence...")
    step_sens = sensitivity_step_size(t0_jd, r_m_opt, r_p_opt, side,
                                        use_horizons)
    for i in range(len(step_sens['step_sizes'])):
        print(f"     dt={step_sens['step_sizes'][i]:5.0f}s: "
              f"Δv={step_sens['delta_v_total'][i]:.4f} km/s, "
              f"rp={step_sens['r_p_achieved'][i]:.0f} km, "
              f"dv_err={step_sens['rel_errors_dv'][i]:.2e}, "
              f"rp_err={step_sens['rel_errors_rp'][i]:.2e}")

    # Save results
    results = {
        'rp_sensitivity': {k: v.tolist() if isinstance(v, np.ndarray) else v
                            for k, v in rp_sens.items()},
        'date_sensitivity': {k: v.tolist() if isinstance(v, np.ndarray) else v
                              for k, v in date_sens.items()},
        'step_convergence': {k: v.tolist() if isinstance(v, np.ndarray) else v
                              for k, v in step_sens.items()},
    }

    cache_file = os.path.join(cache_dir, 'sensitivity_analysis.json')
    with open(cache_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    return results


if __name__ == '__main__':
    # Test with a sample optimal solution
    t0 = jd_from_date(2026, 1, 1)
    r_m = R_MOON + 5000
    r_p = 0.3 * AU
    run_sensitivity_analysis(t0, r_m, r_p, use_horizons=False)
