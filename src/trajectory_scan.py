#!/usr/bin/env python3
"""
Annual Trajectory Scan Module (Rule 19).

Scans 365 launch dates in 2026 using Lambert-based transfer solver.
For each date: coarse (r_m, r_p) grid search, then golden-section refinement.
Outputs: optimal launch date, Δv curve, (t0, r_p) contour.
"""

import numpy as np
import json
import os
from datetime import datetime, timedelta

from src.utils import AU, R_SUN, R_MOON, R_SOI_MOON, V2, T_EARTH_DAYS
from src.trajectory_solver import solve_trajectory, save_trajectory_json
from src.horizons import jd_from_date


def golden_section_search(f, a, b, tol=1e-3, max_iter=50):
    """Golden section search for minimizer of f(x) on [a, b]."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    c = b - (b - a) / phi
    d = a + (b - a) / phi
    for _ in range(max_iter):
        if abs(b - a) < tol:
            break
        if f(c) < f(d):
            b = d
        else:
            a = c
        c = b - (b - a) / phi
        d = a + (b - a) / phi
    return (a + b) / 2.0


def compute_delta_v_for_params(t0_jd, r_m, r_p, side, use_horizons=True):
    """Compute total Δv, with penalty for constraint violations."""
    try:
        result = solve_trajectory(t0_jd, r_m, r_p, side, use_horizons)
        if result.c1_pass and result.c2_pass and result.c3_pass and result.c4_pass:
            return result.delta_v_total
        else:
            penalty = 1e6
            if not result.c1_pass:
                penalty += abs(r_m - (R_MOON + 100)) * 1e-3
            if not result.c2_pass:
                penalty += abs(result.r_p - R_SUN) * 1e-3
            if not result.c3_pass:
                penalty += (result.total_time_days - 2*T_EARTH_DAYS) * 10
            if not result.c4_pass:
                penalty += (abs(result.v_inf_reentry) - 15.0) * 100
            return penalty
    except Exception:
        return float(1e6)


def grid_search_rp(t0_jd, r_m, side, n_grid=15, use_horizons=True):
    """Grid search over r_p for given r_m and date."""
    r_p_vals = np.logspace(
        np.log10(max(2.0*R_SUN, 0.05*AU)),
        np.log10(0.45*AU), n_grid)
    best_rp = r_p_vals[0]
    best_dv = float('inf')
    for r_p in r_p_vals:
        dv = compute_delta_v_for_params(t0_jd, r_m, r_p, side, use_horizons)
        if dv < best_dv:
            best_dv = dv
            best_rp = r_p
    return best_rp, best_dv


def refine_parameters(t0_jd, r_m_init, r_p_init, side, use_horizons=True):
    """Refine r_m and r_p using grid + golden section."""
    # Grid r_p first
    r_p_min = max(2.0*R_SUN, 0.05*AU)
    r_p_max = 0.45*AU
    r_p_grid = np.linspace(r_p_min, r_p_max, 12)
    best_rp = r_p_init
    best_dv = float('inf')
    for r_p in r_p_grid:
        dv = compute_delta_v_for_params(t0_jd, r_m_init, r_p, side, use_horizons)
        if dv < best_dv and dv < 1e5:
            best_dv = dv
            best_rp = r_p

    if best_dv > 1e5:
        return r_m_init, r_p_init, best_dv

    # Refine r_m
    r_m_min = R_MOON + 100.0
    r_m_max = min(R_SOI_MOON*0.8, 50000.0)

    def f_rm(rm):
        return compute_delta_v_for_params(t0_jd, rm, best_rp, side, use_horizons)

    try:
        r_m_opt = golden_section_search(f_rm, r_m_min, r_m_max, tol=100.0)
    except Exception:
        r_m_opt = r_m_init

    # Refine r_p
    def f_rp(rp):
        return compute_delta_v_for_params(t0_jd, r_m_opt, rp, side, use_horizons)

    try:
        r_p_opt = golden_section_search(f_rp, r_p_min, r_p_max, tol=2000.0)
    except Exception:
        r_p_opt = best_rp

    dv_opt = compute_delta_v_for_params(t0_jd, r_m_opt, r_p_opt, side, use_horizons)
    return r_m_opt, r_p_opt, min(dv_opt, best_dv)


def scan_annual(use_horizons=True, cache_dir='data', n_dates=None):
    """
    Scan all launch dates in 2026 for optimal trajectory.

    Parameters
    ----------
    use_horizons : bool
    cache_dir : str
    n_dates : int or None (None = all 365)
    """
    os.makedirs(cache_dir, exist_ok=True)

    if n_dates is None:
        n_dates = 365

    results = {
        't0_jd': np.zeros(n_dates),
        't0_date': [],
        'delta_v_total': np.zeros(n_dates),
        'r_m_opt': np.zeros(n_dates),
        'r_p_opt': np.zeros(n_dates),
        'delta_v_launch': np.zeros(n_dates),
        'delta_v_reentry': np.zeros(n_dates),
    }

    start_date = datetime(2026, 1, 1)
    r_m_coarse = R_MOON + 5000.0
    r_p_coarse = 0.25 * AU

    best_delta_v = float('inf')
    best_idx = -1

    print(f"Scanning {n_dates} launch dates in 2026...")
    print(f"  Horizons: {use_horizons}")
    print(f"  Coarse r_m={r_m_coarse:.0f} km, r_p={r_p_coarse/AU:.3f} AU")

    for i in range(n_dates):
        date = start_date + timedelta(days=i)
        t0 = jd_from_date(date.year, date.month, date.day)

        dv = compute_delta_v_for_params(t0, r_m_coarse, r_p_coarse, 'leading',
                                         use_horizons)

        if dv < float('inf'):
            r_m_opt, r_p_opt, dv_opt = refine_parameters(
                t0, r_m_coarse, r_p_coarse, 'leading', use_horizons)

            if dv_opt < float('inf'):
                result = solve_trajectory(t0, r_m_opt, r_p_opt, 'leading',
                                           use_horizons)

                results['t0_jd'][i] = t0
                results['t0_date'].append(date.strftime('%Y-%m-%d'))
                results['delta_v_total'][i] = dv_opt
                results['r_m_opt'][i] = r_m_opt
                results['r_p_opt'][i] = r_p_opt
                results['delta_v_launch'][i] = result.delta_v_launch
                results['delta_v_reentry'][i] = result.delta_v_reentry

                if dv_opt < best_delta_v:
                    best_delta_v = dv_opt
                    best_idx = i

        if (i + 1) % 15 == 0 or i == 0:
            print(f"  Day {i+1:3d}/{n_dates}: {date.strftime('%Y-%m-%d')}, "
                  f"best Δv = {best_delta_v:.3f} km/s")

    # Best solution
    best_date = start_date + timedelta(days=best_idx)
    best_t0 = results['t0_jd'][best_idx]
    best_r_m = results['r_m_opt'][best_idx]
    best_r_p = results['r_p_opt'][best_idx]

    best_result = solve_trajectory(best_t0, best_r_m, best_r_p, 'leading',
                                    use_horizons)

    optimal = {
        't0_star_jd': best_t0,
        't0_star_date': best_date.strftime('%Y-%m-%d'),
        'r_m_star_km': best_r_m,
        'r_p_star_km': best_r_p,
        'r_p_star_AU': best_r_p / AU,
        'delta_v_total_star': best_delta_v,
        'delta_v_launch': best_result.delta_v_launch,
        'delta_v_moon': best_result.delta_v_moon,
        'delta_v_reentry': best_result.delta_v_reentry,
        'total_time_days': best_result.total_time_days,
        'energy_saving_pct': best_result.energy_saving_pct,
    }

    results['optimal'] = optimal

    # Cache
    cache_file = os.path.join(cache_dir, 'scan_results.json')
    scan_data = {'optimal': optimal, 'n_dates': n_dates}
    with open(cache_file, 'w') as f:
        json.dump(scan_data, f, indent=2, default=str)

    npz_file = os.path.join(cache_dir, 'scan_results.npz')
    np.savez(npz_file,
             t0_jd=results['t0_jd'],
             delta_v_total=results['delta_v_total'],
             r_m_opt=results['r_m_opt'],
             r_p_opt=results['r_p_opt'],
             delta_v_launch=results['delta_v_launch'],
             delta_v_reentry=results['delta_v_reentry'])

    json_file = os.path.join(cache_dir, 'best_trajectory.json')
    save_trajectory_json(best_result, json_file)

    print(f"\n{'='*60}")
    print(f"OPTIMAL SOLUTION")
    print(f"{'='*60}")
    print(f"  Launch date:    {optimal['t0_star_date']} (JD {best_t0:.1f})")
    print(f"  r_m*:           {best_r_m:.0f} km = {best_r_m/R_MOON:.2f} R_moon")
    print(f"  r_p*:           {best_r_p:.2e} km = {best_r_p/AU:.4f} AU")
    print(f"  Δv_total*:      {best_delta_v:.4f} km/s")
    print(f"  Δv_launch:      {best_result.delta_v_launch:.4f} km/s")
    print(f"  Δv_moon:        {best_result.delta_v_moon:.4f} km/s")
    print(f"  Δv_reentry:     {best_result.delta_v_reentry:.4f} km/s")
    print(f"  Total time:     {best_result.total_time_days:.1f} days")
    print(f"  Energy saving:  {best_result.energy_saving_pct:.1f}%")

    return results, optimal, best_result


if __name__ == '__main__':
    scan_annual(use_horizons=False, n_dates=5)
