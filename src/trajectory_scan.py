#!/usr/bin/env python3
"""
Annual Trajectory Scan Module (Rule 19).

Scans 365 launch dates in 2026, for each date performing inner-loop
parameter refinement on (r_m, r_p), outputs:
  - Optimal launch date t0*
  - Corresponding r_m*, r_p*
  - Minimum Δv_total*
  - Δv_total(t0) curve
  - (t0, r_p) contour plot
"""

import numpy as np
import json
import os
from datetime import datetime, timedelta

from src.utils import AU, R_SUN, R_MOON, R_SOI_MOON, V2
from src.trajectory_solver import solve_trajectory, save_trajectory_json
from src.horizons import jd_from_date


def golden_section_search(f, a, b, tol=1e-3, max_iter=50):
    """
    Golden section search for minimizer of f(x) on [a, b].

    Parameters
    ----------
    f : callable
        Function to minimize
    a, b : float
        Search interval bounds
    tol : float
        Tolerance
    max_iter : int
        Maximum iterations

    Returns
    -------
    float
        Minimizer x_min
    """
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
    """
    Compute total Δv for given parameters.

    Returns total Δv, or a large penalty if constraints fail.
    Golden section needs finite values, so we use 1e6 as penalty.
    """
    try:
        result = solve_trajectory(t0_jd, r_m, r_p, side, use_horizons)
        if (result.c1_pass and result.c2_pass and
                result.c3_pass and result.c4_pass):
            return result.delta_v_total
        else:
            # Return large penalty instead of inf (keeps golden section working)
            penalty = 1e6
            if not result.c1_pass:
                penalty += abs(r_m - (R_MOON + 100)) * 1e-3
            if not result.c2_pass:
                penalty += abs(result.r_p - R_SUN) * 1e-3
            if not result.c3_pass:
                penalty += (result.total_time_days - 2*365.25) * 10
            if not result.c4_pass:
                penalty += (abs(result.v_inf_reentry) - 15.0) * 100
            return penalty
    except Exception:
        return float(1e6)


def grid_search_rp(t0_jd, r_m, side, n_grid=20, use_horizons=True):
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
    """
    Refine r_m and r_p using golden section + grid search.

    Grid search first to find a valid region, then golden section to refine.
    Falls back to grid-only if golden section fails.
    """
    # Grid search over r_p with fixed r_m
    r_m_coarse = r_m_init

    r_p_min = max(2.0 * R_SUN, 0.05 * AU)
    r_p_max = 0.45 * AU

    # First: grid search to find good region
    r_p_grid = np.linspace(r_p_min, r_p_max, 15)
    best_rp = r_p_init
    best_dv = float('inf')
    for r_p in r_p_grid:
        dv = compute_delta_v_for_params(t0_jd, r_m_coarse, r_p, side, use_horizons)
        if dv < best_dv and dv < 1e5:
            best_dv = dv
            best_rp = r_p

    if best_dv > 1e5:
        # No valid solution found — return coarse values
        return r_m_coarse, r_p_init, best_dv

    # Second: refine r_m with golden section (r_p fixed at best grid value)
    r_m_min = R_MOON + 100.0
    r_m_max = min(R_SOI_MOON * 0.8, 50000.0)

    def f_rm(rm):
        return compute_delta_v_for_params(t0_jd, rm, best_rp, side, use_horizons)

    try:
        r_m_opt = golden_section_search(f_rm, r_m_min, r_m_max, tol=100.0)
    except Exception:
        r_m_opt = r_m_coarse

    # Third: refine r_p with golden section
    def f_rp(rp):
        return compute_delta_v_for_params(t0_jd, r_m_opt, rp, side, use_horizons)

    try:
        r_p_opt = golden_section_search(f_rp, r_p_min, r_p_max, tol=2000.0)
    except Exception:
        r_p_opt = best_rp

    # Compute final Δv
    delta_v_opt = compute_delta_v_for_params(
        t0_jd, r_m_opt, r_p_opt, side, use_horizons)

    return r_m_opt, r_p_opt, min(delta_v_opt, best_dv)


def scan_annual(use_horizons=True, cache_dir='data', n_dates=None):
    """
    Scan all 365 launch dates in 2026 for optimal trajectory.

    Parameters
    ----------
    use_horizons : bool
        Use JPL Horizons for ephemeris
    cache_dir : str
        Directory for caching results
    n_dates : int or None
        Number of dates to scan (None = all 365)

    Returns
    -------
    dict
        Scan results with optimal solution
    """
    os.makedirs(cache_dir, exist_ok=True)

    if n_dates is None:
        n_dates = 365

    # Scan grid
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

    print(f"Scanning {n_dates} launch dates in 2026...")
    print(f"  Date range: 2026-01-01 to 2026-12-31")
    print(f"  Horizons: {use_horizons}")

    # Quick coarse scan with fixed parameters
    r_m_coarse = R_MOON + 5000.0  # ~6737 km
    r_p_coarse = 0.25 * AU        # ~0.25 AU

    best_delta_v = float('inf')
    best_idx = -1

    for i in range(n_dates):
        date = start_date + timedelta(days=i)
        t0 = jd_from_date(date.year, date.month, date.day)

        # Coarse evaluation
        dv = compute_delta_v_for_params(t0, r_m_coarse, r_p_coarse, 'leading',
                                         use_horizons)

        if dv < float('inf'):
            # Refine parameters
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

        if (i + 1) % 30 == 0 or i == 0:
            print(f"  Day {i+1:3d}/{n_dates}: "
                  f"{date.strftime('%Y-%m-%d')}, "
                  f"best Δv = {best_delta_v:.3f} km/s")

    # Best solution
    best_date = start_date + timedelta(days=best_idx)
    best_t0 = results['t0_jd'][best_idx]
    best_r_m = results['r_m_opt'][best_idx]
    best_r_p = results['r_p_opt'][best_idx]

    # High-resolution computation of best solution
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

    # Save results
    results['optimal'] = optimal

    # Cache
    cache_file = os.path.join(cache_dir, 'scan_results.json')
    scan_data = {
        'optimal': optimal,
        'n_dates': n_dates,
    }
    with open(cache_file, 'w') as f:
        json.dump(scan_data, f, indent=2, default=str)

    # Save full results as NPZ
    npz_file = os.path.join(cache_dir, 'scan_results.npz')
    np.savez(npz_file,
             t0_jd=results['t0_jd'],
             delta_v_total=results['delta_v_total'],
             r_m_opt=results['r_m_opt'],
             r_p_opt=results['r_p_opt'],
             delta_v_launch=results['delta_v_launch'],
             delta_v_reentry=results['delta_v_reentry'])

    # Save best trajectory as JSON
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
    # Quick test with 5 dates
    scan_annual(use_horizons=False, n_dates=5)
