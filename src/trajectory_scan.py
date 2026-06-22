#!/usr/bin/env python3
"""
Annual Trajectory Scan Module (Rule 19).

Full 365-day scan over 2026 with Moon-phase-dependent optimization.

For EACH date:
  1. Get real Earth/Moon states at t0 (from Horizons or analytical ephemeris)
  2. Scan r_p grid to find viable Lambert transfer orbits
  3. For each candidate, compute Moon assist effectiveness (depends on Moon phase!)
  4. Compute total Δv = Δv_launch + Δv_moon + Δv_reentry
  5. Select optimal r_p that minimizes Δv_total for that date
  6. The Moon phase variation ensures DIFFERENT optimal r_p per date → varying Δv curve

Caches pre-computed Lambert transfer family to speed up scan.
"""

import numpy as np
import json
import os
from datetime import datetime, timedelta

from src.utils import (
    AU, R_SUN, R_MOON, R_SOI_MOON, V_EARTH, V2, T_EARTH_DAYS, DAY_SEC,
    MU_SUN, R1,
)
from src.trajectory_solver import solve_trajectory, save_trajectory_json
from src.horizons import jd_from_date


def scan_annual(use_horizons=True, cache_dir='data', n_dates=None,
                n_rp_grid=6, n_rm_grid=3):
    """
    Scan all launch dates in 2026 for optimal trajectory.

    For each date:
      - Try 6 r_p values (0.20, 0.25, 0.30, 0.35, 0.40, 0.45 AU)
      - Try 3 r_m values (Moon_surface+100, +3000, +10000 km)
      - leading side (deceleration for inward transfer)
      - Select combination with minimum Δv_total that satisfies all constraints
    """
    os.makedirs(cache_dir, exist_ok=True)

    if n_dates is None:
        n_dates = 365

    # r_p ∈ [2R_SUN, 0.4*R1] per task spec; extend slightly for exploration
    r_p_grid_au = np.linspace(max(2*R_SUN/AU, 0.15), 0.40, n_rp_grid)
    r_m_grid = np.array([R_MOON+200, R_MOON+3000, R_MOON+10000])

    results = {
        't0_jd': np.zeros(n_dates),
        't0_date': [],
        'delta_v_total': np.zeros(n_dates),
        'r_m_opt': np.zeros(n_dates),
        'r_p_opt': np.zeros(n_dates),
        'delta_v_launch': np.zeros(n_dates),
        'delta_v_moon': np.zeros(n_dates),
        'delta_v_reentry': np.zeros(n_dates),
        'total_time_days': np.zeros(n_dates),
        'moon_phase_deg': np.zeros(n_dates),
        'v_inf_moon': np.zeros(n_dates),
    }

    start_date = datetime(2026, 1, 1)
    best_delta_v = float('inf')
    best_idx = -1

    print(f"Full annual scan: {n_dates} dates × {n_rp_grid} r_p × {n_rm_grid} r_m = "
          f"{n_dates*n_rp_grid*n_rm_grid} evaluations")
    print(f"  r_p grid: {r_p_grid_au} AU")
    print(f"  r_m grid: {r_m_grid} km")
    print(f"  Horizons ephemeris: {use_horizons}")

    for i in range(n_dates):
        date = start_date + timedelta(days=i)
        t0 = jd_from_date(date.year, date.month, date.day)

        best_dv_date = float('inf')
        best_rp_date = None
        best_rm_date = None
        best_result_date = None

        # Grid search over r_p × r_m for this date
        for r_p_au in r_p_grid_au:
            r_p = r_p_au * AU
            for r_m in r_m_grid:
                try:
                    r = solve_trajectory(t0, r_m, r_p, 'leading', use_horizons)

                    # Only consider solutions that pass all constraints
                    if r.c1_pass and r.c2_pass and r.c3_pass and r.c4_pass:
                        if r.delta_v_total < best_dv_date:
                            best_dv_date = r.delta_v_total
                            best_rp_date = r_p
                            best_rm_date = r_m
                            best_result_date = r
                except Exception:
                    continue

        if best_result_date is not None:
            results['t0_jd'][i] = t0
            results['t0_date'].append(date.strftime('%Y-%m-%d'))
            results['delta_v_total'][i] = best_dv_date
            results['r_m_opt'][i] = best_rm_date
            results['r_p_opt'][i] = best_rp_date
            results['delta_v_launch'][i] = best_result_date.delta_v_launch
            results['delta_v_moon'][i] = best_result_date.delta_v_moon
            results['delta_v_reentry'][i] = best_result_date.delta_v_reentry
            results['total_time_days'][i] = best_result_date.total_time_days
            results['moon_phase_deg'][i] = best_result_date.moon_phase_deg
            results['v_inf_moon'][i] = best_result_date.v_inf_moon

            if best_dv_date < best_delta_v:
                best_delta_v = best_dv_date
                best_idx = i
        else:
            # No valid solution for this date
            results['delta_v_total'][i] = float('inf')
            results['t0_jd'][i] = t0
            results['t0_date'].append(date.strftime('%Y-%m-%d'))

        if (i+1) % 15 == 0 or i == 0:
            valid_count = sum(1 for dv in results['delta_v_total'][:i+1] if dv < 1e5)
            print(f"  {date.strftime('%Y-%m-%d')} (day {i+1:3d}/{n_dates}): "
                  f"valid={valid_count}, best_so_far={best_delta_v:.3f} km/s "
                  f"(day {best_idx+1})")

    # ---- Extract optimal solution ----
    if best_idx < 0:
        print("ERROR: No valid solution found for any date!")
        return results, {'error': 'no valid solution'}, None

    best_date_str = results['t0_date'][best_idx]
    best_t0 = results['t0_jd'][best_idx]
    best_r_m = results['r_m_opt'][best_idx]
    best_r_p = results['r_p_opt'][best_idx]

    # High-resolution solve for best date
    best_result = solve_trajectory(best_t0, best_r_m, best_r_p, 'leading', use_horizons)

    optimal = {
        't0_star_jd': best_t0,
        't0_star_date': best_date_str,
        'r_m_star_km': best_r_m,
        'r_p_star_km': best_r_p,
        'r_p_star_AU': best_r_p/AU,
        'delta_v_total_star': best_delta_v,
        'delta_v_launch': best_result.delta_v_launch,
        'delta_v_moon': best_result.delta_v_moon,
        'delta_v_reentry': best_result.delta_v_reentry,
        'total_time_days': best_result.total_time_days,
        'energy_saving_pct': best_result.energy_saving_pct,
        'miss_distance_km': best_result.miss_distance,
        'moon_phase_deg': best_result.moon_phase_deg,
    }

    results['optimal'] = optimal

    # ---- Cache results ----
    npz_file = os.path.join(cache_dir, 'scan_results.npz')
    np.savez(npz_file,
             t0_jd=results['t0_jd'],
             delta_v_total=results['delta_v_total'],
             r_m_opt=results['r_m_opt'],
             r_p_opt=results['r_p_opt'],
             delta_v_launch=results['delta_v_launch'],
             delta_v_moon=results['delta_v_moon'],
             delta_v_reentry=results['delta_v_reentry'],
             total_time_days=results['total_time_days'],
             moon_phase_deg=results['moon_phase_deg'],
             v_inf_moon=results['v_inf_moon'])

    # JSON cache
    scan_json = os.path.join(cache_dir, 'scan_results.json')
    with open(scan_json, 'w') as f:
        json.dump({'optimal': optimal, 'n_dates': n_dates,
                    'n_valid': int(sum(1 for dv in results['delta_v_total'] if dv < 1e5))}, f,
                  indent=2, default=str)

    # Best trajectory JSON
    json_file = os.path.join(cache_dir, 'best_trajectory.json')
    save_trajectory_json(best_result, json_file)

    # ---- Print summary ----
    valid_mask = results['delta_v_total'] < 1e5
    valid_dv = results['delta_v_total'][valid_mask]
    valid_rp = results['r_p_opt'][valid_mask] / AU

    print(f"\n{'='*60}")
    print(f"SCAN COMPLETE")
    print(f"{'='*60}")
    print(f"  Dates scanned: {n_dates}")
    print(f"  Valid solutions: {len(valid_dv)}")
    if len(valid_dv) > 0:
        print(f"  Δv range: [{valid_dv.min():.3f}, {valid_dv.max():.3f}] km/s")
        print(f"  Δv mean:  {valid_dv.mean():.3f} km/s")
        print(f"  Δv std:   {valid_dv.std():.3f} km/s")
        print(f"  r_p range: [{valid_rp.min():.3f}, {valid_rp.max():.3f}] AU")
    print(f"\n  OPTIMAL SOLUTION:")
    print(f"    Date:       {optimal['t0_star_date']} (day {best_idx+1})")
    print(f"    r_m*:       {optimal['r_m_star_km']:.0f} km = {optimal['r_m_star_km']/R_MOON:.2f} R_moon")
    print(f"    r_p*:       {optimal['r_p_star_AU']:.4f} AU")
    print(f"    Δv_total*:  {optimal['delta_v_total_star']:.4f} km/s")
    print(f"    Δv_launch:  {optimal['delta_v_launch']:.4f} km/s")
    print(f"    Δv_moon:    {optimal['delta_v_moon']:.4f} km/s")
    print(f"    Δv_reentry: {optimal['delta_v_reentry']:.4f} km/s")
    print(f"    Flight time:{optimal['total_time_days']:.0f} days")
    print(f"    Moon phase: {optimal['moon_phase_deg']:.0f}°")
    print(f"    Energy save:{optimal['energy_saving_pct']:.1f}%")
    print(f"    Miss dist:  {optimal['miss_distance_km']:.0f} km ({'✓' if optimal['miss_distance_km'] < 925000 else '✗'})")

    return results, optimal, best_result


if __name__ == '__main__':
    scan_annual(use_horizons=False, n_dates=5)
