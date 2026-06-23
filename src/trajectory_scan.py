#!/usr/bin/env python3
"""
Annual Trajectory Scan (Rule 19).

Scans launch dates in 2026, each with (r_p, r_m) grid search.
Uses corrected Moon assist physics from trajectory_solver.py.
"""

import numpy as np
import json
import os
from datetime import datetime, timedelta

from src.utils import AU, R_SUN, R_MOON, R_SOI_MOON, V2
from src.trajectory_solver import solve_trajectory, save_trajectory_json
from src.horizons import jd_from_date


def scan_annual(use_horizons=True, cache_dir='data', n_dates=None,
                n_rp_grid=6, n_rm_grid=3):
    """Scan launch dates in 2026. Each date: grid search r_p×r_m, select min Δv."""
    os.makedirs(cache_dir, exist_ok=True)
    if n_dates is None: n_dates = 365

    r_p_grid_au = np.linspace(max(2*R_SUN/AU, 0.15), 0.40, n_rp_grid)
    r_m_grid = np.array([R_MOON+200, R_MOON+3000, R_MOON+10000])

    results = {
        't0_jd': np.zeros(n_dates), 't0_date': [],
        'delta_v_total': np.zeros(n_dates),
        'r_m_opt': np.zeros(n_dates), 'r_p_opt': np.zeros(n_dates),
        'delta_v_launch': np.zeros(n_dates),
        'delta_v_moon': np.zeros(n_dates),
        'delta_v_reentry': np.zeros(n_dates),
        'total_time_days': np.zeros(n_dates),
        'moon_phase_deg': np.zeros(n_dates),
        'energy_saving_pct': np.zeros(n_dates),
    }

    start_date = datetime(2026, 1, 1)
    best_delta_v = float('inf'); best_idx = -1

    print(f"Annual scan: {n_dates} dates x {n_rp_grid} r_p x {n_rm_grid} r_m")

    for i in range(n_dates):
        date = start_date + timedelta(days=i)
        t0 = jd_from_date(date.year, date.month, date.day)
        best_dv_date, best_rp_date, best_rm_date, best_res = float('inf'), None, None, None

        for r_p_au in r_p_grid_au:
            for r_m in r_m_grid:
                try:
                    r = solve_trajectory(t0, r_m, r_p_au*AU, 'leading', use_horizons)
                    if r.c1_pass and r.c2_pass and r.c3_pass and r.c4_pass:
                        if r.delta_v_total < best_dv_date:
                            best_dv_date = r.delta_v_total
                            best_rp_date = r_p_au*AU; best_rm_date = r_m; best_res = r
                except Exception: continue

        if best_res is not None:
            results['t0_jd'][i] = t0
            results['t0_date'].append(date.strftime('%Y-%m-%d'))
            results['delta_v_total'][i] = best_dv_date
            results['r_m_opt'][i] = best_rm_date
            results['r_p_opt'][i] = best_rp_date
            results['delta_v_launch'][i] = best_res.delta_v_launch
            results['delta_v_moon'][i] = best_res.delta_v_moon
            results['delta_v_reentry'][i] = best_res.delta_v_reentry
            results['total_time_days'][i] = best_res.total_time_days
            results['moon_phase_deg'][i] = best_res.moon_phase_deg
            results['energy_saving_pct'][i] = best_res.energy_saving_pct
            if best_dv_date < best_delta_v:
                best_delta_v = best_dv_date; best_idx = i
        else:
            results['delta_v_total'][i] = float('inf')
            results['t0_jd'][i] = t0
            results['t0_date'].append(date.strftime('%Y-%m-%d'))

        if (i+1) % 15 == 0 or i == 0:
            vc = sum(1 for dv in results['delta_v_total'][:i+1] if dv < 1e5)
            print(f"  {date.strftime('%Y-%m-%d')} (day {i+1:3d}): valid={vc}, best={best_delta_v:.2f} km/s")

    best_result = solve_trajectory(
        results['t0_jd'][best_idx], results['r_m_opt'][best_idx],
        results['r_p_opt'][best_idx], 'leading', use_horizons)

    optimal = {
        't0_star_jd': results['t0_jd'][best_idx],
        't0_star_date': results['t0_date'][best_idx],
        'r_m_star_km': results['r_m_opt'][best_idx],
        'r_p_star_km': results['r_p_opt'][best_idx],
        'r_p_star_AU': results['r_p_opt'][best_idx]/AU,
        'delta_v_total_star': best_delta_v,
        'delta_v_launch': best_result.delta_v_launch,
        'delta_v_moon': best_result.delta_v_moon,
        'delta_v_reentry': best_result.delta_v_reentry,
        'total_time_days': best_result.total_time_days,
        'energy_saving_pct': best_result.energy_saving_pct,
        'miss_distance_km': best_result.miss_distance,
    }
    results['optimal'] = optimal

    np.savez(os.path.join(cache_dir, 'scan_results.npz'),
             t0_jd=results['t0_jd'], delta_v_total=results['delta_v_total'],
             r_m_opt=results['r_m_opt'], r_p_opt=results['r_p_opt'],
             delta_v_launch=results['delta_v_launch'],
             delta_v_moon=results['delta_v_moon'],
             delta_v_reentry=results['delta_v_reentry'],
             total_time_days=results['total_time_days'],
             moon_phase_deg=results['moon_phase_deg'],
             energy_saving_pct=results['energy_saving_pct'])

    with open(os.path.join(cache_dir, 'scan_results.json'), 'w') as f:
        json.dump({'optimal': optimal, 'n_dates': n_dates}, f, indent=2, default=str)

    save_trajectory_json(best_result, os.path.join(cache_dir, 'best_trajectory.json'))

    valid_dv = results['delta_v_total'][results['delta_v_total'] < 1e5]
    print(f"\nSCAN COMPLETE: {len(valid_dv)} valid, "
          f"range=[{valid_dv.min():.3f},{valid_dv.max():.3f}], "
          f"optimal={optimal['t0_star_date']} dv={best_delta_v:.3f}")

    return results, optimal, best_result


if __name__ == '__main__':
    scan_annual(use_horizons=False, n_dates=10)
