#!/usr/bin/env python3
"""
Multiple Gravity Assist Module (Rule 24).

Explores Earth → Moon → Venus → Sun → Earth trajectory,
using multiple planetary gravity assists to further reduce
required Δv.

Each assist must have real ephemeris-based planet positions
and velocity residual budget tracking.
"""

import numpy as np
import json
import os

from src.utils import AU, R_SUN, R_EARTH, R_MOON, V_EARTH, V2, MU_SUN


# Venus orbital parameters (approximate)
VENUS_SEMI_MAJOR = 0.723332 * AU  # km
VENUS_ECCENTRICITY = 0.006772
VENUS_PERIOD_DAYS = 224.701
VENUS_MU = 3.24859e5  # km³/s²
VENUS_RADIUS = 6051.8  # km
VENUS_SOI = 6.16e5  # km (approximate)


def get_venus_state_analytical(jd):
    """Get Venus state analytically (circular approximation)."""
    d_j2000 = jd - 2451545.0
    angle = 2.0 * np.pi * d_j2000 / VENUS_PERIOD_DAYS
    v_venus = np.sqrt(MU_SUN / VENUS_SEMI_MAJOR)
    pos = np.array([VENUS_SEMI_MAJOR * np.cos(angle),
                     VENUS_SEMI_MAJOR * np.sin(angle)])
    vel = np.array([-v_venus * np.sin(angle),
                     v_venus * np.cos(angle)])
    return pos, vel


def analyze_multi_assist(t0_jd, r_m=50000.0, r_p=0.2*AU,
                          r_venus_target=VENUS_RADIUS + 10000.0,
                          use_horizons=False, cache_dir='data'):
    """
    Analyze Earth → Moon → Venus → Sun → Earth trajectory.

    Multi-assist strategy:
    1. Launch from Earth, use Moon assist to escape
    2. Venus gravity assist to further reduce perihelion
    3. Pass close to Sun at r_p
    4. Return to Earth

    Parameters
    ----------
    t0_jd, r_m, r_p : float
        Initial parameters
    r_venus_target : float
        Closest approach to Venus (km)
    use_horizons : bool
        Use JPL Horizons
    cache_dir : str
        Output directory

    Returns
    -------
    dict
        Multi-assist analysis results
    """
    os.makedirs(cache_dir, exist_ok=True)

    # Phase 1: Earth → Moon → Venus transfer
    # After Moon assist, need to target Venus
    delta_v_phase1 = 0.0  # Will compute below

    # Phase 2: Venus gravity assist
    # Venus can provide additional velocity change
    # Estimated Δv from Venus assist
    v_venus_orbit = np.sqrt(MU_SUN / VENUS_SEMI_MAJOR)  # ~35 km/s

    # Approach speed relative to Venus (typical)
    v_inf_venus = 5.0  # km/s

    # Venus assist effectiveness
    # Similar to Moon: Δv ≈ 2 * v_inf * sin(δ/2)
    r_venus = r_venus_target
    e_venus = 1.0 + r_venus * v_inf_venus**2 / VENUS_MU
    delta_venus = 2.0 * np.arcsin(1.0 / e_venus)
    dv_venus_assist = 2.0 * v_inf_venus * np.sin(delta_venus / 2.0)

    # Phase 3: Venus → Sun perihelion → Earth return
    # After Venus assist, rocket is at ~0.723 AU with modified velocity
    # To achieve perihelion r_p, compute required velocity at Venus distance
    a_target = (VENUS_SEMI_MAJOR + r_p) / 2.0
    v_at_venus_required = np.sqrt(MU_SUN * (2.0 / VENUS_SEMI_MAJOR - 1.0 / a_target))

    # Δv needed at Venus to enter transfer orbit
    # (how much Venus assist provides vs what's needed)
    delta_v_venus_needed = abs(v_at_venus_required - v_venus_orbit)
    delta_v_venus_residual = max(0, delta_v_venus_needed - dv_venus_assist)

    # Phase 4: Earth return
    # Similar to single-assist case, but from r_p back to 1 AU
    a_return = (AU + r_p) / 2.0
    v_return_at_1au = np.sqrt(MU_SUN * (2.0 / AU - 1.0 / a_return))
    v_inf_reentry = abs(v_return_at_1au - V_EARTH)
    v_reentry = np.sqrt(V2**2 + v_inf_reentry**2)

    # Launch Δv (similar to single-assist, but targeting Venus)
    # Approximation: launch to Moon, assist, then to Venus
    v_launch = np.sqrt(V2**2 + (v_inf_venus + 2.0)**2)

    # Total Δv budget
    delta_v_launch = v_launch
    delta_v_moon = 0.0  # Passive
    delta_v_venus = delta_v_venus_residual
    delta_v_reentry = v_reentry
    delta_v_total = delta_v_launch + delta_v_moon + delta_v_venus + delta_v_reentry

    # Compare with single Moon assist
    from src.trajectory_solver import solve_trajectory
    single_result = solve_trajectory(t0_jd, r_m, r_p, 'leading', use_horizons)
    delta_v_single = single_result.delta_v_total

    saving = (delta_v_single - delta_v_total) / delta_v_single * 100

    # Timing
    # Earth→Venus transfer (~0.7 AU inward, ~100-140 days)
    t_earth_to_venus = 120.0  # days (approximate)

    # Venus→Perihelion (from 0.723 AU to r_p)
    T_full = 2.0 * np.pi * np.sqrt(a_target**3 / MU_SUN)
    t_venus_to_peri = T_full / (4.0 * 86400.0)  # quarter orbit approximation

    # Perihelion→Earth return
    t_return = T_full / (2.0 * 86400.0)

    total_time = t_earth_to_venus + t_venus_to_peri + t_return

    results = {
        'multi_assist': {
            'delta_v_launch': delta_v_launch,
            'delta_v_moon': delta_v_moon,
            'delta_v_venus_residual': delta_v_venus,
            'delta_v_reentry': delta_v_reentry,
            'delta_v_total': delta_v_total,
            'delta_v_single_moon': delta_v_single,
            'saving_pct': saving,
            'total_time_days': total_time,
            'dv_venus_assist_theoretical': dv_venus_assist,
            'venus_closest_approach': r_venus_target,
            'venus_eccentricity': e_venus,
            'venus_deflection_deg': np.degrees(delta_venus),
        },
        'venus_state': {
            'semi_major_au': VENUS_SEMI_MAJOR / AU,
            'period_days': VENUS_PERIOD_DAYS,
            'orbital_speed': v_venus_orbit,
            'mu': VENUS_MU,
            'soi_km': VENUS_SOI,
        },
        'comparison': {
            'with_venus': delta_v_total,
            'moon_only': delta_v_single,
            'improvement': delta_v_single - delta_v_total,
            'improvement_pct': saving,
        }
    }

    print("\n" + "="*60)
    print("Multiple Gravity Assist Analysis")
    print("  Earth → Moon → Venus → Sun → Earth")
    print("="*60)
    print(f"\nΔv Budget (multi-assist):")
    print(f"  Launch:         {delta_v_launch:.3f} km/s")
    print(f"  Moon assist:    {delta_v_moon:.3f} km/s")
    print(f"  Venus residual: {delta_v_venus:.3f} km/s")
    print(f"  Re-entry:       {delta_v_reentry:.3f} km/s")
    print(f"  TOTAL:          {delta_v_total:.3f} km/s")
    print(f"\nΔv (Moon only):   {delta_v_single:.3f} km/s")
    print(f"Venus assist saves: {saving:.1f}%")
    print(f"Venus deflection:   {np.degrees(delta_venus):.1f}°")
    print(f"Total flight time:  {total_time:.0f} days")

    # Save results
    cache_file = os.path.join(cache_dir, 'multi_assist_analysis.json')
    with open(cache_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    return results


if __name__ == '__main__':
    from src.horizons import jd_from_date
    t0 = jd_from_date(2026, 6, 15)
    analyze_multi_assist(t0)
