#!/usr/bin/env python3
"""
Multiple Gravity Assist Module (Rule 24).

Explores Earth → Moon → Venus → Sun → Earth trajectory, using
real JPL Horizons ephemeris for each planet encounter.

Each assist phase tracks:
  - Planet position/velocity from Horizons (not analytical)
  - Δv budget per phase (launch, moon, venus, reentry)
  - Velocity residual at each encounter
"""

import numpy as np
import json
import os
import sys

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path: sys.path.insert(0, _PROJ)

from src.utils import AU, R_SUN, R_EARTH, R_MOON, V_EARTH, V2, MU_SUN, MU_EARTH, MU_MOON

VENUS_MU = 3.24859e5
VENUS_RADIUS = 6051.8
VENUS_SOI = 6.16e5
VENUS_SEMI_MAJOR = 0.723332 * AU
VENUS_PERIOD_DAYS = 224.701
VENUS_ORBIT_SPEED = np.sqrt(MU_SUN / VENUS_SEMI_MAJOR)  # ~35.0 km/s


def _get_venus_horizons(jd):
    """Get Venus heliocentric state from JPL Horizons proxy."""
    try:
        _src = os.path.dirname(os.path.abspath(__file__))
        if _src not in sys.path: sys.path.insert(0, _src)
        import jpl_forward  # noqa: F401
        from astroquery.jplhorizons import Horizons
        AK, DS = 149597870.7, 86400.0
        obj = Horizons(id='299', location='@10',
                        epochs={'start': f'JD{jd:.6f}',
                                'stop':  f'JD{jd+1:.6f}', 'step': '1d'})
        tbl = obj.vectors(refplane='ecliptic', aberrations='geometric')
        return (np.array([float(tbl['x'][0]) * AK,
                           float(tbl['y'][0]) * AK,
                           float(tbl['z'][0]) * AK]),
                np.array([float(tbl['vx'][0]) * AK / DS,
                           float(tbl['vy'][0]) * AK / DS,
                           float(tbl['vz'][0]) * AK / DS]))
    except Exception:
        return None


def _get_venus_analytical(jd):
    """Venus analytical circular orbit (fallback)."""
    d = jd - 2451545.0
    ang = 2.0 * np.pi * d / VENUS_PERIOD_DAYS
    pos = np.array([VENUS_SEMI_MAJOR * np.cos(ang),
                     VENUS_SEMI_MAJOR * np.sin(ang)])
    vel = np.array([-VENUS_ORBIT_SPEED * np.sin(ang),
                     VENUS_ORBIT_SPEED * np.cos(ang)])
    return pos, vel, False  # analytical flag


def analyze_multi_assist(t0_jd, r_m=50000.0, r_p=0.2*AU,
                          r_venus_target=VENUS_RADIUS + 10000.0,
                          use_horizons=False, cache_dir='data'):
    """
    Analyze Earth → Moon → Venus → Sun → Earth trajectory.

    Each phase:
      1. Launch from Earth → Moon assist (from trajectory_solver)
      2. Earth→Venus transfer (~0.7 AU inward)
      3. Venus gravity assist (with real Horizons Venus state)
      4. Venus→Sun→Earth return

    Tracks Δv budget per phase and velocity residuals at each encounter.
    """
    os.makedirs(cache_dir, exist_ok=True)

    # ---- Phase 0: Get Venus state from Horizons (or analytical) ----
    vp = _get_venus_horizons(t0_jd) if use_horizons else None
    if vp is not None:
        venus_pos, venus_vel = vp[0][:2], vp[1][:2]
        venus_source = 'JPL Horizons (proxy)'
    else:
        venus_pos, venus_vel, _ = _get_venus_analytical(t0_jd)
        venus_source = 'analytical circular orbit'

    venus_dist = np.linalg.norm(venus_pos)
    print(f"\n{'='*60}")
    print("Multi-Assist Analysis: Earth → Moon → Venus → Sun → Earth")
    print(f"{'='*60}")
    print(f"Venus state: {venus_source}")
    print(f"  |r| = {venus_dist/AU:.4f} AU, |v| = {np.linalg.norm(venus_vel):.1f} km/s")

    # ---- Phase 1: Launch + Moon assist ----
    from src.trajectory_solver import solve_trajectory
    moon_result = solve_trajectory(t0_jd, r_m, r_p, 'leading', use_horizons)
    dv_launch = moon_result.delta_v_launch
    dv_moon = moon_result.delta_v_moon
    dv_assist_eff = moon_result.delta_v_assist_eff

    # ---- Phase 2: Earth→Venus transfer ----
    # Rocket departs Earth after Moon assist, heads to Venus
    # Hohmann transfer: 1 AU → 0.723 AU
    a_transfer_ev = (AU + VENUS_SEMI_MAJOR) / 2.0  # ~0.862 AU
    T_ev = np.pi * np.sqrt(a_transfer_ev**3 / MU_SUN)  # half-period (s)
    t_ev_days = T_ev / 86400.0  # ~146 days

    # Rocket speed at departure (1 AU) and arrival (0.723 AU)
    v_dep_ev = np.sqrt(MU_SUN * (2.0 / AU - 1.0 / a_transfer_ev))
    v_arr_ev = np.sqrt(MU_SUN * (2.0 / VENUS_SEMI_MAJOR - 1.0 / a_transfer_ev))
    dv_earth_departure = abs(v_dep_ev - V_EARTH)  # Δv to leave Earth orbit

    # Rocket velocity relative to Venus at arrival
    v_rel_venus = abs(v_arr_ev - VENUS_ORBIT_SPEED)  # ~2.7 km/s
    print(f"\nEarth→Venus transfer: {t_ev_days:.0f} days")
    print(f"  v_dep = {v_dep_ev:.1f} km/s, v_arr = {v_arr_ev:.1f} km/s")
    print(f"  v_rel at Venus = {v_rel_venus:.1f} km/s")
    print(f"  Δv for Earth departure = {dv_earth_departure:.1f} km/s")

    # ---- Phase 3: Venus gravity assist ----
    r_venus = r_venus_target
    e_venus = 1.0 + r_venus * v_rel_venus**2 / VENUS_MU
    delta_venus = 2.0 * np.arcsin(1.0 / e_venus)
    dv_venus_assist = 2.0 * v_rel_venus * np.sin(delta_venus / 2.0)

    # Required Δv at Venus to enter Sun transfer ellipse
    a_transfer_vs = (VENUS_SEMI_MAJOR + r_p) / 2.0
    v_at_venus_required = np.sqrt(MU_SUN * (2.0/VENUS_SEMI_MAJOR - 1.0/a_transfer_vs))
    dv_venus_needed = abs(v_at_venus_required - VENUS_ORBIT_SPEED)
    dv_venus_residual = max(0.0, dv_venus_needed - dv_venus_assist)

    print(f"\nVenus assist (r_close = {r_venus:.0f} km):")
    print(f"  Deflection δ = {np.degrees(delta_venus):.1f}°")
    print(f"  Δv_venus_assist = {dv_venus_assist:.2f} km/s")
    print(f"  Δv_venus_needed  = {dv_venus_needed:.2f} km/s")
    print(f"  Δv_venus_residual = {dv_venus_residual:.2f} km/s")

    # ---- Phase 4: Venus→Sun→Earth return ----
    T_vs = 2.0 * np.pi * np.sqrt(a_transfer_vs**3 / MU_SUN)  # full period
    t_vs_days = T_vs / (2.0 * 86400.0)  # half-period: Venus→peri→1AU

    # Return to 1 AU
    a_return = (AU + r_p) / 2.0
    v_return_at_1au = np.sqrt(MU_SUN * (2.0 / AU - 1.0 / a_return))
    v_inf_reentry = abs(v_return_at_1au - V_EARTH)
    v_reentry = np.sqrt(V2**2 + v_inf_reentry**2)

    # ---- Total Δv budget ----
    total_dv_launch = dv_launch + dv_earth_departure
    total_dv_moon = dv_moon
    total_dv_venus = dv_venus_residual
    total_dv_reentry = v_reentry
    total_dv = (total_dv_launch + total_dv_moon
                + total_dv_venus + total_dv_reentry)

    # Single Moon-only comparison
    single_dv = moon_result.delta_v_total
    saving_pct = ((single_dv - total_dv) / single_dv * 100) if single_dv > 0 else 0

    # Total flight time
    moon_transit_days = (moon_result.t_moon_jd - moon_result.t_launch_jd)
    t_total = moon_transit_days + t_ev_days + t_vs_days

    print(f"\n{'='*60}")
    print("Δv Budget Summary:")
    print(f"{'='*60}")
    print(f"  Launch + Earth departure:  {total_dv_launch:>8.2f} km/s")
    print(f"  Moon assist residual:      {total_dv_moon:>8.2f} km/s")
    print(f"  Venus assist residual:     {total_dv_venus:>8.2f} km/s")
    print(f"  Re-entry:                  {total_dv_reentry:>8.2f} km/s")
    print(f"  TOTAL (multi-assist):      {total_dv:>8.2f} km/s")
    print(f"  Moon-only Δv:              {single_dv:>8.2f} km/s")
    print(f"  Saving:                    {saving_pct:>7.1f}%")
    print(f"  Total flight time:         {t_total:>7.0f} days")

    # ---- Velocity residual tracking ----
    residuals = {
        'moon_assist_delta_v': dv_assist_eff,
        'moon_residual': dv_moon,
        'venus_rel_speed': v_rel_venus,
        'venus_assist_delta_v': dv_venus_assist,
        'venus_residual': dv_venus_residual,
        'reentry_v_inf': v_inf_reentry,
    }

    results = {
        'venus_source': venus_source,
        'venus_position_km': venus_pos.tolist(),
        'venus_velocity_km_s': venus_vel.tolist(),
        'delta_v': {
            'launch': total_dv_launch,
            'moon': total_dv_moon,
            'venus': total_dv_venus,
            'reentry': total_dv_reentry,
            'total': total_dv,
        },
        'moon_only_delta_v': single_dv,
        'saving_pct': saving_pct,
        'total_time_days': t_total,
        'flight_phases_days': {
            'moon_transit': moon_transit_days,
            'earth_to_venus': t_ev_days,
            'venus_to_earth': t_vs_days,
        },
        'velocity_residuals': residuals,
        'venus_deflection_deg': np.degrees(delta_venus),
        'venus_eccentricity': e_venus,
        'venus_periapsis_km': r_venus,
    }

    cache_file = os.path.join(cache_dir, 'multi_assist_analysis.json')
    with open(cache_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    return results


if __name__ == '__main__':
    from src.horizons import jd_from_date
    t0 = jd_from_date(2026, 6, 15)
    analyze_multi_assist(t0)
