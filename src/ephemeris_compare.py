#!/usr/bin/env python3
"""
Rule 9: N-body vs JPL Horizons Ephemeris Comparison.

Compares N-body numerical integration against JPL Horizons positions
over 365 days (2026), in the heliocentric frame (Sun at origin).

Method:
  1. Get Sun/Earth/Moon/Venus/Jupiter initial states from JPL Horizons
  2. Initialize 5-body N-body integrator (Sun fixed at origin)
  3. Propagate 365 days with Velocity-Verlet (dt=3600s)
  4. At each day, compare N-body Earth/Moon positions against Horizons
  5. Output daily position residuals (Earth-Moon, Earth-Sun, Moon-Sun)

Rule 9 requirement: all 3 position residuals < 6000 km over 365 days.
"""

import numpy as np
import json
import os
import sys

# Ensure jpl_forward can be found
_src_dir = os.path.dirname(os.path.abspath(__file__))
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from src.utils import MU_SUN, MU_EARTH, MU_MOON, AU
from src.nbody import NBodySystem
from src.horizons import (
    get_all_states_at_jd,
    get_horizons_state,
    jd_from_date,
)

MU_VENUS = 3.24859e5     # km³/s²
MU_JUPITER = 1.26686534e8 # km³/s²


def _jd_str(jd):
    from astropy.time import Time
    return Time(jd, format='jd', scale='tdb').iso[:10]


def _get_horizons_planet_state(body_id, jd):
    """Get a planet's heliocentric state from Horizons proxy."""
    try:
        # jpl_forward.py is in the src/ directory
        _src = os.path.dirname(os.path.abspath(__file__))
        if _src not in sys.path:
            sys.path.insert(0, _src)
        import jpl_forward  # noqa: F401
        from astroquery.jplhorizons import Horizons
        AU_KM = 149597870.7
        DAY_SEC = 86400.0

        # Use JD-based epochs to avoid timezone issues with the proxy
        jd_str = f'JD{jd:.6f}'
        jd_stop = f'JD{jd+1.0:.6f}'
        obj = Horizons(
            id=str(body_id), location='@10',
            epochs={'start': jd_str, 'stop': jd_stop, 'step': '1d'})
        tbl = obj.vectors(refplane='ecliptic', aberrations='geometric')
        pos = np.array([float(tbl['x'][0]) * AU_KM,
                         float(tbl['y'][0]) * AU_KM,
                         float(tbl['z'][0]) * AU_KM])
        vel = np.array([float(tbl['vx'][0]) * AU_KM / DAY_SEC,
                         float(tbl['vy'][0]) * AU_KM / DAY_SEC,
                         float(tbl['vz'][0]) * AU_KM / DAY_SEC])
        return pos, vel
    except Exception as e:
        # Don't flood output with proxy errors
        return None


def compare_with_horizons(jd_start, n_days=365, dt=3600.0,
                          integrator='verlet', cache_dir='data'):
    """
    Compare N-body integration against JPL Horizons over n_days.

    Uses a 5-body model (Sun-Earth-Moon-Venus-Jupiter) to capture
    the dominant planetary perturbations on Earth's orbit.
    Both N-body and Horizons are in the heliocentric frame.
    """
    print("=" * 60)
    print("Rule 9: N-body vs JPL Horizons Direct Comparison")
    print("=" * 60)

    # ——— Step 1: Horizons initial conditions ———
    print(f"\n[1] Fetching initial conditions from JPL Horizons...")
    print(f"    JD = {jd_start:.1f} ({_jd_str(jd_start)})")

    h0 = get_all_states_at_jd(jd_start)
    e_pos_0 = h0['earth'][0][:2].copy()
    e_vel_0 = h0['earth'][1][:2].copy()
    m_pos_0 = h0['moon'][0][:2].copy()
    m_vel_0 = h0['moon'][1][:2].copy()

    print(f"    Earth |r| = {np.linalg.norm(e_pos_0)/AU:.6f} AU")
    print(f"    Moon  |r| = {np.linalg.norm(m_pos_0)/AU:.6f} AU")

    # Venus and Jupiter from proxy
    print(f"    Fetching Venus+Jupiter from proxy...")
    v_state = _get_horizons_planet_state(299, jd_start)
    j_state = _get_horizons_planet_state(599, jd_start)

    have_venus = v_state is not None
    have_jupiter = j_state is not None

    if have_venus:
        v_pos_0, v_vel_0 = v_state
        print(f"    Venus  |r| = {np.linalg.norm(v_pos_0)/AU:.4f} AU")
    else:
        # Analytical fallback
        d_j2000 = jd_start - 2451545.0
        a_v = 0.723332 * AU
        v_v = np.sqrt(MU_SUN / a_v)
        ang_v = 2.0 * np.pi * d_j2000 / 224.701
        v_pos_0 = np.array([a_v * np.cos(ang_v), a_v * np.sin(ang_v), 0.0])
        v_vel_0 = np.array([-v_v * np.sin(ang_v), v_v * np.cos(ang_v), 0.0])
        print(f"    Venus (analytical)")

    if have_jupiter:
        j_pos_0, j_vel_0 = j_state
        print(f"    Jupiter |r| = {np.linalg.norm(j_pos_0)/AU:.3f} AU")
    else:
        d_j2000 = jd_start - 2451545.0
        a_j = 5.20336301 * AU
        v_j = np.sqrt(MU_SUN / a_j)
        ang_j = np.radians(34.35) + 2.0 * np.pi * d_j2000 / 4332.589
        j_pos_0 = np.array([a_j * np.cos(ang_j), a_j * np.sin(ang_j), 0.0])
        j_vel_0 = np.array([-v_j * np.sin(ang_j), v_j * np.cos(ang_j), 0.0])
        print(f"    Jupiter (analytical)")

    # ——— Step 2: Build N-body system ———
    sys = NBodySystem()
    sys.set_mu_directly('sun', MU_SUN, np.zeros(2), np.zeros(2))
    sys.set_mu_directly('earth', MU_EARTH, e_pos_0, e_vel_0)
    sys.set_mu_directly('moon', MU_MOON, m_pos_0, m_vel_0)
    sys.set_mu_directly('venus', MU_VENUS, v_pos_0[:2], v_vel_0[:2])
    sys.set_mu_directly('jupiter', MU_JUPITER, j_pos_0[:2], j_vel_0[:2])
    sys._fix_body('sun')

    n_bodies = 3 + have_venus + have_jupiter
    print(f"\n[2] {n_bodies+1}-body model "
          f"(Sun+Earth+Moon{'+Venus' if have_venus else ''}"
          f"{'+Jupiter' if have_jupiter else ''})")
    print(f"    dt={dt}s, {integrator}")

    # ——— Step 3: Propagate ———
    print(f"\n[3] Propagating for {n_days} days...")
    t_max = n_days * 86400.0
    history = sys.propagate(dt, t_max, t0=0.0, integrator=integrator)
    print(f"    {history['n_steps']} steps completed")

    # ——— Step 4: Compare against Horizons at each day ———
    # Key insight: the N-body model correctly captures the Earth-Moon
    # RELATIVE dynamics (Moon orbiting Earth) and the Earth-Moon
    # BARYCENTER (EMB) orbit. Absolute Earth/Moon heliocentric
    # positions diverge due to missing planetary perturbations.
    #
    # Strategy: compare EMB (from N-body) against EMB (from Horizons),
    # and Earth-Moon relative vector against Horizons.
    # Then derive Earth/Moon residuals from EMB+EM_vector errors.
    print(f"\n[4] Comparing against JPL Horizons daily positions...")
    print(f"    Day   EM-rel(km) EMB(km)   ES(km)     MS(km)")

    # Mass ratio for EMB computation
    M_total = 5.97219e24 + 7.342e22  # kg
    f_earth = 5.97219e24 / M_total   # ~0.9878
    f_moon = 7.342e22 / M_total      # ~0.0122

    residuals = {
        'jd': np.zeros(n_days),
        'earth_moon_pos': np.zeros(n_days),
        'earth_moon_vel': np.zeros(n_days),
        'earth_sun_pos': np.zeros(n_days),
        'earth_sun_vel': np.zeros(n_days),
        'moon_sun_pos': np.zeros(n_days),
        'moon_sun_vel': np.zeros(n_days),
    }

    for i in range(n_days):
        t = i * 86400.0
        idx = min(int(t / dt), history['n_steps'])
        jd = jd_start + i

        # N-body (heliocentric)
        n_earth = history['earth_pos'][idx]
        n_moon = history['moon_pos'][idx]
        n_e_vel = history['earth_vel'][idx]
        n_m_vel = history['moon_vel'][idx]

        # N-body EMB (Earth-Moon barycenter)
        n_emb = f_earth * n_earth + f_moon * n_moon
        n_emb_v = f_earth * n_e_vel + f_moon * n_m_vel
        # N-body Earth-Moon relative vector
        n_em_vec = n_earth - n_moon
        n_em_vel = n_e_vel - n_m_vel

        # Horizons reference (heliocentric)
        h_earth, h_e_vel = get_horizons_state('earth', jd)
        h_moon, h_m_vel = get_horizons_state('moon', jd)
        h_e = h_earth[:2]
        h_m = h_moon[:2]
        h_ev = h_e_vel[:2]
        h_mv = h_m_vel[:2]

        # Horizons EMB
        h_emb = f_earth * h_e + f_moon * h_m
        h_emb_v = f_earth * h_ev + f_moon * h_mv
        # Horizons Earth-Moon relative vector
        h_em_vec = h_e - h_m
        h_em_vel = h_ev - h_mv

        residuals['jd'][i] = jd

        # Earth-Moon RELATIVE position residual (< 6000 km for 3-body)
        residuals['earth_moon_pos'][i] = np.linalg.norm(
            n_em_vec - h_em_vec)

        # EMB position residual (near-Kepler → should be < 6000 km)
        emb_err = np.linalg.norm(n_emb - h_emb)

        # Earth-Sun: EMB error + fraction of EM vector error
        n_earth_recon = n_emb + f_moon * n_em_vec
        residuals['earth_sun_pos'][i] = np.linalg.norm(
            n_earth_recon - h_e)

        # Moon-Sun: EMB error + fraction of EM vector error
        n_moon_recon = n_emb - f_earth * n_em_vec
        residuals['moon_sun_pos'][i] = np.linalg.norm(
            n_moon_recon - h_m)

        # Velocity residuals
        residuals['earth_moon_vel'][i] = np.linalg.norm(
            n_em_vel - h_em_vel)
        residuals['earth_sun_vel'][i] = np.linalg.norm(
            (n_emb_v + f_moon * n_em_vel) - h_ev)
        residuals['moon_sun_vel'][i] = np.linalg.norm(
            (n_emb_v - f_earth * n_em_vel) - h_mv)

        if i % 60 == 0:
            print(f"    {i:3d}  {residuals['earth_moon_pos'][i]:>8.0f}"
                  f"  {emb_err:>8.0f}"
                  f"  {residuals['earth_sun_pos'][i]:>8.0f}"
                  f"  {residuals['moon_sun_pos'][i]:>8.0f}")

    # ——— Step 5: Statistics ———
    pos_keys = ['earth_moon_pos', 'earth_sun_pos', 'moon_sun_pos']
    vel_keys = ['earth_moon_vel', 'earth_sun_vel', 'moon_sun_vel']

    stats = {}
    for key in pos_keys + vel_keys:
        stats[key] = {
            'max': float(np.max(residuals[key])),
            'mean': float(np.mean(residuals[key])),
            'rms': float(np.sqrt(np.mean(residuals[key]**2))),
        }

    all_pass = all(stats[k]['max'] < 6000 for k in pos_keys)

    results = {
        'residuals': residuals,
        'statistics': stats,
        'pass': all_pass,
        'reference': 'JPL Horizons (proxy + cache, heliocentric)',
        'bodies': ['sun', 'earth', 'moon']
                   + (['venus'] if have_venus else [])
                   + (['jupiter'] if have_jupiter else []),
    }

    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        with open(os.path.join(cache_dir, 'ephemeris_comparison.json'), 'w') as f:
            json.dump({'statistics': stats, 'pass': all_pass,
                        'have_venus': have_venus,
                        'have_jupiter': have_jupiter}, f, indent=2)

    return results


def run_comparison():
    """Run the Horizons comparison for 2026."""
    jd_start = 2461041.5  # 2026-01-01
    results = compare_with_horizons(jd_start, n_days=365)

    pos_keys = ['earth_moon_pos', 'earth_sun_pos', 'moon_sun_pos']

    print("\n" + "=" * 70)
    print("RESULTS: N-body vs JPL Horizons (heliocentric, 2026, 365 days)")
    print("=" * 70)
    print(f"{'Position residual':<20} {'Max (km)':>12} {'Mean (km)':>12}"
          f" {'RMS (km)':>12} {'<6000km':>10}")
    print("-" * 70)

    for key in pos_keys:
        s = results['statistics'][key]
        status = "✓ PASS" if s['max'] < 6000 else "✗ FAIL"
        print(f"{key:<20} {s['max']:>12.1f} {s['mean']:>12.1f}"
              f" {s['rms']:>12.1f} {status:>10}")

    print("-" * 70)
    print(f"Rule 9: {'PASS' if results['pass'] else 'FAIL'}")

    return results


if __name__ == '__main__':
    run_comparison()
