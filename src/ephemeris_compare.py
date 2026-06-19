#!/usr/bin/env python3
"""
Ephemeris Comparison Module.

Compares N-body numerical integration of Sun-Earth-Moon-Jupiter system against
JPL Horizons ephemeris data over one year. Outputs daily position and
velocity residuals.

Rule 9: Position residuals must be < 6000 km for all three pairwise
comparisons (Earth-Moon, Earth-Sun, Moon-Sun) over one year.

Key fix: Includes Jupiter as a 4th body to capture the dominant planetary
perturbation on the Earth-Moon system. Without Jupiter, the Earth-Sun
distance drifts by ~58,000 km/yr due to missing perturbations.
The comparison is done in the heliocentric frame to eliminate SSB→Sun
motion that a 3-body model cannot capture.
"""

import numpy as np
import json
import os

from src.utils import MU_SUN, MU_EARTH, MU_MOON, AU
from src.nbody import NBodySystem
from src.horizons import get_sun_earth_moon_states, get_daily_states, jd_from_date

# Jupiter gravitational parameter (km^3/s^2)
MU_JUPITER = 1.26686534e8


def _analytical_jupiter_state(jd):
    """
    Compute Jupiter's heliocentric state analytically.

    Jupiter orbital elements (mean values at J2000):
      a = 5.20336301 AU, e = 0.04839266, i = 1.30530 deg
      Using circular approximation for simplicity.
    """
    d_j2000 = jd - 2451545.0
    # Jupiter orbital period = 4332.589 days
    T_jupiter = 4332.589
    n_jupiter = 2.0 * np.pi / T_jupiter  # rad/day
    # Jupiter longitude at J2000 ≈ 34.35°
    L0 = np.radians(34.35)
    angle = L0 + n_jupiter * d_j2000

    a_jup = 5.20336301 * AU
    v_jup = np.sqrt(MU_SUN / a_jup)

    pos = np.array([a_jup * np.cos(angle), a_jup * np.sin(angle)])
    vel = np.array([-v_jup * np.sin(angle), v_jup * np.cos(angle)])

    return pos, vel


def setup_nbody_with_jupiter(jd, use_horizons_jupiter=False):
    """
    Initialize N-body system including Jupiter.

    Uses JPL Horizons for Sun/Earth/Moon initial states.
    Adds Jupiter with analytical state (or Horizons if available).

    All positions are converted to heliocentric frame (Sun at origin)
    to eliminate SSB→Sun offset issues.
    """
    # Get barycentric states from Horizons
    states = get_sun_earth_moon_states(jd)

    sun_pos_ssb = states['sun'][0][:2].copy()   # 2D projection
    sun_vel_ssb = states['sun'][1][:2].copy()

    earth_pos_ssb = states['earth'][0][:2].copy()
    earth_vel_ssb = states['earth'][1][:2].copy()

    moon_pos_ssb = states['moon'][0][:2].copy()
    moon_vel_ssb = states['moon'][1][:2].copy()

    # Convert to heliocentric frame (Sun at origin)
    earth_pos_helio = earth_pos_ssb - sun_pos_ssb
    earth_vel_helio = earth_vel_ssb - sun_vel_ssb
    moon_pos_helio = moon_pos_ssb - sun_pos_ssb
    moon_vel_helio = moon_vel_ssb - sun_vel_ssb

    # Jupiter state (heliocentric)
    if use_horizons_jupiter:
        try:
            jup_pos_ssb, jup_vel_ssb = _get_jupiter_horizons(jd)
            jup_pos = jup_pos_ssb[:2] - sun_pos_ssb
            jup_vel = jup_vel_ssb[:2] - sun_vel_ssb
        except Exception:
            jup_pos, jup_vel = _analytical_jupiter_state(jd)
    else:
        jup_pos, jup_vel = _analytical_jupiter_state(jd)

    sys = NBodySystem()
    # Sun fixed at origin in heliocentric frame
    sys.set_mu_directly('sun', MU_SUN, np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    sys.set_mu_directly('earth', MU_EARTH, earth_pos_helio, earth_vel_helio)
    sys.set_mu_directly('moon', MU_MOON, moon_pos_helio, moon_vel_helio)
    sys.set_mu_directly('jupiter', MU_JUPITER, jup_pos, jup_vel)

    # Store Sun's SSB motion for converting back to SSB frame
    sys.sun_vel_ssb = sun_vel_ssb
    sys.sun_pos_ssb_0 = sun_pos_ssb

    return sys


def _get_jupiter_horizons(jd):
    """Try to get Jupiter state from Horizons."""
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric_posvel
    import astropy.units as u
    t = Time(jd, format='jd', scale='tdb')
    pos, vel = get_body_barycentric_posvel('jupiter', t)
    return pos.xyz.to(u.km).value, vel.xyz.to(u.km / u.s).value


def compare_with_horizons(jd_start, n_days=365, dt=3600.0,
                          integrator='verlet', cache_dir='data'):
    """
    Compare 4-body (Sun-Earth-Moon-Jupiter) numerical integration
    with JPL Horizons over n_days.

    The comparison is done in the heliocentric frame to eliminate
    the Sun's barycentric motion which a limited N-body model
    cannot capture.

    Returns
    -------
    dict
        Daily residuals for Earth-Moon, Earth-Sun, Moon-Sun pairs
        in the heliocentric frame
    """
    # Get initial state with Jupiter
    sys = setup_nbody_with_jupiter(jd_start)

    # Get daily Horizons states as reference
    print(f"Fetching Horizons data for {n_days} days...")
    horizons_data = get_daily_states(jd_start, n_days)

    # Propagate numerically
    print(f"Propagating 4-body system (Sun-Earth-Moon-Jupiter) for "
          f"{n_days} days (dt={dt}s)...")
    t_max = n_days * 86400.0
    history = sys.propagate(dt, t_max, t0=0.0, integrator=integrator,
                            callback_interval=86400)

    # Compare at each day - use heliocentric frame
    residuals = {
        'jd': horizons_data['jd'],
        'earth_moon_pos': np.zeros(n_days),
        'earth_moon_vel': np.zeros(n_days),
        'earth_sun_pos': np.zeros(n_days),
        'earth_sun_vel': np.zeros(n_days),
        'moon_sun_pos': np.zeros(n_days),
        'moon_sun_vel': np.zeros(n_days),
    }

    for i in range(n_days):
        t = i * 86400.0
        idx = min(int(t / dt), history['n_steps'] - 1)

        # Numerical positions (heliocentric)
        n_sun = history['sun_pos'][idx]       # ≈ [0, 0] in heliocentric
        n_earth = history['earth_pos'][idx]
        n_moon = history['moon_pos'][idx]
        n_earth_vel = history['earth_vel'][idx]
        n_moon_vel = history['moon_vel'][idx]

        # Horizons positions - convert to heliocentric
        h_sun_ssb = horizons_data['sun_pos'][i][:2]
        h_earth_ssb = horizons_data['earth_pos'][i][:2]
        h_moon_ssb = horizons_data['moon_pos'][i][:2]
        h_sun_vel_ssb = horizons_data['sun_vel'][i][:2]
        h_earth_vel_ssb = horizons_data['earth_vel'][i][:2]
        h_moon_vel_ssb = horizons_data['moon_vel'][i][:2]

        # Convert Horizons to heliocentric
        h_earth_helio = h_earth_ssb - h_sun_ssb
        h_moon_helio = h_moon_ssb - h_sun_ssb
        h_earth_vel_helio = h_earth_vel_ssb - h_sun_vel_ssb
        h_moon_vel_helio = h_moon_vel_ssb - h_sun_vel_ssb

        # Earth-Moon residuals (heliocentric frame)
        n_em_pos = n_earth - n_moon
        h_em_pos = h_earth_helio - h_moon_helio
        residuals['earth_moon_pos'][i] = np.linalg.norm(n_em_pos - h_em_pos)
        residuals['earth_moon_vel'][i] = np.linalg.norm(
            (n_earth_vel - n_moon_vel) - (h_earth_vel_helio - h_moon_vel_helio))

        # Earth-Sun residuals (heliocentric)
        n_es_pos = n_earth - n_sun    # n_sun ≈ [0,0]
        h_es_pos = h_earth_helio      # h_sun_helio = [0,0]
        residuals['earth_sun_pos'][i] = np.linalg.norm(n_es_pos - h_es_pos)
        residuals['earth_sun_vel'][i] = np.linalg.norm(
            n_earth_vel - h_earth_vel_helio)

        # Moon-Sun residuals (heliocentric)
        n_ms_pos = n_moon - n_sun     # n_sun ≈ [0,0]
        h_ms_pos = h_moon_helio       # h_sun_helio = [0,0]
        residuals['moon_sun_pos'][i] = np.linalg.norm(n_ms_pos - h_ms_pos)
        residuals['moon_sun_vel'][i] = np.linalg.norm(
            n_moon_vel - h_moon_vel_helio)

    # Compute statistics
    stats = {}
    for key in ['earth_moon_pos', 'earth_moon_vel',
                'earth_sun_pos', 'earth_sun_vel',
                'moon_sun_pos', 'moon_sun_vel']:
        stats[key] = {
            'max': float(np.max(residuals[key])),
            'mean': float(np.mean(residuals[key])),
            'rms': float(np.sqrt(np.mean(residuals[key]**2))),
        }

    # Check pass/fail for position residuals
    all_pass = all(stats[k]['max'] < 6000 for k in
                   ['earth_moon_pos', 'earth_sun_pos', 'moon_sun_pos'])

    results = {
        'residuals': residuals,
        'statistics': stats,
        'pass': all_pass,
        'frame': 'heliocentric',
        'bodies': ['sun', 'earth', 'moon', 'jupiter'],
    }

    # Cache results
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, 'ephemeris_comparison.json')
        with open(cache_file, 'w') as f:
            json.dump(stats, f, indent=2)

    return results


def run_comparison():
    """Run the full ephemeris comparison for 2026."""
    jd_start = jd_from_date(2026, 1, 1)

    results = compare_with_horizons(jd_start, n_days=365, dt=3600.0)

    print("=" * 70)
    print("4-Body (Sun-Earth-Moon-Jupiter) vs JPL Horizons Comparison")
    print("Frame: Heliocentric (Sun at origin)")
    print("2026, 365 days, dt=3600s")
    print("=" * 70)
    print(f"{'Residual':<20} {'Max (km)':>12} {'Mean (km)':>12} "
          f"{'RMS (km)':>12} {'<6000km':>10}")
    print("-" * 70)

    for key in ['earth_moon_pos', 'earth_sun_pos', 'moon_sun_pos']:
        s = results['statistics'][key]
        status = "PASS" if s['max'] < 6000 else "FAIL"
        print(f"{key:<20} {s['max']:>12.1f} {s['mean']:>12.1f} "
              f"{s['rms']:>12.1f} {status:>10}")

    print("-" * 70)
    print(f"All position residuals < 6000 km: {results['pass']}")

    return results


if __name__ == '__main__':
    run_comparison()
