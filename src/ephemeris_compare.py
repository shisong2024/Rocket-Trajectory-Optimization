#!/usr/bin/env python3
"""
Ephemeris Comparison Module.

Compares N-body numerical integration of Sun-Earth-Moon system against
JPL Horizons ephemeris data over one year. Outputs daily position and
velocity residuals.

Rule 9: Position residuals must be < 6000 km for all three pairwise
comparisons (Earth-Moon, Earth-Sun, Moon-Sun) over one year.
"""

import numpy as np
import json
import os

from src.utils import (
    MU_SUN, MU_EARTH, MU_MOON, AU, R1, T_EARTH_SEC, jd_to_j2000
)
from src.nbody import NBodySystem
from src.horizons import (
    get_sun_earth_moon_states, get_daily_states, jd_from_date,
)


def setup_nbody_from_horizons(jd):
    """
    Initialize N-body system from JPL Horizons at a given JD.

    Parameters
    ----------
    jd : float
        Julian date for initial conditions

    Returns
    -------
    NBodySystem
        Initialized system
    float
        Initial JD
    """
    states = get_sun_earth_moon_states(jd)

    sys = NBodySystem()
    # Use gravitational parameters directly
    sys.set_mu_directly('sun', MU_SUN, states['sun'][0], states['sun'][1])
    sys.set_mu_directly('earth', MU_EARTH, states['earth'][0], states['earth'][1])
    sys.set_mu_directly('moon', MU_MOON, states['moon'][0], states['moon'][1])

    return sys


def compare_with_horizons(jd_start, n_days=365, dt=3600.0,
                          integrator='verlet', cache_dir='data'):
    """
    Compare N-body numerical integration with JPL Horizons over n_days.

    Propagates Sun-Earth-Moon system and compares with daily Horizons
    positions and velocities.

    Parameters
    ----------
    jd_start : float
        Starting Julian date
    n_days : int
        Number of days to compare
    dt : float
        Integration time step (s)
    integrator : str
        'verlet' or 'rk4'
    cache_dir : str
        Directory for caching results

    Returns
    -------
    dict
        Daily residuals for Earth-Moon, Earth-Sun, Moon-Sun pairs
    """
    # Get initial state from Horizons
    sys = setup_nbody_from_horizons(jd_start)

    # Get daily Horizons states as reference
    print(f"Fetching Horizons data for {n_days} days...")
    horizons_data = get_daily_states(jd_start, n_days)

    # Propagate numerically
    print(f"Propagating N-body system for {n_days} days (dt={dt}s)...")
    t_max = n_days * 86400.0
    history = sys.propagate(dt, t_max, t0=0.0, integrator=integrator,
                            callback_interval=86400)

    # Compare at each day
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
        idx = int(t / dt)

        # Numerical positions at this time
        n_sun = history['sun_pos'][idx]
        n_earth = history['earth_pos'][idx]
        n_moon = history['moon_pos'][idx]
        n_sun_vel = history['sun_vel'][idx]
        n_earth_vel = history['earth_vel'][idx]
        n_moon_vel = history['moon_vel'][idx]

        # Horizons positions
        h_sun = horizons_data['sun_pos'][i]
        h_earth = horizons_data['earth_pos'][i]
        h_moon = horizons_data['moon_pos'][i]
        h_sun_vel = horizons_data['sun_vel'][i]
        h_earth_vel = horizons_data['earth_vel'][i]
        h_moon_vel = horizons_data['moon_vel'][i]

        # Earth-Moon residuals
        n_em_pos = n_earth - n_moon
        h_em_pos = h_earth - h_moon
        residuals['earth_moon_pos'][i] = np.linalg.norm(n_em_pos - h_em_pos)
        residuals['earth_moon_vel'][i] = np.linalg.norm(
            (n_earth_vel - n_moon_vel) - (h_earth_vel - h_moon_vel))

        # Earth-Sun residuals
        n_es_pos = n_earth - n_sun
        h_es_pos = h_earth - h_sun
        residuals['earth_sun_pos'][i] = np.linalg.norm(n_es_pos - h_es_pos)
        residuals['earth_sun_vel'][i] = np.linalg.norm(
            (n_earth_vel - n_sun_vel) - (h_earth_vel - h_sun_vel))

        # Moon-Sun residuals
        n_ms_pos = n_moon - n_sun
        h_ms_pos = h_moon - h_sun
        residuals['moon_sun_pos'][i] = np.linalg.norm(n_ms_pos - h_ms_pos)
        residuals['moon_sun_vel'][i] = np.linalg.norm(
            (n_moon_vel - n_sun_vel) - (h_moon_vel - h_sun_vel))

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

    results = {
        'residuals': residuals,
        'statistics': stats,
        'pass': all(stats[k]['max'] < 6000 for k in
                    ['earth_moon_pos', 'earth_sun_pos', 'moon_sun_pos']),
    }

    # Cache results
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, 'ephemeris_comparison.json')
        # Save only statistics (residuals arrays are large)
        with open(cache_file, 'w') as f:
            json.dump(stats, f, indent=2)

    return results


def run_comparison():
    """Run the full ephemeris comparison for 2026."""
    jd_start = 2461041.5  # 2026-01-01 JD (TDB)
    # Actually compute it properly
    jd_start = jd_from_date(2026, 1, 1)

    results = compare_with_horizons(jd_start, n_days=365, dt=3600.0)

    print("=" * 70)
    print("N-Body vs JPL Horizons Comparison (2026, 365 days)")
    print("=" * 70)
    print(f"{'Residual':<20} {'Max (km)':>12} {'Mean (km)':>12} {'RMS (km)':>12}")
    print("-" * 70)

    for key in ['earth_moon_pos', 'earth_sun_pos', 'moon_sun_pos']:
        s = results['statistics'][key]
        print(f"{key:<20} {s['max']:>12.1f} {s['mean']:>12.1f} {s['rms']:>12.1f}")

    print("-" * 70)
    print(f"All position residuals < 6000 km: {results['pass']}")

    return results


if __name__ == '__main__':
    run_comparison()
