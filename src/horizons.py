#!/usr/bin/env python3
"""
JPL Horizons Ephemeris Access Module.

Data sources (tried in order):
  1. JPL Horizons proxy (via jpl_forward.py → http://8.216.49.176:18766)
  2. Cached 2026 data (data/horizons_cache_2026.json) — offline fallback

All positions are heliocentric (CENTER='@10' = Sun body center),
J2000 ecliptic reference frame. Units: km, km/s.

IMPORTANT: CENTER='@10' (with @ prefix) = Sun body center.
CENTER='10' (without @) = Caussols ground station → WRONG.
"""

import json
import os
import numpy as np

from src.utils import AU

_CACHED_DATA = None
_PROXY_PATCHED = False


def _patch_proxy():
    """Apply jpl_forward monkey-patch to use Horizons proxy."""
    global _PROXY_PATCHED
    if _PROXY_PATCHED:
        return
    _PROXY_PATCHED = True
    try:
        import jpl_forward  # noqa: F401 — monkey-patches astroquery
    except ImportError:
        pass


def _load_cache():
    """Load cached 2026 Horizons data (heliocentric)."""
    global _CACHED_DATA
    if _CACHED_DATA is not None:
        return _CACHED_DATA
    cache_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                               'data', 'horizons_cache_2026.json')
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            _CACHED_DATA = json.load(f)
    return _CACHED_DATA


def get_horizons_state(body_name, jd, prefer_proxy=False):
    """
    Get heliocentric state from Horizons (proxy or cache).

    Parameters
    ----------
    body_name : str — 'sun', 'earth', 'moon'
    jd : float — Julian date
    prefer_proxy : bool — try proxy before cache

    Returns
    -------
    tuple (position, velocity) — numpy arrays [x,y,z] in km, km/s
    """
    if body_name.lower() == 'sun':
        return np.zeros(3), np.zeros(3)

    # Try proxy first if preferred
    if prefer_proxy:
        try:
            _patch_proxy()
            from astroquery.jplhorizons import Horizons
            from astropy.time import Time
            body_ids = {'earth': '399', 'moon': '301'}
            t_str = Time(jd, format='jd', scale='tdb').iso[:10]
            obj = Horizons(id=body_ids[body_name.lower()],
                           location='@10',
                           epochs={'start': t_str, 'stop': t_str, 'step': '1d'})
            tbl = obj.vectors(refplane='ecliptic', aberrations='geometric')
            AU_KM = 149597870.7
            DAY_SEC = 86400.0
            pos = np.array([float(tbl['x'][0]) * AU_KM,
                             float(tbl['y'][0]) * AU_KM,
                             float(tbl['z'][0]) * AU_KM])
            vel = np.array([float(tbl['vx'][0]) * AU_KM / DAY_SEC,
                             float(tbl['vy'][0]) * AU_KM / DAY_SEC,
                             float(tbl['vz'][0]) * AU_KM / DAY_SEC])
            return pos, vel
        except Exception:
            pass

    # Fallback: cache
    cache = _load_cache()
    if cache is not None:
        body_key = body_name.capitalize()
        epochs = cache['bodies'][body_key]['epochs']
        best = min(epochs, key=lambda e: abs(e['jd_tdb'] - jd))
        pos = np.array([best['x_km'], best['y_km'], best['z_km']])
        vel = np.array([best['vx_km_s'], best['vy_km_s'], best['vz_km_s']])
        return pos, vel

    raise RuntimeError(f"No Horizons data for {body_name} at JD {jd}")


def get_all_states_at_jd(jd, prefer_proxy=False):
    """Get Sun, Earth, Moon heliocentric states at a given JD."""
    return {
        'sun': (np.zeros(3), np.zeros(3)),
        'earth': get_horizons_state('earth', jd, prefer_proxy),
        'moon': get_horizons_state('moon', jd, prefer_proxy),
    }


def get_daily_states(jd_start, n_days, bodies=('sun','earth','moon'),
                      prefer_proxy=False):
    """Get daily heliocentric states for specified bodies."""
    result = {'jd': np.zeros(n_days)}
    for body in bodies:
        result[f'{body}_pos'] = np.zeros((n_days, 3))
        result[f'{body}_vel'] = np.zeros((n_days, 3))

    for i in range(n_days):
        jd = jd_start + i
        result['jd'][i] = jd
        for body in bodies:
            pos, vel = get_horizons_state(body, jd, prefer_proxy)
            result[f'{body}_pos'][i] = pos
            result[f'{body}_vel'][i] = vel
    return result


def jd_from_date(year, month, day, hour=0, minute=0, second=0):
    """Convert calendar date to Julian date (TDB)."""
    from astropy.time import Time
    t = Time({'year': year, 'month': month, 'day': day,
              'hour': hour, 'minute': minute, 'second': second},
             scale='tdb')
    return t.jd


def _init_ephemeris():
    """Check if Horizons data is available."""
    return _load_cache() is not None


# Backward compat aliases
get_sun_earth_moon_states = get_all_states_at_jd
get_body_state = get_horizons_state


if __name__ == '__main__':
    print("Testing Horizons access...")
    jd = jd_from_date(2026, 6, 15)
    earth_p, earth_v = get_horizons_state('earth', jd)
    moon_p, moon_v = get_horizons_state('moon', jd)
    r_earth = np.linalg.norm(earth_p)
    r_moon = np.linalg.norm(moon_p)
    r_em = np.linalg.norm(earth_p - moon_p)
    print(f"  Earth-Sun:  {r_earth/AU:.6f} AU = {r_earth:.0f} km")
    print(f"  Moon-Sun:   {r_moon/AU:.6f} AU = {r_moon:.0f} km")
    print(f"  Moon-Earth: {r_em:.0f} km")
    print(f"  Horizons access OK (cache mode)")
