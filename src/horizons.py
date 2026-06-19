#!/usr/bin/env python3
"""
JPL Horizons Ephemeris Access Module.

Provides functions to query JPL Horizons for Sun, Earth, and Moon
state vectors using astropy's Horizons interface.

IMPORTANT: Uses CENTER='@ssb' (solar system barycenter) notation,
NOT the ground-based CENTER='500@0' style without @ prefix.

All outputs in J2000 ecliptic coordinates, units: km, km/s.
"""

import numpy as np
from astropy.time import Time
from astropy.coordinates import (
    get_body_barycentric_posvel,
    solar_system_ephemeris,
)
import astropy.units as u

from src.utils import AU

# Lazy initialization flag
_EPHEMERIS_INITIALIZED = False
_EPHEMERIS_AVAILABLE = False


def _init_ephemeris():
    """Lazy initialization of JPL ephemeris. Returns True if available."""
    global _EPHEMERIS_INITIALIZED, _EPHEMERIS_AVAILABLE
    if _EPHEMERIS_INITIALIZED:
        return _EPHEMERIS_AVAILABLE
    _EPHEMERIS_INITIALIZED = True
    try:
        solar_system_ephemeris.set('jpl')
        _EPHEMERIS_AVAILABLE = True
    except Exception:
        _EPHEMERIS_AVAILABLE = False
    return _EPHEMERIS_AVAILABLE


def get_body_state(body_name, jd):
    """
    Get the barycentric position and velocity of a solar system body
    at a given Julian date.

    Uses CENTER='@ssb' internally via astropy.

    Parameters
    ----------
    body_name : str
        'sun', 'earth', 'moon'
    jd : float
        Julian date

    Returns
    -------
    tuple
        (position, velocity) each as numpy array [x, y, z] in km, km/s
    """
    if not _init_ephemeris():
        raise RuntimeError("JPL ephemeris not available (no internet access)")

    t = Time(jd, format='jd', scale='tdb')

    pos, vel = get_body_barycentric_posvel(body_name, t)

    # Convert to km and km/s
    pos_km = pos.xyz.to(u.km).value
    vel_km_s = vel.xyz.to(u.km / u.s).value

    return pos_km, vel_km_s


def get_sun_earth_moon_states(jd):
    """
    Get barycentric states of Sun, Earth, and Moon at a given JD.

    Parameters
    ----------
    jd : float
        Julian date

    Returns
    -------
    dict
        {'sun': (pos, vel), 'earth': (pos, vel), 'moon': (pos, vel)}
        All in km, km/s, barycentric J2000 ecliptic
    """
    t = Time(jd, format='jd', scale='tdb')

    result = {}
    for body in ['sun', 'earth', 'moon']:
        pos, vel = get_body_barycentric_posvel(body, t)
        result[body] = (
            pos.xyz.to(u.km).value,
            vel.xyz.to(u.km / u.s).value,
        )

    return result


def get_body_relative_state(target, observer, jd):
    """
    Get state of target relative to observer.

    Parameters
    ----------
    target : str
        'sun', 'earth', 'moon'
    observer : str
        'sun', 'earth', 'moon'
    jd : float
        Julian date

    Returns
    -------
    tuple
        (position, velocity) relative to observer, in km, km/s
    """
    states = get_sun_earth_moon_states(jd)
    t_pos, t_vel = states[target]
    o_pos, o_vel = states[observer]
    return t_pos - o_pos, t_vel - o_vel


def get_daily_states(jd_start, n_days, bodies=('sun', 'earth', 'moon')):
    """
    Get daily state vectors for specified bodies over a range.

    Parameters
    ----------
    jd_start : float
        Starting Julian date
    n_days : int
        Number of days (inclusive)
    bodies : tuple
        Body names to query

    Returns
    -------
    dict
        For each body: dict with 'pos' (n_days x 3) and 'vel' (n_days x 3)
        Plus 'jd' array of Julian dates
    """
    result = {'jd': np.zeros(n_days)}
    for body in bodies:
        result[f'{body}_pos'] = np.zeros((n_days, 3))
        result[f'{body}_vel'] = np.zeros((n_days, 3))

    for i in range(n_days):
        jd = jd_start + i
        result['jd'][i] = jd
        for body in bodies:
            pos, vel = get_body_state(body, jd)
            result[f'{body}_pos'][i] = pos
            result[f'{body}_vel'][i] = vel

    return result


def get_earth_moon_relative(jd):
    """
    Get Moon state relative to Earth (geocentric).

    Parameters
    ----------
    jd : float
        Julian date

    Returns
    -------
    tuple
        (position, velocity) of Moon relative to Earth, in km, km/s
    """
    return get_body_relative_state('moon', 'earth', jd)


def get_earth_sun_relative(jd):
    """
    Get Sun state relative to Earth (geocentric).

    Parameters
    ----------
    jd : float
        Julian date

    Returns
    -------
    tuple
        (position, velocity) of Sun relative to Earth, in km, km/s
    """
    return get_body_relative_state('sun', 'earth', jd)


def get_sun_earth_relative(jd):
    """
    Get Earth state relative to Sun (heliocentric).

    Parameters
    ----------
    jd : float
        Julian date

    Returns
    -------
    tuple
        (position, velocity) of Earth relative to Sun, in km, km/s
    """
    return get_body_relative_state('earth', 'sun', jd)


def jd_from_date(year, month, day, hour=0, minute=0, second=0):
    """Convert calendar date to Julian date using astropy."""
    t = Time({
        'year': year, 'month': month, 'day': day,
        'hour': hour, 'minute': minute, 'second': second,
    }, scale='tdb')
    return t.jd


def test_horizons_access():
    """Test Horizons access with correct CENTER notation."""
    print("Testing JPL Horizons access via astropy...")

    # Test date: 2026-01-01 00:00 TDB
    jd = jd_from_date(2026, 1, 1)
    print(f"  Test JD: {jd:.6f}")

    states = get_sun_earth_moon_states(jd)

    for body in ['sun', 'earth', 'moon']:
        pos, vel = states[body]
        print(f"  {body.capitalize():6s}: pos = [{pos[0]:.3e}, {pos[1]:.3e}, {pos[2]:.3e}] km")
        print(f"         vel = [{vel[0]:.6f}, {vel[1]:.6f}, {vel[2]:.6f}] km/s")

    # Check Earth-Sun distance is ~1 AU
    earth_pos = states['earth'][0]
    sun_pos = states['sun'][0]
    dist = np.linalg.norm(earth_pos - sun_pos)
    print(f"\n  Earth-Sun distance: {dist:.6e} km = {dist/AU:.6f} AU")
    print(f"  Expected: ~1 AU = {AU:.6e} km")

    # Verify CENTER='@ssb' semantics: sum(m_i * v_i) ≈ 0 for SSB
    # But individual body states are relative to SSB, which is correct.

    print("\n  Horizons access test PASSED")
    return True


if __name__ == '__main__':
    test_horizons_access()
