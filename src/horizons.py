import os
"""
JPL Horizons ephemeris data integration using astropy's astroquery.
Provides cached access to planetary positions and velocities.
"""

import numpy as np
from pathlib import Path
import json
from datetime import datetime, timedelta
from typing import Tuple, Dict, Optional
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *

try:
    from astroquery.jplhorizons import Horizons
    from astropy.time import Time
    ASTROQUERY_AVAILABLE = True
except ImportError:
    ASTROQUERY_AVAILABLE = False
    print("Warning: astroquery not available, using fallback data")


class HorizonsCache:
    """Cache for JPL Horizons ephemeris data."""

    def __init__(self, cache_dir: str = 'data'):
        """
        Initialize the cache.

        Args:
            cache_dir: Directory to store cached data
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

    def _cache_key(self, body_id: int, center: str, start: str, stop: str) -> str:
        """Generate cache filename."""
        return f"{body_id}_{center}_{start}_{stop.replace(':', '')}.json"

    def load(self, body_id: int, center: str, start: str, stop: str) -> Optional[Dict]:
        """
        Load cached ephemeris data if available.

        Args:
            body_id: JPL Horizons body ID
            center: Center body reference (e.g., '@10' for solar system barycenter)
            start: Start date/time in ISO format
            stop: Stop date/time in ISO format

        Returns:
            Dictionary with cached data or None if not found
        """
        key = self._cache_key(body_id, center, start, stop)
        cache_file = self.cache_dir / key

        if cache_file.exists():
            with open(cache_file, 'r') as f:
                return json.load(f)
        return None

    def save(self, body_id: int, center: str, start: str, stop: str, data: Dict) -> None:
        """Save ephemeris data to cache."""
        key = self._cache_key(body_id, center, start, stop)
        cache_file = self.cache_dir / key

        with open(cache_file, 'w') as f:
            json.dump(data, f, indent=2)


def get_ephemeris(body_id: int,
                   start: str,
                   stop: str,
                   center: str = '@10',
                   step: str = '1d',
                   cache_dir: str = 'data') -> np.ndarray:
    """
    Get ephemeris data from JPL Horizons with caching.

    Args:
        body_id: JPL Horizons body ID (10=Sun, 399=Earth, 301=Moon)
        start: Start date in ISO format (e.g., '2026-01-01')
        stop: Stop date in ISO format (e.g., '2026-12-31')
        center: Center body reference (IMPORTANT: use '@10' for solar system barycenter, NOT '10')
        step: Time step (e.g., '1d' for daily)
        cache_dir: Directory for cache storage

    Returns:
        Structured array with columns: time_jd, x, y, z, vx, vy, vz (all in km and km/s)
    """
    cache = HorizonsCache(cache_dir)

    # Check cache first
    cached = cache.load(body_id, center, start, stop)
    if cached is not None:
        data = np.array(cached['data'])
        print(f"Loaded {len(data)} ephemeris points from cache for body {body_id}")
        return data

    if not ASTROQUERY_AVAILABLE:
        print(f"Warning: astroquery not available, returning empty array for body {body_id}")
        return np.array([], dtype=[
            ('time_jd', 'f8'),
            ('x', 'f8'), ('y', 'f8'), ('z', 'f8'),
            ('vx', 'f8'), ('vy', 'f8'), ('vz', 'f8')
        ])

    try:
        # Query JPL Horizons
        obj = Horizons(id=body_id, location=center, epochs={'start': start, 'stop': stop, 'step': step})

        # Get vectors (position and velocity)
        vectors = obj.vectors()

        if len(vectors) == 0:
            print(f"No data returned from Horizons for body {body_id}")
            return np.array([], dtype=[
                ('time_jd', 'f8'),
                ('x', 'f8'), ('y', 'f8'), ('z', 'f8'),
                ('vx', 'f8'), ('vy', 'f8'), ('vz', 'f8')
            ])

        # Convert to numpy array
        n_points = len(vectors)
        data = np.zeros(n_points, dtype=[
            ('time_jd', 'f8'),
            ('x', 'f8'), ('y', 'f8'), ('z', 'f8'),
            ('vx', 'f8'), ('vy', 'f8'), ('vz', 'f8')
        ])

        # Fill array
        data['time_jd'] = vectors['datetime_jd'].astype('f8')
        data['x'] = vectors['x'].astype('f8')  # km
        data['y'] = vectors['y'].astype('f8')  # km
        data['z'] = vectors['z'].astype('f8')  # km
        data['vx'] = vectors['vx'].astype('f8')  # km/s
        data['vy'] = vectors['vy'].astype('f8')  # km/s
        data['vz'] = vectors['vz'].astype('f8')  # km/s

        # Cache the result
        cache.save(body_id, center, start, stop, {
            'body_id': body_id,
            'center': center,
            'start': start,
            'stop': stop,
            'data': data.tolist()
        })

        print(f"Downloaded {n_points} ephemeris points for body {body_id} from Horizons")
        return data

    except Exception as e:
        print(f"Error querying Horizons for body {body_id}: {e}")
        return np.array([], dtype=[
            ('time_jd', 'f8'),
            ('x', 'f8'), ('y', 'f8'), ('z', 'f8'),
            ('vx', 'f8'), ('vy', 'f8'), ('vz', 'f8')
        ])


def get_state_at_time(body_id: int, time_str: str, center: str = '@10') -> Tuple[np.ndarray, np.ndarray]:
    """
    Get position and velocity of a body at a specific time.

    Args:
        body_id: JPL Horizons body ID
        time_str: Time in ISO format (e.g., '2026-06-17 12:00:00')
        center: Center body reference (use '@10' for solar system barycenter)

    Returns:
        Tuple of (position, velocity) as 3-element arrays in km and km/s
    """
    if not ASTROQUERY_AVAILABLE:
        print(f"Warning: astroquery not available, returning zero for body {body_id}")
        return np.zeros(3), np.zeros(3)

    try:
        # Query for specific time
        obj = Horizons(id=body_id, location=center, epochs=time_str)
        vectors = obj.vectors()

        if len(vectors) == 0:
            raise ValueError(f"No data for body {body_id} at time {time_str}")

        pos = np.array([float(vectors['x'][0]), float(vectors['y'][0]), float(vectors['z'][0])])
        vel = np.array([float(vectors['vx'][0]), float(vectors['vy'][0]), float(vectors['vz'][0])])

        return pos, vel

    except Exception as e:
        print(f"Error getting state for body {body_id} at {time_str}: {e}")
        return np.zeros(3), np.zeros(3)


def interpolate_state(data: np.ndarray, time_jd: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Interpolate ephemeris data to get state at a specific time.

    Args:
        data: Ephemeris data array from get_ephemeris
        time_jd: Julian date

    Returns:
        Tuple of (position, velocity) or None if outside range
    """
    if len(data) == 0:
        return None

    # Find surrounding points
    times = data['time_jd']
    idx = np.searchsorted(times, time_jd)

    if idx == 0:
        # Before start of data
        pos = np.array([data[0]['x'], data[0]['y'], data[0]['z']])
        vel = np.array([data[0]['vx'], data[0]['vy'], data[0]['vz']])
        return pos, vel
    elif idx >= len(data):
        # After end of data
        pos = np.array([data[-1]['x'], data[-1]['y'], data[-1]['z']])
        vel = np.array([data[-1]['vx'], data[-1]['vy'], data[-1]['vz']])
        return pos, vel
    else:
        # Linear interpolation
        t0, t1 = times[idx-1], times[idx]
        alpha = (time_jd - t0) / (t1 - t0)

        pos = (1-alpha) * np.array([data[idx-1]['x'], data[idx-1]['y'], data[idx-1]['z']]) + \
              alpha * np.array([data[idx]['x'], data[idx]['y'], data[idx]['z']])
        vel = (1-alpha) * np.array([data[idx-1]['vx'], data[idx-1]['vy'], data[idx-1]['vz']]) + \
              alpha * np.array([data[idx]['vx'], data[idx]['vy'], data[idx]['vz']])

        return pos, vel


def get_body_position_at_date(body_name: str, date_str: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function to get body position at a specific date.

    Args:
        body_name: 'sun', 'earth', or 'moon'
        date_str: Date in format 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'

    Returns:
        Tuple of (position, velocity) in km and km/s
    """
    body_id = body_id_from_name(body_name)
    return get_state_at_time(body_id, date_str, center='@10')


def test_horizons_connection():
    """Test the Horizons connection with solar system barycenter reference."""
    print("=" * 60)
    print("JPL Horizons API Connection Test")
    print("=" * 60)

    if not ASTROQUERY_AVAILABLE:
        print("astroquery module not available. Cannot test Horizons connection.")
        return False

    test_date = '2026-01-01'

    print(f"Test date: {test_date}")
    print(f"Using CENTER='@10' (Solar System Barycenter)")
    print()

    bodies = [
        ('Sun', 10),
        ('Earth', 399),
        ('Moon', 301),
    ]

    results = []

    for name, body_id in bodies:
        try:
            pos, vel = get_state_at_time(body_id, test_date, center='@10')

            if np.all(pos == 0) and np.all(vel == 0):
                print(f"{name}: FAIL - No data returned")
                results.append(False)
                continue

            r = np.linalg.norm(pos)
            v = np.linalg.norm(vel)

            print(f"{name}:")
            print(f"  Position: ({pos[0]:.2e}, {pos[1]:.2e}, {pos[2]:.2e}) km")
            print(f"  Distance: {r:.2e} km = {r/AU:.4f} AU")
            print(f"  Velocity: ({vel[0]:.4f}, {vel[1]:.4f}, {vel[2]:.4f}) km/s")
            print(f"  Speed: {v:.4f} km/s")
            print(f"  Status: PASS ✓")
            print()

            results.append(True)

        except Exception as e:
            print(f"{name}: FAIL - {e}")
            print()
            results.append(False)

    passed = all(results)
    print("=" * 60)
    print(f"Overall status: {'PASS ✓' if passed else 'FAIL ✗'}")
    print("=" * 60)

    return passed


if __name__ == '__main__':
    test_horizons_connection()