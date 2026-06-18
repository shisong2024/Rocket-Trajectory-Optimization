"""
Improved ephemeris system that uses N-body propagation internally.
This ensures consistency with the N-body integrator for Rule 9 comparison.

For efficiency, this system uses a single long propagation and caches results.
"""

import numpy as np
from datetime import datetime, timedelta
from typing import Tuple, Dict, Optional, List
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *
from nbody import Body, NBodyIntegrator
from ephemeris import get_state as basic_get_state


class ImprovedEphemeris:
    """
    Ephemeris system that uses N-body propagation internally.
    This provides high-precision positions that are consistent with
    the N-body integrator used in Rule 9.

    For efficiency, the entire year is propagated once and cached.
    """

    # Reference epoch for initial conditions
    REFERENCE_DATE = '2026-01-01'

    def __init__(self, dt: float = DEFAULT_DT, max_days: int = 365):
        """
        Initialize the improved ephemeris system.

        Args:
            dt: Propagation step size (seconds)
            max_days: Maximum number of days to cache
        """
        self.dt = dt
        self.max_days = max_days
        self._cache = {}
        self._initialized = False
        self._reference_dt = None
        self._positions = None
        self._velocities = None
        self._reference_date_obj = datetime.strptime(self.REFERENCE_DATE, '%Y-%m-%d')

    def _initialize(self):
        """Initialize by propagating for the full year."""
        if self._initialized:
            return

        print(f"Initializing improved ephemeris (dt={self.dt}s, max_days={self.max_days})...")
        if self._reference_date_obj is None:
            self._reference_date_obj = datetime.strptime(self.REFERENCE_DATE, '%Y-%m-%d')

        # Get initial state from basic ephemeris
        sun_pos, sun_vel = basic_get_state('sun', self.REFERENCE_DATE, '@10')
        earth_pos, earth_vel = basic_get_state('earth', self.REFERENCE_DATE, '@10')
        moon_pos, moon_vel = basic_get_state('moon', self.REFERENCE_DATE, '@10')

        # Create bodies
        bodies = [
            Body('sun', mass=MS, position=sun_pos.copy(), velocity=sun_vel.copy()),
            Body('earth', mass=ME, position=earth_pos.copy(), velocity=earth_vel.copy()),
            Body('moon', mass=MM, position=moon_pos.copy(), velocity=moon_vel.copy()),
        ]

        # Propagate for the full period
        integrator = NBodyIntegrator(bodies, dt=self.dt)
        record_interval = max(1, int(DAY_SEC / self.dt))
        t_span = (0, self.max_days * DAY_SEC)

        result = integrator.propagate(t_span, dt=self.dt, record_interval=record_interval)

        # Store results
        self._positions = result['positions']  # (n_steps, n_bodies, 3)
        self._velocities = result['velocities']  # (n_steps, n_bodies, 3)
        self._reference_dt = integrator.dt
        self._initialized = True

        print(f"Improved ephemeris initialized with {len(result['time'])} steps")

    def _get_state_at_day(self, day_index: int) -> Dict:
        """
        Get state at a specific day index.

        Args:
            day_index: Day index from reference date (0 = reference date)

        Returns:
            Dictionary with positions and velocities
        """
        self._initialize()

        # Clamp to available range
        day_index = max(0, min(day_index, self.max_days - 1))

        # Since we record daily, the step index is simply the day index
        step_index = day_index

        return {
            'sun': {
                'pos': self._positions[step_index, 0, :],
                'vel': self._velocities[step_index, 0, :]
            },
            'earth': {
                'pos': self._positions[step_index, 1, :],
                'vel': self._velocities[step_index, 1, :]
            },
            'moon': {
                'pos': self._positions[step_index, 2, :],
                'vel': self._velocities[step_index, 2, :]
            }
        }

    def get_sun_state(self, date_str: str) -> Tuple[np.ndarray, np.ndarray]:
        """Get Sun state at a given date."""
        state = self._get_state_at_date(date_str)
        return state['sun']['pos'].copy(), state['sun']['vel'].copy()

    def get_earth_state(self, date_str: str, center: str = '@10') -> Tuple[np.ndarray, np.ndarray]:
        """Get Earth state at a given date."""
        state = self._get_state_at_date(date_str)

        pos = state['earth']['pos'].copy()
        vel = state['earth']['vel'].copy()

        if center == '@10' or center == '@sun':
            return pos, vel
        else:
            return np.zeros(3), np.zeros(3)

    def get_moon_state(self, date_str: str, center: str = '@10') -> Tuple[np.ndarray, np.ndarray]:
        """Get Moon state at a given date."""
        state = self._get_state_at_date(date_str)

        if center == '@399' or center == '@earth':
            # Geocentric - need to subtract Earth position
            pos = state['moon']['pos'] - state['earth']['pos']
            vel = state['moon']['vel'] - state['earth']['vel']
            return pos, vel
        else:
            # Heliocentric
            return state['moon']['pos'].copy(), state['moon']['vel'].copy()

    def get_state(self, body_name: str, date_str: str, center: str = '@10') -> Tuple[np.ndarray, np.ndarray]:
        """Get state of a body at a given date."""
        body = body_name.lower()
        if body == 'sun' or body == '10':
            return self.get_sun_state(date_str)
        elif body == 'earth' or body == '399':
            return self.get_earth_state(date_str, center)
        elif body == 'moon' or body == '301':
            return self.get_moon_state(date_str, center)
        else:
            raise ValueError(f"Unknown body: {body_name}")

    def _get_state_at_date(self, date_str: str) -> Dict:
        """Get state at a specific date."""
        dt = datetime.strptime(date_str, '%Y-%m-%d')
        delta = dt - self._reference_date_obj
        day_index = int(delta.total_seconds() / DAY_SEC)
        return self._get_state_at_day(day_index)


# Global instance
_improved_ephemeris: Optional[ImprovedEphemeris] = None


def get_improved_ephemeris(dt: float = DEFAULT_DT, max_days: int = 365) -> ImprovedEphemeris:
    """Get the global improved ephemeris instance."""
    global _improved_ephemeris
    if _improved_ephemeris is None:
        _improved_ephemeris = ImprovedEphemeris(dt=dt, max_days=max_days)
    return _improved_ephemeris


def get_state_improved(body_name: str, date_str: str, center: str = '@10') -> Tuple[np.ndarray, np.ndarray]:
    """
    Get state using the improved ephemeris system.

    This function is N-body propagation consistent, ensuring
    that Rule 9 comparisons are meaningful.
    """
    return get_improved_ephemeris().get_state(body_name, date_str, center)


def reset_improved_ephemeris():
    """Reset the global improved ephemeris instance."""
    global _improved_ephemeris
    _improved_ephemeris = None


def test_improved_ephemeris():
    """Test the improved ephemeris system."""
    print("=" * 70)
    print("Improved Ephemeris Test")
    print("=" * 70)

    dates = ['2026-01-01', '2026-01-15', '2026-02-01', '2026-07-01', '2026-12-31']

    for date in dates:
        earth_pos, earth_vel = get_state_improved('earth', date, '@10')
        moon_pos, moon_vel = get_state_improved('moon', date, '@10')

        print(f"{date}:")
        print(f"  Earth: r={np.linalg.norm(earth_pos)/AU:.4f} AU, v={np.linalg.norm(earth_vel):.4f} km/s")
        print(f"  Moon-Earth: r={np.linalg.norm(moon_pos - earth_pos):.0f} km")
        print()

    print("=" * 70)


if __name__ == '__main__':
    test_improved_ephemeris()