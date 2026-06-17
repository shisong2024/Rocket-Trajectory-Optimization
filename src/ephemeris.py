import os
"""
Analytical ephemeris system as fallback when JPL Horizons API is unavailable.
Provides approximate Earth and Moon positions using Keplerian elements.
"""

import numpy as np
from datetime import datetime, timedelta
from typing import Tuple, Optional
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *


def days_since_j2000(date_str: str) -> float:
    """
    Compute days since J2000.0 (2000-01-01 12:00:00 TT).

    Args:
        date_str: Date in format 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'

    Returns:
        Days since J2000.0
    """
    # J2000 epoch
    j2000 = datetime(2000, 1, 1, 12, 0, 0)

    if ' ' in date_str:
        dt = datetime.strptime(date_str, '%Y-%m-%d %H:%M:%S')
    else:
        dt = datetime.strptime(date_str, '%Y-%m-%d')

    delta = dt - j2000
    return delta.total_seconds() / DAY_SEC


class KeplerianBody:
    """Keplerian orbital elements for a celestial body."""

    def __init__(self, name: str, a: float, e: float, i: float,
                 Omega: float, w: float, M0: float, period_days: float):
        """
        Initialize Keplerian elements.

        Args:
            name: Body name
            a: Semi-major axis (km)
            e: Eccentricity
            i: Inclination (rad)
            Omega: Longitude of ascending node (rad)
            w: Argument of periapsis (rad)
            M0: Mean anomaly at epoch (rad)
            period_days: Orbital period (days)
        """
        self.name = name
        self.a = a
        self.e = e
        self.i = i
        self.Omega = Omega
        self.w = w
        self.M0 = M0
        self.period_days = period_days
        self.n = 2 * np.pi / (period_days * DAY_SEC)  # Mean motion (rad/s)

    def compute_state(self, days_since_epoch: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute position and velocity at a given time.

        Args:
            days_since_epoch: Days since J2000.0

        Returns:
            Tuple of (position, velocity) in km and km/s
        """
        # Mean anomaly
        M = self.M0 + self.n * (days_since_epoch * DAY_SEC)

        # Solve Kepler's equation M = E - e*sin(E) for eccentric anomaly E
        E = self._solve_kepler(M, self.e)

        # True anomaly
        cos_E = np.cos(E)
        sin_E = np.sin(E)
        sqrt_e = np.sqrt((1 + self.e) / (1 - self.e))
        nu = 2 * np.arctan(sqrt_e * sin_E / (1 + cos_E))

        # Distance
        r = self.a * (1 - self.e * cos_E)

        # Position in orbital plane
        x_orb = r * np.cos(nu)
        y_orb = r * np.sin(nu)

        # Velocity in orbital plane
        h = np.sqrt(KS * self.a * (1 - self.e**2))  # Specific angular momentum
        vx_orb = -KS * np.sin(E) / (self.a * self.n * days_since_epoch + 1)
        vy_orb = KS * np.sqrt(1 - self.e**2) * np.cos(E) / (self.a * self.n * days_since_epoch + 1)

        # Better velocity calculation
        mu_eff = KS  # For heliocentric orbit
        p = self.a * (1 - self.e**2)
        v_mag = np.sqrt(mu_eff * (2/r - 1/self.a))
        # Flight path angle
        gamma = np.arctan2(self.e * np.sin(nu), 1 + self.e * np.cos(nu))
        # Velocity components (tangential + radial)
        v_radial = v_mag * np.sin(gamma)
        v_tangential = v_mag * np.cos(gamma)
        vx_orb = v_radial * np.cos(nu) - v_tangential * np.sin(nu)
        vy_orb = v_radial * np.sin(nu) + v_tangential * np.cos(nu)

        # Rotate to ecliptic coordinates
        pos, vel = self._to_ecliptic(x_orb, y_orb, 0, vx_orb, vy_orb, 0)

        return pos, vel

    def _solve_kepler(self, M: float, e: float, tol: float = 1e-12, max_iter: int = 100) -> float:
        """Solve Kepler's equation using Newton-Raphson iteration."""
        E = M if e < 0.8 else np.pi  # Initial guess
        for _ in range(max_iter):
            f = E - e * np.sin(E) - M
            df = 1 - e * np.cos(E)
            E_new = E - f / df
            if abs(E_new - E) < tol:
                return E_new
            E = E_new
        return E

    def _to_ecliptic(self, x: float, y: float, z: float,
                     vx: float, vy: float, vz: float) -> Tuple[np.ndarray, np.ndarray]:
        """Rotate from orbital plane to ecliptic coordinates."""
        cos_O = np.cos(self.Omega)
        sin_O = np.sin(self.Omega)
        cos_w = np.cos(self.w)
        sin_w = np.sin(self.w)
        cos_i = np.cos(self.i)
        sin_i = np.sin(self.i)

        # Rotation matrix elements
        rx = cos_O * cos_w - sin_O * sin_w * cos_i
        ry = -cos_O * sin_w - sin_O * cos_w * cos_i
        rz = sin_O * sin_i
        ryx = sin_O * cos_w + cos_O * sin_w * cos_i
        ryy = -sin_O * sin_w + cos_O * cos_w * cos_i
        ryz = -cos_O * sin_i
        rzx = sin_w * sin_i
        rzy = cos_w * sin_i
        rzz = cos_i

        # Rotate position
        pos_x = rx * x + ry * y + rz * z
        pos_y = ryx * x + ryy * y + ryz * z
        pos_z = rzx * x + rzy * y + rzz * z

        # Rotate velocity
        vel_x = rx * vx + ry * vy + rz * vz
        vel_y = ryx * vx + ryy * vy + ryz * vz
        vel_z = rzx * vx + rzy * vy + rzz * vz

        return np.array([pos_x, pos_y, pos_z]), np.array([vel_x, vel_y, vel_z])


# Earth Keplerian elements (approximate, J2000)
EARTH_ORBIT = KeplerianBody(
    name='Earth',
    a=1.00000261 * AU,  # Semi-major axis
    e=0.01671123,       # Eccentricity
    i=0.00005,          # Inclination (rad, ~0.003°)
    Omega=-0.00001531,  # Longitude of ascending node (rad)
    w=0.01670532,       # Argument of perihelion (rad)
    M0=1.79659384,      # Mean anomaly at J2000 (rad)
    period_days=365.25636
)

# Moon relative to Earth (simplified geocentric elements)
MOON_ORBIT_GEO = KeplerianBody(
    name='Moon',
    a=384399.0,        # Semi-major axis (km)
    e=0.0549,          # Eccentricity
    i=np.radians(5.145),  # Inclination
    Omega=np.radians(125.08),  # Longitude of ascending node
    w=np.radians(318.15),     # Argument of perihelion
    M0=np.radians(115.37),    # Mean anomaly at J2000
    period_days=27.32166
)


def get_sun_state(date_str: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get Sun state at a given date (at solar system barycenter).

    Args:
        date_str: Date in 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS' format

    Returns:
        Tuple of (position, velocity) in km and km/s (both ~[0,0,0])
    """
    # Sun is approximately at the solar system barycenter
    return np.zeros(3), np.zeros(3)


def get_earth_state(date_str: str, center: str = '@10') -> Tuple[np.ndarray, np.ndarray]:
    """
    Get Earth state at a given date.

    Args:
        date_str: Date in 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS' format
        center: Center reference ('@10' for solar system barycenter)

    Returns:
        Tuple of (position, velocity) in km and km/s
    """
    days = days_since_j2000(date_str)
    pos, vel = EARTH_ORBIT.compute_state(days)

    # For heliocentric, use directly
    if center == '@10' or center == '@sun':
        return pos, vel
    else:
        # For geocentric, return zero
        return np.zeros(3), np.zeros(3)


def get_moon_state(date_str: str, center: str = '@10') -> Tuple[np.ndarray, np.ndarray]:
    """
    Get Moon state at a given date.

    Args:
        date_str: Date in 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS' format
        center: Center reference ('@10' for solar system barycenter, '@399' for Earth-centered)

    Returns:
        Tuple of (position, velocity) in km and km/s
    """
    days = days_since_j2000(date_str)

    if center == '@399' or center == '@earth':
        # Geocentric position
        pos_geo, vel_geo = MOON_ORBIT_GEO.compute_state(days)
        return pos_geo, vel_geo
    else:
        # Heliocentric position
        # Get Earth position first
        earth_pos, earth_vel = EARTH_ORBIT.compute_state(days)
        moon_pos_geo, moon_vel_geo = MOON_ORBIT_GEO.compute_state(days)

        # Moon heliocentric = Earth heliocentric + Moon geocentric
        pos = earth_pos + moon_pos_geo
        vel = earth_vel + moon_vel_geo

        return pos, vel


def get_state(body_name: str, date_str: str, center: str = '@10') -> Tuple[np.ndarray, np.ndarray]:
    """
    Get state of a body at a given date.

    Args:
        body_name: 'sun', 'earth', or 'moon'
        date_str: Date in 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS' format
        center: Center reference ('@10' for solar system barycenter)

    Returns:
        Tuple of (position, velocity) in km and km/s
    """
    body = body_name.lower()
    if body == 'sun' or body == '10':
        return get_sun_state(date_str)
    elif body == 'earth' or body == '399':
        return get_earth_state(date_str, center)
    elif body == 'moon' or body == '301':
        return get_moon_state(date_str, center)
    else:
        raise ValueError(f"Unknown body: {body_name}")


def test_analytical_ephemeris():
    """Test the analytical ephemeris system."""
    print("=" * 60)
    print("Analytical Ephemeris Test")
    print("=" * 60)

    test_date = '2026-01-01'
    print(f"Test date: {test_date}")
    print(f"Days since J2000: {days_since_j2000(test_date):.2f}")
    print()

    bodies = [
        ('Sun', 'sun', '@10'),
        ('Earth', 'earth', '@10'),
        ('Moon', 'moon', '@10'),
        ('Moon (geo)', 'moon', '@399'),
    ]

    for name, body, center in bodies:
        pos, vel = get_state(body, test_date, center)

        r = np.linalg.norm(pos)
        v = np.linalg.norm(vel)

        print(f"{name}:")
        print(f"  Position: ({pos[0]:.2e}, {pos[1]:.2e}, {pos[2]:.2e}) km")
        print(f"  Distance: {r:.2e} km = {r/AU:.4f} AU")
        print(f"  Velocity: ({vel[0]:.4f}, {vel[1]:.4f}, {vel[2]:.4f}) km/s")
        print(f"  Speed: {v:.4f} km/s")
        print()

    # Check Earth orbital speed is close to expected
    earth_pos, earth_vel = get_earth_state(test_date)
    earth_speed = np.linalg.norm(earth_vel)
    expected_speed = V_EARTH_ORBIT
    rel_error = abs(earth_speed - expected_speed) / expected_speed

    print(f"Earth orbital speed: {earth_speed:.4f} km/s (expected: {expected_speed:.4f} km/s)")
    print(f"Relative error: {rel_error:.4f}")
    print(f"Status: {'PASS ✓' if rel_error < 0.01 else 'FAIL ✗'}")
    print()

    print("=" * 60)

    return rel_error < 0.01


if __name__ == '__main__':
    test_analytical_ephemeris()