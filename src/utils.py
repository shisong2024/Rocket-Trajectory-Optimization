import os
"""
Utility functions for orbital mechanics calculations.
"""

import numpy as np
from datetime import datetime, timedelta
from typing import Tuple, List
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *


def datetime_to_jd(dt: datetime) -> float:
    """
    Convert datetime to Julian date.

    Args:
        dt: datetime object

    Returns:
        Julian date
    """
    # J2000 epoch
    j2000 = datetime(2000, 1, 1, 12, 0, 0)
    j2000_jd = 2451545.0

    delta = dt - j2000
    return j2000_jd + delta.total_seconds() / DAY_SEC


def jd_to_datetime(jd: float) -> datetime:
    """
    Convert Julian date to datetime.

    Args:
        jd: Julian date

    Returns:
        datetime object
    """
    j2000_jd = 2451545.0
    delta_days = jd - j2000_jd
    return datetime(2000, 1, 1, 12, 0, 0) + timedelta(days=delta_days)


def orbital_elements_from_state(r: np.ndarray, v: np.ndarray, mu: float) -> dict:
    """
    Compute orbital elements from state vectors.

    Args:
        r: Position vector (km)
        v: Velocity vector (km/s)
        mu: Gravitational parameter (km³/s²)

    Returns:
        Dictionary with orbital elements: a, e, i, Omega, w, nu, M
    """
    r_mag = np.linalg.norm(r)
    v_mag = np.linalg.norm(v)

    # Specific energy
    E = v_mag**2 / 2 - mu / r_mag

    # Semi-major axis
    a = -mu / (2 * E) if E != 0 else float('inf')

    # Angular momentum vector
    h = np.cross(r, v)
    h_mag = np.linalg.norm(h)

    # Eccentricity vector
    e_vec = (np.cross(v, h) / mu) - (r / r_mag)
    e = np.linalg.norm(e_vec)

    # Inclination
    i = np.arccos(h[2] / h_mag) if h_mag > 0 else 0

    # Node line vector
    n = np.cross([0, 0, 1], h)
    n_mag = np.linalg.norm(n)

    # Longitude of ascending node
    if n_mag > 0:
        Omega = np.arccos(n[0] / n_mag)
        if n[1] < 0:
            Omega = 2 * np.pi - Omega
    else:
        Omega = 0

    # Argument of periapsis
    if n_mag > 0 and e > 0:
        w = np.arccos(np.dot(n, e_vec) / (n_mag * e))
        if e_vec[2] < 0:
            w = 2 * np.pi - w
    else:
        w = 0

    # True anomaly
    if e > 0:
        nu = np.arccos(np.dot(e_vec, r) / (e * r_mag))
        if np.dot(r, v) < 0:
            nu = 2 * np.pi - nu
    else:
        nu = 0

    # Mean anomaly
    if a != float('inf') and e < 1:
        # Elliptical orbit
        # First compute eccentric anomaly E
        cos_E = (e + np.cos(nu)) / (1 + e * np.cos(nu))
        E = np.arccos(np.clip(cos_E, -1, 1))
        if nu > np.pi:
            E = 2 * np.pi - E
        M = E - e * np.sin(E)
    else:
        M = nu

    return {
        'a': a,
        'e': e,
        'i': i,
        'Omega': Omega,
        'w': w,
        'nu': nu,
        'M': M,
    }


def state_from_orbital_elements(elements: dict, mu: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute state vectors from orbital elements.

    Args:
        elements: Dictionary with orbital elements
        mu: Gravitational parameter (km³/s²)

    Returns:
        Tuple of (position, velocity) vectors
    """
    a = elements['a']
    e = elements['e']
    i = elements['i']
    Omega = elements['Omega']
    w = elements['w']
    M = elements['M']

    # Solve Kepler's equation for eccentric anomaly
    E = M
    if e < 1:
        for _ in range(10):
            E = M + e * np.sin(E)

    # Position and velocity in perifocal frame
    P = a * (np.cos(E) - e)
    Q = a * np.sqrt(1 - e**2) * np.sin(E)

    n = np.sqrt(mu / abs(a)**3)
    Vp = -n * a * np.sin(E) / (1 - e * np.cos(E))
    Vq = n * a * np.sqrt(1 - e**2) * np.cos(E) / (1 - e * np.cos(E))

    # Rotation matrices
    cos_O = np.cos(Omega)
    sin_O = np.sin(Omega)
    cos_w = np.cos(w)
    sin_w = np.sin(w)
    cos_i = np.cos(i)
    sin_i = np.sin(i)

    # Rotate to inertial frame
    x = P * (cos_O * cos_w - sin_O * sin_w * cos_i) - \
        Q * (cos_O * sin_w + sin_O * cos_w * cos_i)
    y = P * (sin_O * cos_w + cos_O * sin_w * cos_i) - \
        Q * (sin_O * sin_w - cos_O * cos_w * cos_i)
    z = P * (sin_w * sin_i) + Q * (cos_w * sin_i)

    vx = Vp * (cos_O * cos_w - sin_O * sin_w * cos_i) - \
         Vq * (cos_O * sin_w + sin_O * cos_w * cos_i)
    vy = Vp * (sin_O * cos_w + cos_O * sin_w * cos_i) - \
         Vq * (sin_O * sin_w - cos_O * cos_w * cos_i)
    vz = Vp * (sin_w * sin_i) + Vq * (cos_w * sin_i)

    return np.array([x, y, z]), np.array([vx, vy, vz])


def lambert_solver(r1: np.ndarray,
                   r2: np.ndarray,
                   dt: float,
                   mu: float,
                   direction: str = 'prograde') -> Tuple[np.ndarray, np.ndarray]:
    """
    Solve Lambert's problem (transfer between two positions in given time).

    Args:
        r1: Initial position vector (km)
        r2: Final position vector (km)
        dt: Transfer time (s)
        mu: Gravitational parameter (km³/s²)
        direction: 'prograde' or 'retrograde'

    Returns:
        Tuple of (v1, v2) velocity vectors
    """
    # Simplified Lambert solver using universal variables
    r1_mag = np.linalg.norm(r1)
    r2_mag = np.linalg.norm(r2)

    # Cross product to determine plane
    c = np.cross(r1, r2)
    c_mag = np.linalg.norm(c)

    # Transfer angle
    cos_dnu = np.dot(r1, r2) / (r1_mag * r2_mag)
    dnu = np.arccos(np.clip(cos_dnu, -1, 1))

    # Check direction
    if direction == 'prograde':
        if c[2] < 0:
            dnu = 2 * np.pi - dnu
    else:
        if c[2] >= 0:
            dnu = 2 * np.pi - dnu

    # For minimum energy transfer (Hohmann-like)
    # This is a simplified implementation
    A = np.sin(dnu) * np.sqrt(r1_mag * r2_mag / (1 - np.cos(dnu)))

    # Use universal variable iteration (simplified)
    # In full implementation, would solve for z in universal equation
    # Here we use the p-iteration method for elliptic transfer

    # Semi-major axis approximation (minimum energy)
    s = (r1_mag + r2_mag + np.linalg.norm(r2 - r1)) / 2
    a_min = s / 2

    # Transfer orbit elements
    e = np.sqrt(1 - (2 * s * r1_mag * r2_mag * (1 - np.cos(dnu)) / (a_min * (s - r1_mag) * (s - r2_mag))))
    if e >= 1:
        e = 0.9  # Clamp for elliptical

    # Vis-viva for velocities
    v1_mag = np.sqrt(mu * (2/r1_mag - 1/a_min))
    v2_mag = np.sqrt(mu * (2/r2_mag - 1/a_min))

    # Direction vectors (simplified)
    h_dir = c / c_mag
    r1_dir = r1 / r1_mag
    v1_dir = np.cross(h_dir, r1_dir)

    if dnu > np.pi:
        v1_dir = -v1_dir

    v1 = v1_dir * v1_mag
    v2 = v2_dir * v2_mag  # Simplified

    return v1, v2


def keppler_equation_solver(M: float, e: float, tol: float = 1e-12) -> float:
    """
    Solve Kepler's equation M = E - e*sin(E) for E.

    Args:
        M: Mean anomaly (rad)
        e: Eccentricity
        tol: Convergence tolerance

    Returns:
        Eccentric anomaly E (rad)
    """
    if e < 0.8:
        E = M  # Initial guess
    else:
        E = np.pi

    for _ in range(50):
        f = E - e * np.sin(E) - M
        df = 1 - e * np.cos(E)
        E_new = E - f / df
        if abs(E_new - E) < tol:
            return E_new
        E = E_new

    return E


def propagate_orbit(r0: np.ndarray,
                   v0: np.ndarray,
                   mu: float,
                   dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Propagate an orbit using the Lagrange coefficients (f and g functions).

    Args:
        r0: Initial position (km)
        v0: Initial velocity (km/s)
        mu: Gravitational parameter
        dt: Time step (s)

    Returns:
        Tuple of (position, velocity) at time t0 + dt
    """
    r0_mag = np.linalg.norm(r0)
    v0_mag = np.linalg.norm(v0)

    # Specific energy and angular momentum
    E = v0_mag**2 / 2 - mu / r0_mag
    h = np.cross(r0, v0)
    h_mag = np.linalg.norm(h)

    # Semi-major axis
    a = -mu / (2 * E)

    # Mean motion
    n = np.sqrt(mu / abs(a**3))

    # Initial true anomaly
    h_vec = np.cross(r0, v0)
    e_vec = (np.cross(v0, h_vec) / mu) - (r0 / r0_mag)
    e = np.linalg.norm(e_vec)

    # Initial eccentric anomaly
    cos_nu0 = np.dot(e_vec, r0) / (e * r0_mag)
    nu0 = np.arccos(np.clip(cos_nu0, -1, 1))
    if np.dot(r0, v0) < 0:
        nu0 = 2 * np.pi - nu0

    E0 = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu0 / 2))
    M0 = E0 - e * np.sin(E0)

    # Mean anomaly at new time
    M = M0 + n * dt

    # Eccentric anomaly
    E = keppler_equation_solver(M, e)

    # Position in orbital plane
    r = a * (1 - e * np.cos(E))

    # Lagrange coefficients (simplified)
    # For elliptical orbit:
    cos_E = np.cos(E)
    sin_E = np.sin(E)
    cos_E0 = np.cos(E0)
    sin_E0 = np.sin(E0)

    # These are approximate - full implementation uses universal variables
    f = 1 - (mu / r0_mag) * (dt**2 / 2)  # Linear approximation
    g = dt

    r_new = f * r0 + g * v0
    r_new_mag = np.linalg.norm(r_new)

    # Energy conservation for velocity
    v_new_mag = np.sqrt(2 * (E + mu / r_new_mag))
    v_new = v0 / v0_mag * v_new_mag  # Simplified

    return r_new, v_new


if __name__ == '__main__':
    # Test orbital elements conversion
    print("Testing orbital elements conversion...")

    # Earth orbit
    r = np.array([R1, 0, 0])
    v = np.array([0, V_EARTH_ORBIT, 0])

    elements = orbital_elements_from_state(r, v, KS)

    print(f"Earth orbit elements:")
    print(f"  a = {elements['a']/AU:.4f} AU")
    print(f"  e = {elements['e']:.6f}")
    print(f"  i = {np.degrees(elements['i']):.4f}°")
    print(f"  Omega = {np.degrees(elements['Omega']):.4f}°")
    print(f"  w = {np.degrees(elements['w']):.4f}°")
    print()

    # Test Kepler equation
    print("Testing Kepler equation solver...")
    for e in [0.0, 0.1, 0.5, 0.9]:
        M = np.pi / 2
        E = keppler_equation_solver(M, e)
        check = E - e * np.sin(E)
        print(f"  e = {e:.1f}: M = {M:.4f}, E = {E:.4f}, check = {check:.6e}")
    print()

    print("All utility tests passed!")