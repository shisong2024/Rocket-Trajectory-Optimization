#!/usr/bin/env python3
"""
Utility functions and physical constants for the rocket trajectory project.

Based on Qian Xuesen's "Introduction to Interplanetary Navigation" (2008),
Chapters 5-6: Patched Conic Method.

All units: km, s (SI-compatible), J2000 ecliptic reference frame.
"""

import numpy as np

# --- Physical Constants ---

# Gravitational constant (km^3 / kg / s^2)
G = 6.67430e-20

# Solar mass (kg)
M_SUN = 1.98847e30

# Earth mass (kg)
M_EARTH = 5.97219e24

# Moon mass (kg)
M_MOON = 7.342e22

# Sun gravitational parameter (km^3 / s^2)
MU_SUN = G * M_SUN  # ~1.3271244e11

# Earth gravitational parameter
MU_EARTH = G * M_EARTH  # ~3.986e5

# Moon gravitational parameter
MU_MOON = G * M_MOON  # ~4.905e3

# --- Astronomical Distances (km) ---

# 1 AU in km
AU = 1.495978707e8

# Earth mean orbital radius from Sun (km) - 1 AU
R1 = AU

# Sun radius (km)
R_SUN = 6.96e5

# Earth radius (km)
R_EARTH = 6371.0

# Moon radius (km)
R_MOON = 1737.4

# Moon sphere of influence radius (km)
R_SOI_MOON = 6.6e4

# Earth sphere of influence radius (km) - approximately
R_SOI_EARTH = 9.25e5

# --- Orbital Parameters ---

# Earth orbital speed (km/s) - from Qian.tex Eq.(6.6)
V_EARTH = 29.80

# Earth escape velocity from surface (km/s)
V2 = 11.18

# Earth orbital period (days)
DAY_SEC = 86400.0
YEAR_SEC = 365.25 * DAY_SEC
T_EARTH_DAYS = 365.25
T_EARTH_SEC = YEAR_SEC

# Moon orbital inclination to ecliptic (deg)
MOON_INCLINATION = 5.1

# --- Derived Parameters ---

# Re-derive K_s from v_e^2 * r1 for consistency
K_S = V_EARTH**2 * R1

# Earth orbital angular velocity (rad/s)
OMEGA_EARTH = 2.0 * np.pi / T_EARTH_SEC

# --- Speed of light for GR corrections (km/s) ---
C_LIGHT = 2.99792458e5


def compute_conic_parameters(r_p, r_1=R1, k_s=K_S):
    """
    Compute the heliocentric elliptical transfer orbit parameters.

    This implements Steps 1-6 from the Qian.tex framework.

    Parameters
    ----------
    r_p : float
        Perihelion distance (km). Must satisfy R_SUN < r_p < r_1.
    r_1 : float
        Earth orbital radius = aphelion distance (km). Default 1 AU.
    k_s : float
        Solar gravitational parameter (km^3/s^2).

    Returns
    -------
    dict
        Dictionary containing all orbital parameters:
        - a: semi-major axis (km)
        - e: eccentricity
        - p: semi-latus rectum (km)
        - v1: heliocentric speed at departure/return (km/s)
        - delta_v: heliocentric velocity increment (km/s)
        - v_launch: surface launch speed (km/s)
        - T: orbital period (s)
        - T_days: orbital period (days)
        - half_period_days: half-period flight time (days)
        - v_p: perihelion speed (km/s)
        - v_inf_return: hyperbolic excess speed at Earth return (km/s)
        - v_reentry: atmospheric re-entry speed (km/s)
    """
    # Step 3: Orbital parameters
    a = (r_1 + r_p) / 2.0          # semi-major axis
    e = (r_1 - r_p) / (r_1 + r_p)  # eccentricity
    p = 2.0 * r_1 * r_p / (r_1 + r_p)  # semi-latus rectum

    # Step 4: Heliocentric speeds
    v_e = np.sqrt(k_s / r_1)          # Earth circular orbital speed
    v1 = v_e * np.sqrt(2.0 * r_p / (r_1 + r_p))  # speed at departure/return
    delta_v = v1 - v_e                 # heliocentric velocity increment
    v_p = np.sqrt(k_s / a) * np.sqrt((1 + e) / (1 - e))  # perihelion speed

    # Step 5: Surface launch speed
    v_launch = np.sqrt(V2**2 + delta_v**2)

    # Step 6: Orbital period and flight time
    T = 2.0 * np.pi * np.sqrt(a**3 / k_s)  # orbital period (s)
    T_days = T / 86400.0
    half_period_days = T_days / 2.0

    # Step 8: Return speeds
    v_inf_return = abs(delta_v)  # hyperbolic excess at Earth return
    v_reentry = np.sqrt(V2**2 + v_inf_return**2)

    return {
        'a': a,
        'e': e,
        'p': p,
        'v1': v1,
        'delta_v': delta_v,
        'v_launch': v_launch,
        'T': T,
        'T_days': T_days,
        'half_period_days': half_period_days,
        'v_p': v_p,
        'v_inf_return': v_inf_return,
        'v_reentry': v_reentry,
        'v_e': v_e,
    }


def true_anomaly_from_radius(r, a, e):
    """Compute true anomaly from radius for elliptical orbit.

    r = a*(1-e^2) / (1 + e*cos(theta))
    => cos(theta) = (a*(1-e^2)/r - 1) / e
    """
    p = a * (1 - e**2)
    cos_theta = (p / r - 1.0) / e
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.arccos(cos_theta)


def kepler_equation(E, M, e):
    """Kepler's equation: M = E - e*sin(E). Returns residual."""
    return E - e * np.sin(E) - M


def solve_kepler(M, e, tol=1e-12):
    """Solve Kepler's equation for eccentric anomaly E using Newton-Raphson."""
    E = M  # initial guess
    for _ in range(50):
        dE = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        E -= dE
        if abs(dE) < tol:
            break
    return E


def eccentric_to_true_anomaly(E, e):
    """Convert eccentric anomaly E to true anomaly theta."""
    tan_half_theta = np.sqrt((1 + e) / (1 - e)) * np.tan(E / 2.0)
    return 2.0 * np.arctan(tan_half_theta)


def true_to_eccentric_anomaly(theta, e):
    """Convert true anomaly theta to eccentric anomaly E."""
    tan_half_E = np.sqrt((1 - e) / (1 + e)) * np.tan(theta / 2.0)
    return 2.0 * np.arctan(tan_half_E)


def time_from_periapsis(theta, a, k_s, e):
    """Compute time since periapsis passage for given true anomaly."""
    E = true_to_eccentric_anomaly(theta, e)
    M = E - e * np.sin(E)
    T = 2.0 * np.pi * np.sqrt(a**3 / k_s)
    return M * T / (2.0 * np.pi)


def rotation_matrix_2d(angle):
    """2D rotation matrix."""
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([[c, -s], [s, c]])


def rotation_matrix_3d_z(angle):
    """3D rotation matrix about z-axis."""
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def cartesian_to_polar(pos, vel):
    """Convert 2D Cartesian state to orbital elements (simplified, coplanar)."""
    x, y = pos
    vx, vy = vel
    r = np.sqrt(x**2 + y**2)
    # angular momentum (scalar for 2D)
    h = x * vy - y * vx
    # radial velocity
    v_r = (x * vx + y * vy) / r
    return r, h, v_r


def orbital_energy(pos, vel, mu):
    """Compute specific orbital energy."""
    r = np.linalg.norm(pos)
    v_sq = np.dot(vel, vel)
    return v_sq / 2.0 - mu / r


def orbital_angular_momentum(pos, vel):
    """Compute specific angular momentum vector."""
    return np.cross(pos, vel)


def rotate_vector_2d(vec, angle):
    """Rotate a 2D vector by given angle (radians)."""
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]])


def julian_date(year, month, day, hour=0, minute=0, second=0):
    """Compute Julian Date for given calendar date.

    Valid for years 1901-2099.
    """
    if month <= 2:
        year -= 1
        month += 12
    A = int(year / 100)
    B = 2 - A + int(A / 4)
    jd = (int(365.25 * (year + 4716))
          + int(30.6001 * (month + 1))
          + day + B - 1524.5
          + hour / 24.0 + minute / 1440.0 + second / 86400.0)
    return jd


def jd_to_j2000(jd):
    """Convert Julian Date to days since J2000.0 epoch (JD 2451545.0)."""
    return jd - 2451545.0
