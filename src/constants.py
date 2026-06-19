"""
Physical constants and conversion factors for orbital mechanics.
Based on standard solar system values and 钱学森《星际航行概论》.
"""

import numpy as np


# Gravitational constant
G = 6.67430e-20  # km³/(kg·s²)

# Solar system masses
MS = 1.9885e30   # kg (Solar mass)
ME = 5.972e24    # kg (Earth mass)
MM = 7.342e22    # kg (Moon mass)

# Gravitational parameters (μ = GM)
KS = G * MS      # km³/s² (Solar gravitational parameter)
KE = G * ME      # km³/s² (Earth gravitational parameter)
KM = G * MM      # km³/s² (Moon gravitational parameter)

# Distance constants
AU = 1.495978707e8  # km (Astronomical Unit)
R1 = AU            # km (Earth orbital radius, approx 1 AU)
R_SUN = 6.96e5     # km (Solar radius)
R_EARTH = 6371.0   # km (Earth radius)
R_MOON = 1737.4    # km (Moon radius)

# Sphere of influence (SOI) radii
SOI_EARTH = 9.24e5   # km (Earth SOI)
SOI_MOON = 66100     # km (Moon SOI, approx)

# Velocity constants
V_ESCAPE_EARTH = 11.18  # km/s (Earth escape velocity from surface)
V_THIRD_UNIVERSE = 16.63  # km/s (Solar system escape velocity from Earth)
C = 299792.458  # km/s (Speed of light for relativistic corrections)

# Orbital velocities (circular approximation)
V_EARTH_ORBIT = np.sqrt(KS / R1)  # km/s ≈ 29.78 km/s
V_MOON_ORBIT = 1.022  # km/s (Moon average orbital speed around Earth)

# Time conversions
DAY_SEC = 86400.0  # s (seconds in a day)
YEAR_SEC = 365.25 * DAY_SEC  # s (seconds in a year)

# Earth orbital period (Kepler's third law)
T_EARTH = 2 * np.pi * np.sqrt(R1**3 / KS)  # s ≈ 365.25 days

# Orbital inclinations (for 3D extension)
MOON_INCLINATION = np.radians(5.145)  # rad (Moon orbital inclination relative to ecliptic)
EARTH_INCLINATION = 0.0  # rad (Earth orbit on ecliptic plane by definition)

# Safety constraints
MIN_R_M = R_MOON + 100  # km (Minimum safe distance from Moon surface)
MIN_R_P = R_SUN         # km (Minimum safe distance from Sun surface)
MAX_FLIGHT_TIME = 2 * YEAR_SEC  # s (Maximum allowed flight time)
MAX_REENTRY_V = 15.0    # km/s (Maximum allowed reentry velocity)

# Integration settings
DEFAULT_DT = 3600.0     # s (Default integration step size)
FINE_DT = 60.0          # s (Fine integration step size for events)

# Energy conservation tolerance
ENERGY_TOL = 1e-6       # Relative energy drift tolerance

# JPL Horizons body IDs
BODY_ID = {
    'sun': 10,
    'moon': 301,
    'earth': 399,
    'ssb': 0,    # Solar system barycenter
}

# Colors for visualization
COLORS = {
    'sun': '#FFA500',
    'earth': '#4169E1',
    'moon': '#C0C0C0',
    'rocket': '#FF0000',
    'orbit': '#1E90FF',
}


def mu_from_body(body: str) -> float:
    """Return gravitational parameter for a body."""
    mapping = {
        'sun': KS,
        'earth': KE,
        'moon': KM,
        'ssb': KS,  # Approximate: solar system barycenter ~ sun for our purposes
    }
    return mapping.get(body.lower(), 0.0)


def body_id_from_name(name: str) -> int:
    """Return JPL Horizons body ID from common name."""
    return BODY_ID.get(name.lower(), 0)


def km_to_au(km: float) -> float:
    """Convert km to AU."""
    return km / AU


def au_to_km(au: float) -> float:
    """Convert AU to km."""
    return au * AU


def days_to_sec(days: float) -> float:
    """Convert days to seconds."""
    return days * DAY_SEC


def sec_to_days(sec: float) -> float:
    """Convert seconds to days."""
    return sec / DAY_SEC