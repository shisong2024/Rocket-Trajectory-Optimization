"""
Orbital Mechanics Package for Lunar Gravity Assist Mission.

This package implements:
- Patched conic method for solar transfer orbits
- N-body numerical integration (Velocity-Verlet)
- Lunar gravity assist (analytical and numerical)
- JPL Horizons ephemeris integration
- Mission trajectory optimization
"""

__version__ = "1.0.0"
__author__ = "AI4Math Student"

from .constants import *
from .conic import PatchedConic
from .nbody import NBodyIntegrator, Body
from .ephemeris import get_state
from .lunar_assist import LunarGravityAssist
from .orbit_solver import MissionSolver
from .optimizer import MissionOptimizer
from .analysis import SensitivityAnalysis, ConvergenceAnalysis
from .visualization import OrbitVisualizer
from .utils import (
    orbital_elements_from_state,
    state_from_orbital_elements,
    lambert_solver,
    keppler_equation_solver,
    propagate_orbit,
)

__all__ = [
    # Constants
    'G', 'KS', 'KE', 'KM', 'AU', 'R1', 'R_SUN', 'R_EARTH', 'R_MOON',
    'SOI_MOON', 'V_ESCAPE_EARTH', 'V_EARTH_ORBIT', 'DAY_SEC', 'T_EARTH',

    # Core classes
    'PatchedConic',
    'NBodyIntegrator',
    'Body',
    'LunarGravityAssist',
    'MissionSolver',
    'MissionOptimizer',
    'SensitivityAnalysis',
    'ConvergenceAnalysis',
    'OrbitVisualizer',

    # Functions
    'get_state',
    'orbital_elements_from_state',
    'state_from_orbital_elements',
    'lambert_solver',
    'keppler_equation_solver',
    'propagate_orbit',
]