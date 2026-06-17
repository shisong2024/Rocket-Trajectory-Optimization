import os
"""
Patched conic method implementation based on 钱学森《星际航行概论》Chapter 5-6.

This module implements the analytical approach for calculating:
- Elliptical transfer orbit elements
- Heliocentric velocity requirements
- Ground launch velocity
- Flight time calculations
"""

import numpy as np
from typing import Tuple, Dict
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *


class PatchedConic:
    """Implementation of patched conic method for solar transfer orbit."""

    def __init__(self, r_p: float, r_1: float = R1, K_s: float = KS):
        """
        Initialize the patched conic solver.

        Args:
            r_p: Perihelion distance (km)
            r_1: Earth orbital radius, default 1 AU (km)
            K_s: Solar gravitational parameter (km³/s²)
        """
        self.r_p = r_p
        self.r_1 = r_1
        self.K_s = K_s

        # Validate constraints
        if r_p <= R_SUN:
            raise ValueError(f"Perihelion {r_p:.0f} km ≤ solar radius {R_SUN:.0f} km")
        if r_p >= r_1:
            raise ValueError(f"Perihelion {r_p:.0f} km must be < Earth orbit {r_1:.0f} km")

    def compute_orbit_elements(self) -> Dict[str, float]:
        """
        Compute elliptical transfer orbit elements.
        Following Qian.tex equations (3)-(5).

        Returns:
            Dictionary containing:
                a: Semi-major axis (km)
                e: Eccentricity
                p: Semi-latus rectum (km)
                T: Orbital period (s)
        """
        r_a = self.r_1

        # Semi-major axis: a = (r_a + r_p) / 2
        a = (r_a + self.r_p) / 2

        # Eccentricity: e = (r_a - r_p) / (r_a + r_p)
        e = (r_a - self.r_p) / (r_a + self.r_p)

        # Semi-latus rectum: p = 2*r_a*r_p / (r_a + r_p)
        p = 2 * r_a * self.r_p / (r_a + self.r_p)

        # Orbital period: T = 2π * sqrt(a³ / K_s)
        T = 2 * np.pi * np.sqrt(a**3 / self.K_s)

        return {
            'a': a,
            'e': e,
            'p': p,
            'T': T
        }

    def heliocentric_velocity(self) -> Dict[str, float]:
        """
        Compute heliocentric velocity at Earth's orbit.
        Following Qian.tex equation (7).

        Returns:
            Dictionary containing:
                v1: Heliocentric velocity at r=r1 (km/s)
                v_e: Earth's circular orbital velocity (km/s)
                delta_v: Velocity increment needed (km/s, negative = decelerate)
        """
        # Earth's circular orbital velocity: v_e = sqrt(K_s / r_1)
        v_e = np.sqrt(self.K_s / self.r_1)

        elements = self.compute_orbit_elements()

        # Velocity at aphelion (r=r1) using vis-viva equation
        # v_a = sqrt(K_s * (2/r_a - 1/a))
        # Simplified: v1 = v_e * sqrt(2*r_p / (r_1 + r_p))
        v1 = v_e * np.sqrt(2 * self.r_p / (self.r_1 + self.r_p))

        # Velocity increment: delta_v = v1 - v_e
        delta_v = v1 - v_e

        return {
            'v1': v1,
            'v_e': v_e,
            'delta_v': delta_v
        }

    def launch_velocity(self, v_escape: float = V_ESCAPE_EARTH) -> float:
        """
        Compute required launch velocity from Earth's surface.
        Following Qian.tex equation (8).

        Args:
            v_escape: Earth escape velocity from surface (km/s)

        Returns:
            v_launch: Required launch velocity (km/s)
        """
        vel = self.heliocentric_velocity()

        # v_launch = sqrt(v_escape² + |delta_v|²)
        v_launch = np.sqrt(v_escape**2 + np.abs(vel['delta_v'])**2)

        return v_launch

    def flight_time(self, theta_start: float = np.pi) -> Tuple[float, float]:
        """
        Compute flight time for the mission.
        Following Qian.tex equations (9)-(12).

        Args:
            theta_start: True anomaly at departure (rad), default π (aphelion)

        Returns:
            Tuple of (t_to_perihelion, total_time) in seconds
        """
        elements = self.compute_orbit_elements()
        a, e = elements['a'], elements['e']

        # Compute eccentric anomaly at departure
        # tan(theta/2) = sqrt((1+e)/(1-e)) * tan(E/2)
        if theta_start == np.pi:
            E_start = np.pi
        else:
            sqrt_factor = np.sqrt((1 + e) / (1 - e))
            tan_E2 = np.tan(theta_start / 2) / sqrt_factor
            E_start = 2 * np.arctan(tan_E2)

        # Mean anomaly at departure: M = E - e*sin(E)
        M_start = E_start - e * np.sin(E_start)

        # Time to perihelion: t = (T/2π) * (π - M) if starting at aphelion
        # For general case: t = (T/2π) * (π - M_start)
        t_to_perihelion = (elements['T'] / (2 * np.pi)) * (np.pi - M_start)

        # For complete orbit (aphelion → perihelion → aphelion)
        total_time = 2 * t_to_perihelion

        return t_to_perihelion, total_time

    def reentry_velocity(self, v_escape: float = V_ESCAPE_EARTH) -> Tuple[float, float]:
        """
        Compute reentry velocity when returning to Earth.

        Args:
            v_escape: Earth escape velocity from surface (km/s)

        Returns:
            Tuple of (v_infinity, v_reentry) in km/s
        """
        vel = self.heliocentric_velocity()

        # Hyperbolic excess velocity (same as delta_v magnitude)
        v_infinity = np.abs(vel['delta_v'])

        # Reentry velocity from infinity to surface
        v_reentry = np.sqrt(v_escape**2 + v_infinity**2)

        return v_infinity, v_reentry

    def phasing_angle(self) -> float:
        """
        Compute the angular distance Earth travels during the mission.
        Used for phasing (launch window) calculation.

        Returns:
            Earth phasing angle during flight (rad)
        """
        _, total_time = self.flight_time()
        return (2 * np.pi / T_EARTH) * total_time

    def is_phase_match(self, launch_angle: float) -> bool:
        """
        Check if Earth will be at the right position for return.

        Args:
            launch_angle: True anomaly at launch (rad)

        Returns:
            True if phase match is possible
        """
        phasing = self.phasing_angle()
        # Rocket travels 2π - 2*launch_angle (if symmetric)
        rocket_angle = 2 * np.pi - 2 * launch_angle
        # For k=1 (one full Earth orbit after return):
        expected_earth = phasing
        # The actual match depends on the geometry
        return abs((rocket_angle - expected_earth) % (2 * np.pi)) < 0.1

    def summary(self) -> Dict:
        """Return a complete summary of the mission parameters."""
        elements = self.compute_orbit_elements()
        vel = self.heliocentric_velocity()
        v_launch = self.launch_velocity()
        t_half, t_total = self.flight_time()
        v_inf, v_reentry = self.reentry_velocity()

        return {
            'r_p_au': self.r_p / AU,
            'r_1_au': self.r_1 / AU,
            'a_au': elements['a'] / AU,
            'e': elements['e'],
            'p_au': elements['p'] / AU,
            'T_days': elements['T'] / DAY_SEC,
            'v1_kms': vel['v1'],
            've_kms': vel['v_e'],
            'delta_v_kms': vel['delta_v'],
            'v_launch_kms': v_launch,
            'flight_time_days': t_half / DAY_SEC,
            'total_time_days': t_total / DAY_SEC,
            'v_infinity_kms': v_inf,
            'v_reentry_kms': v_reentry,
        }


def verify_qian_example():
    """
    Verify implementation against Qian.tex numerical example.
    Expected values for r_p = 0.2 AU:
        a = 0.6 AU
        e = 0.6667
        v1 = 17.21 km/s
        delta_v = -12.59 km/s
        v_launch = 16.84 km/s
        T = 169.8 days
    """
    rp_au = 0.2
    rp_km = rp_au * AU

    pc = PatchedConic(rp_km)
    result = pc.summary()

    print("=" * 60)
    print("Verification against Qian.tex (r_p = 0.2 AU)")
    print("=" * 60)

    # Expected values from Qian.tex
    expected = {
        'a_au': 0.6,
        'e': 0.6667,
        'v1_kms': 17.21,
        'delta_v_kms': -12.59,
        'v_launch_kms': 16.84,
        'T_days': 169.8,
    }

    max_error = 0.0
    passed = True

    for key, exp_val in expected.items():
        calc_val = result[key]
        error = abs(calc_val - exp_val)
        rel_error = error / abs(exp_val) if exp_val != 0 else error

        status = "PASS" if rel_error < 0.001 else "FAIL"
        if status == "FAIL":
            passed = False

        print(f"{key:20s}: {calc_val:10.4f} (exp: {exp_val:10.4f}) "
              f"error: {error:.4f} ({rel_error:.4f}) [{status}]")

        max_error = max(max_error, rel_error)

    print("=" * 60)
    print(f"Maximum relative error: {max_error:.6f}")
    print(f"Overall status: {'PASS ✓' if passed else 'FAIL ✗'}")
    print("=" * 60)

    return passed


if __name__ == '__main__':
    verify_qian_example()