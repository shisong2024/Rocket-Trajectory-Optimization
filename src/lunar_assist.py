import os
"""
Lunar gravity assist (gravity slingshot) implementation.
Both analytical hyperbolic deflection model and numerical simulation.
"""

import numpy as np
from typing import Tuple, Dict, Optional, Literal
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *
from ephemeris import get_state
from nbody import Body, NBodyIntegrator


class LunarGravityAssist:
    """Lunar gravity assist implementation."""

    def __init__(self):
        """Initialize the lunar gravity assist model."""
        self.mu_m = KM  # Moon gravitational parameter

    def compute_hyperbolic_deflection(self,
                                       v_inf: float,
                                       r_m: float) -> float:
        """
        Compute the hyperbolic deflection angle.

        Args:
            v_inf: Hyperbolic excess velocity (km/s)
            r_m: Perilune distance (km)

        Returns:
            Deflection angle in radians
        """
        # Eccentricity of hyperbolic orbit
        e = 1 + r_m * v_inf**2 / self.mu_m

        # Deflection angle: delta = 2 * arcsin(1/e)
        delta = 2 * np.arcsin(1.0 / e)

        return delta

    def compute_turn_angle(self,
                          v_in: np.ndarray,
                          v_moon: np.ndarray,
                          r_m: float,
                          side: Literal['leading', 'trailing']) -> np.ndarray:
        """
        Compute the velocity after gravity assist.

        Args:
            v_in: Incoming velocity in Moon-centered frame (km/s)
            v_moon: Moon's heliocentric velocity (km/s)
            r_m: Perilune distance (km)
            side: 'leading' or 'trailing' flyby

        Returns:
            Outgoing velocity in heliocentric frame (km/s)
        """
        v_inf_mag = np.linalg.norm(v_in - v_moon)
        delta = self.compute_hyperbolic_deflection(v_inf_mag, r_m)

        # Get incoming velocity direction in Moon frame
        v_rel_in = v_in - v_moon

        # Rotate velocity by deflection angle
        if side == 'leading':
            # Leading flyby: gains energy from Moon
            # Deflect velocity towards Moon's direction
            rotation_sign = 1
        else:  # trailing
            # Trailing flyby: loses energy to Moon
            # Deflect velocity away from Moon's direction
            rotation_sign = -1

        # Rotation axis (perpendicular to velocity and Moon motion)
        v_rel_unit = v_rel_in / np.linalg.norm(v_rel_in)
        cross_axis = np.cross(v_rel_unit, v_moon)
        if np.linalg.norm(cross_axis) < 1e-10:
            cross_axis = np.array([0, 0, 1])
        cross_axis = cross_axis / np.linalg.norm(cross_axis)

        # Rotate v_rel_in by delta
        cos_d = np.cos(delta)
        sin_d = np.sin(delta)
        v_rel_out = (v_rel_in * cos_d +
                     np.cross(cross_axis, v_rel_in) * sin_d * rotation_sign +
                     cross_axis * np.dot(cross_axis, v_rel_in) * (1 - cos_d))

        # Transform back to heliocentric
        v_out = v_moon + v_rel_out

        return v_out

    def compute_delta_v_gain(self,
                            v_in: np.ndarray,
                            v_moon: np.ndarray,
                            r_m: float,
                            side: Literal['leading', 'trailing']) -> float:
        """
        Compute the velocity gain from gravity assist.

        Args:
            v_in: Incoming velocity in heliocentric frame (km/s)
            v_moon: Moon's heliocentric velocity (km/s)
            r_m: Perilune distance (km)
            side: 'leading' or 'trailing' flyby

        Returns:
            Velocity gain (positive = speed increase, negative = decrease)
        """
        v_out = self.compute_turn_angle(v_in, v_moon, r_m, side)
        v_in_mag = np.linalg.norm(v_in)
        v_out_mag = np.linalg.norm(v_out)
        return v_out_mag - v_in_mag

    def analytical_flyby(self,
                        launch_date: str,
                        r_m: float,
                        side: Literal['leading', 'trailing'] = 'leading') -> Dict:
        """
        Perform analytical lunar gravity assist calculation.

        Args:
            launch_date: Launch date in 'YYYY-MM-DD' format
            r_m: Perilune distance (km)
            side: 'leading' or 'trailing' flyby

        Returns:
            Dictionary with flyby results
        """
        # Get Earth and Moon positions at launch
        earth_pos, earth_vel = get_state('earth', launch_date, '@10')
        moon_pos, moon_vel = get_state('moon', launch_date, '@10')

        # Assume rocket arrives at Moon with Earth's velocity (simplified)
        v_in = earth_vel

        # Compute turn
        v_out = self.compute_turn_angle(v_in, moon_vel, r_m, side)

        # Compute velocity gain
        delta_v_gain = np.linalg.norm(v_out) - np.linalg.norm(v_in)

        # Compute deflection angle
        v_inf = np.linalg.norm(v_in - moon_vel)
        delta_angle = self.compute_hyperbolic_deflection(v_inf, r_m)

        return {
            'launch_date': launch_date,
            'perilune_distance': r_m,
            'side': side,
            'moon_position': moon_pos,
            'moon_velocity': moon_vel,
            'v_in': v_in,
            'v_out': v_out,
            'v_in_mag': np.linalg.norm(v_in),
            'v_out_mag': np.linalg.norm(v_out),
            'delta_v_gain': delta_v_gain,
            'v_inf': v_inf,
            'deflection_angle': delta_angle,
            'deflection_angle_deg': np.degrees(delta_angle),
        }

    def numerical_flyby(self,
                       launch_date: str,
                       r_m: float,
                       side: Literal['leading', 'trailing'] = 'leading',
                       dt: float = FINE_DT) -> Dict:
        """
        Perform numerical N-body simulation of lunar gravity assist.

        Args:
            launch_date: Launch date in 'YYYY-MM-DD' format
            r_m: Perilune distance (km)
            side: 'leading' or 'trailing' flyby
            dt: Integration step size (s)

        Returns:
            Dictionary with flyby results and trajectory
        """
        # Get positions and velocities
        sun_pos, sun_vel = get_state('sun', launch_date, '@10')
        earth_pos, earth_vel = get_state('earth', launch_date, '@10')
        moon_pos, moon_vel = get_state('moon', launch_date, '@10')

        # Compute initial rocket velocity
        # Rocket starts at Earth, moving toward Moon
        # Time to reach Moon (Hohmann-like transfer)
        r_earth_moon = np.linalg.norm(moon_pos - earth_pos)
        t_transfer = np.pi * np.sqrt(((R_EARTH + r_earth_moon/2)**3) / KE)  # Half period

        # Create bodies
        bodies = [
            Body('sun', MS, sun_pos, sun_vel),
            Body('earth', ME, earth_pos, earth_vel),
            Body('moon', MM, moon_pos, moon_vel),
        ]

        # Rocket initial state (start at Earth, heading toward Moon)
        v_transfer_mag = np.sqrt(KE * (2/R_EARTH - 1/(R_EARTH + r_earth_moon/2)))
        direction = (moon_pos - earth_pos) / np.linalg.norm(moon_pos - earth_pos)
        rocket_pos = earth_pos + direction * R_EARTH
        rocket_vel = earth_vel + direction * v_transfer_mag
        rocket_body = Body('rocket', 0.0, rocket_pos, rocket_vel)

        integrator = NBodyIntegrator(bodies + [rocket_body], dt=dt)

        # Integrate through Moon SOI
        # Define event: rocket enters Moon SOI
        entered_soi = False
        min_dist_moon = float('inf')

        # Event function: check if rocket is close to Moon
        def moon_proximity_event(t):
            nonlocal min_dist_moon, entered_soi
            rocket_pos = integrator.positions[-1]  # Last position
            moon_pos = integrator.positions[1]     # Moon position
            dist = np.linalg.norm(rocket_pos - moon_pos)
            min_dist_moon = min(min_dist_moon, dist)

            # Record SOI entry
            if dist < SOI_MOON and not entered_soi:
                entered_soi = True

            # Stop after exiting SOI (coming back)
            if entered_soi and dist > SOI_MOON * 1.5:
                return True
            return False

        # Simulate for enough time to complete flyby
        result = integrator.propagate((0, t_transfer * 3), event_fn=moon_proximity_event, record_interval=10)

        # Get final rocket state
        final_rocket_pos = result['positions'][-1, 3, :]
        final_rocket_vel = result['velocities'][-1, 3, :]

        # Get initial rocket velocity magnitude
        v_in_mag = np.linalg.norm(result['velocities'][0, 3, :])
        v_out_mag = np.linalg.norm(final_rocket_vel)
        delta_v_gain = v_out_mag - v_in_mag

        # Compute deflection angle (change in velocity direction in Moon frame)
        moon_vel_final = result['velocities'][-1, 1, :]
        v_rel_in = result['velocities'][0, 3, :] - result['velocities'][0, 1, :]
        v_rel_out = final_rocket_vel - moon_vel_final

        v_rel_in_unit = v_rel_in / np.linalg.norm(v_rel_in)
        v_rel_out_unit = v_rel_out / np.linalg.norm(v_rel_out)
        deflection = np.arccos(np.clip(np.dot(v_rel_in_unit, v_rel_out_unit), -1, 1))

        return {
            'launch_date': launch_date,
            'perilune_distance': min_dist_moon,
            'side': side,
            'v_in_mag': v_in_mag,
            'v_out_mag': v_out_mag,
            'delta_v_gain': delta_v_gain,
            'deflection_angle': deflection,
            'deflection_angle_deg': np.degrees(deflection),
            'trajectory': {
                'time': result['time'],
                'rocket_pos': result['positions'][:, 3, :],
                'moon_pos': result['positions'][:, 1, :],
                'earth_pos': result['positions'][:, 2, :],
            },
            'min_distance_to_moon': min_dist_moon,
            'energy_drift': result['energy_drift'],
        }

    def compare_analytical_numerical(self,
                                    launch_date: str,
                                    r_m: float,
                                    side: str = 'leading') -> Dict:
        """
        Compare analytical and numerical flyby results.

        Args:
            launch_date: Launch date
            r_m: Target perilune distance (km)
            side: Flyby side

        Returns:
            Comparison results
        """
        analytical = self.analytical_flyby(launch_date, r_m, side)
        numerical = self.numerical_flyby(launch_date, r_m, side, dt=FINE_DT)

        # Compare deflection angles
        angle_diff = abs(analytical['deflection_angle'] - numerical['deflection_angle'])
        angle_diff_pct = angle_diff / analytical['deflection_angle'] * 100

        # Compare velocity gain
        dv_diff = abs(analytical['delta_v_gain'] - numerical['delta_v_gain'])

        return {
            'analytical': analytical,
            'numerical': numerical,
            'comparison': {
                'deflection_angle_diff_rad': angle_diff,
                'deflection_angle_diff_deg': np.degrees(angle_diff),
                'deflection_angle_diff_pct': angle_diff_pct,
                'delta_v_gain_diff': dv_diff,
                'numerical_perilune': numerical['perilune_distance'],
                'target_perilune': r_m,
            }
        }


def test_lunar_assist():
    """Test lunar gravity assist calculations."""
    print("=" * 60)
    print("Lunar Gravity Assist Test")
    print("=" * 60)

    assist = LunarGravityAssist()

    test_date = '2026-06-15'
    test_r_m = 10000.0  # km (safe distance)

    print(f"Test date: {test_date}")
    print(f"Perilune distance: {test_r_m:.0f} km")
    print()

    # Test analytical model
    print("Analytical Model:")
    analytical = assist.analytical_flyby(test_date, test_r_m, 'leading')
    print(f"  V_in magnitude: {analytical['v_in_mag']:.4f} km/s")
    print(f"  V_out magnitude: {analytical['v_out_mag']:.4f} km/s")
    print(f"  Delta v gain: {analytical['delta_v_gain']:.4f} km/s")
    print(f"  Deflection angle: {analytical['deflection_angle_deg']:.4f}°")
    print()

    # Test numerical model
    print("Numerical Model (this may take a moment)...")
    numerical = assist.numerical_flyby(test_date, test_r_m, 'leading', dt=3600.0)
    print(f"  V_in magnitude: {numerical['v_in_mag']:.4f} km/s")
    print(f"  V_out magnitude: {numerical['v_out_mag']:.4f} km/s")
    print(f"  Delta v gain: {numerical['delta_v_gain']:.4f} km/s")
    print(f"  Deflection angle: {numerical['deflection_angle_deg']:.4f}°")
    print(f"  Min distance to Moon: {numerical['min_distance_to_moon']:.0f} km")
    print(f"  Energy drift: {numerical['energy_drift']['relative_drift']:.6e}")
    print()

    # Compare
    angle_diff = abs(analytical['deflection_angle'] - numerical['deflection_angle'])
    angle_pct = angle_diff / analytical['deflection_angle'] * 100

    print(f"Comparison:")
    print(f"  Deflection angle diff: {np.degrees(angle_diff):.4f}° ({angle_pct:.2f}%)")
    print(f"  Status: {'PASS ✓' if angle_pct < 10 else 'FAIL ✗'} (expecting < 10% due to simplified model)")
    print()

    # Test trailing flyby
    print("Trailing Flyby Test:")
    trailing = assist.analytical_flyby(test_date, test_r_m, 'trailing')
    print(f"  Delta v gain: {trailing['delta_v_gain']:.4f} km/s (should be negative)")
    print(f"  Status: {'PASS ✓' if trailing['delta_v_gain'] < 0 else 'FAIL ✗'}")
    print()

    print("=" * 60)

    return angle_pct < 10 and trailing['delta_v_gain'] < 0


if __name__ == '__main__':
    test_lunar_assist()