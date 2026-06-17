import os
"""
Main mission orbit solver for Earth → Moon → Sun → Earth trajectory.
Combines patched conics, lunar gravity assist, and N-body simulation.
"""

import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Tuple, Optional, Literal
import json
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *
from conic import PatchedConic
from ephemeris import get_state
from lunar_assist import LunarGravityAssist
from nbody import Body, NBodyIntegrator


class MissionSolver:
    """Main solver for Earth-Moon-Sun-Earth mission."""

    def __init__(self):
        """Initialize the mission solver."""
        self.lunar_assist = LunarGravityAssist()

    def solve_mission(self,
                     launch_date: str,
                     r_m: float,
                     r_p: float,
                     side: Literal['leading', 'trailing'] = 'leading',
                     use_numerical_flyby: bool = False) -> Dict:
        """
        Solve the complete mission for given parameters.

        Args:
            launch_date: Launch date in 'YYYY-MM-DD' format
            r_m: Perilune distance for lunar flyby (km)
            r_p: Perihelion distance for solar flyby (km)
            side: 'leading' or 'trailing' lunar flyby
            use_numerical_flyby: Use N-body simulation for flyby

        Returns:
            Dictionary with mission results
        """
        # Validate constraints
        if r_m < MIN_R_M:
            raise ValueError(f"Perilune distance {r_m:.0f} km < minimum {MIN_R_M:.0f} km")
        if r_p < MIN_R_P:
            raise ValueError(f"Perihelion distance {r_p:.0f} km < minimum {MIN_R_P:.0f} km")

        # Phase 1: Earth to Moon
        earth_launch = self._phase1_earth_to_moon(launch_date, r_m)

        # Phase 2: Lunar gravity assist
        moon_flyby = self._phase2_lunar_assist(
            launch_date, r_m, side, earth_launch, use_numerical_flyby)

        # Phase 3: Solar transfer orbit (after assist)
        solar_transfer = self._phase3_solar_transfer(r_p, moon_flyby)

        # Phase 4: Return to Earth
        earth_return = self._phase4_earth_return(
            launch_date, solar_transfer, moon_flyby)

        # Total velocity budget
        delta_v_total = (
            earth_launch['delta_v_launch'] +
            moon_flyby['delta_v_residual'] +
            earth_return['delta_v_reentry']
        )

        # Flight time
        flight_time = earth_launch['time_to_moon'] + \
                     solar_transfer['flight_time']  # Half period

        # Build result
        result = {
            'launch_date': launch_date,
            'parameters': {
                'r_m': r_m,
                'r_p': r_p,
                'r_p_au': r_p / AU,
                'side': side,
            },
            'phase1_earth_to_moon': earth_launch,
            'phase2_lunar_assist': moon_flyby,
            'phase3_solar_transfer': solar_transfer,
            'phase4_earth_return': earth_return,
            'total': {
                'delta_v_total': delta_v_total,
                'flight_time': flight_time,
                'flight_time_days': flight_time / DAY_SEC,
                'savings_vs_no_moon': earth_return['delta_v_no_moon'] - delta_v_total,
            },
            'constraints': {
                'r_m_valid': r_m >= MIN_R_M,
                'r_p_valid': r_p >= MIN_R_P,
                'flight_time_valid': flight_time <= MAX_FLIGHT_TIME,
                'reentry_velocity_valid': earth_return['v_reentry'] <= MAX_REENTRY_V,
            },
        }

        return result

    def _phase1_earth_to_moon(self,
                              launch_date: str,
                              r_m: float) -> Dict:
        """
        Phase 1: Earth to Moon transfer.

        Returns:
            Dictionary with phase results
        """
        # Get Earth and Moon positions at launch
        earth_pos, earth_vel = get_state('earth', launch_date, '@10')
        moon_pos, moon_vel = get_state('moon', launch_date, '@10')

        # Distance to Moon
        r_earth_moon = np.linalg.norm(moon_pos - earth_pos)

        # Hohmann-like transfer time
        a_transfer = (R_EARTH + r_earth_moon) / 2
        t_transfer = np.pi * np.sqrt(a_transfer**3 / KE)

        # Velocity for Earth escape to reach Moon
        v_escape_mag = np.sqrt(KE * (2/R_EARTH - 1/a_transfer))

        # Launch velocity from surface
        v_launch = np.sqrt(V_ESCAPE_EARTH**2 + v_escape_mag**2)

        # Direction to Moon
        direction = (moon_pos - earth_pos) / r_earth_moon

        # Delta V for Earth departure
        delta_v_depart = v_escape_mag

        return {
            'time_to_moon': t_transfer,
            'delta_v_launch': delta_v_depart,
            'v_launch_surface': v_launch,
            'v_escape_mag': v_escape_mag,
            'direction': direction,
            'r_earth_moon': r_earth_moon,
        }

    def _phase2_lunar_assist(self,
                            launch_date: str,
                            r_m: float,
                            side: str,
                            phase1: Dict,
                            use_numerical: bool) -> Dict:
        """
        Phase 2: Lunar gravity assist.

        Returns:
            Dictionary with flyby results
        """
        # Use analytical or numerical model
        if use_numerical:
            flyby = self.lunar_assist.numerical_flyby(launch_date, r_m, side, dt=3600.0)
        else:
            flyby = self.lunar_assist.analytical_flyby(launch_date, r_m, side)

        # Compute residual delta V (correction needed after ideal flyby)
        # In ideal case, this is 0. In practice, small corrections are needed
        v_out_mag = flyby['v_out_mag']
        v_earth_mag = np.linalg.norm(get_state('earth', launch_date, '@10')[1])

        # Required velocity for solar transfer
        v_required = self._required_v_solar(flyby['perilune_distance'])

        delta_v_residual = abs(v_required - v_out_mag)

        return {
            'perilune_distance': flyby['perilune_distance'],
            'v_in_mag': flyby['v_in_mag'],
            'v_out_mag': flyby['v_out_mag'],
            'v_gain': flyby['delta_v_gain'],
            'deflection_angle': flyby['deflection_angle'],
            'deflection_angle_deg': flyby['deflection_angle_deg'],
            'delta_v_residual': delta_v_residual,
            'side': side,
            'flyby_result': flyby,
        }

    def _required_v_solar(self, r_m: float) -> float:
        """Compute required heliocentric velocity after lunar assist."""
        # This is simplified - in reality depends on target r_p
        return V_EARTH_ORBIT * 0.8  # Need to slow down to fall toward Sun

    def _phase3_solar_transfer(self,
                               r_p: float,
                               phase2: Dict) -> Dict:
        """
        Phase 3: Solar transfer orbit (ellipse around Sun).

        Returns:
            Dictionary with transfer orbit results
        """
        # Use patched conic method
        conic = PatchedConic(r_p, R1, KS)
        elements = conic.compute_orbit_elements()

        # Flight time (half period for Earth → Sun → Earth)
        t_half, t_total = conic.flight_time(theta_start=np.pi)

        vel = conic.heliocentric_velocity()

        return {
            'r_p': r_p,
            'r_p_au': r_p / AU,
            'a': elements['a'],
            'a_au': elements['a'] / AU,
            'e': elements['e'],
            'T': elements['T'],
            'T_days': elements['T'] / DAY_SEC,
            'flight_time': t_half,
            'flight_time_days': t_half / DAY_SEC,
            'v1': vel['v1'],
            'delta_v': vel['delta_v'],
        }

    def _phase4_earth_return(self,
                            launch_date: str,
                            phase3: Dict,
                            phase2: Dict) -> Dict:
        """
        Phase 4: Return to Earth.

        Returns:
            Dictionary with return results
        """
        # Get Earth position at return time
        launch_dt = datetime.strptime(launch_date, '%Y-%m-%d')
        return_dt = launch_dt + timedelta(seconds=phase3['flight_time'])
        return_date = return_dt.strftime('%Y-%m-%d')

        earth_pos_return, earth_vel_return = get_state('earth', return_date, '@10')

        # Rocket's heliocentric velocity at return (same as departure magnitude)
        v_rocket_return = phase3['v1']

        # Earth's orbital velocity
        v_earth_return = np.linalg.norm(earth_vel_return)

        # Hyperbolic excess velocity
        v_infinity = abs(v_rocket_return - v_earth_return)

        # Reentry velocity
        v_reentry = np.sqrt(V_ESCAPE_EARTH**2 + v_infinity**2)

        # Delta V for Earth capture
        delta_v_reentry = v_infinity  # Simplified

        # For comparison: direct Earth → Sun → Earth without Moon assist
        delta_v_no_moon = abs(phase3['delta_v']) + delta_v_reentry

        return {
            'return_date': return_date,
            'v_rocket_return': v_rocket_return,
            'v_earth_return': v_earth_return,
            'v_infinity': v_infinity,
            'v_reentry': v_reentry,
            'delta_v_reentry': delta_v_reentry,
            'delta_v_no_moon': delta_v_no_moon,
            'earth_position': earth_pos_return,
        }

    def save_result(self, result: Dict, filename: str) -> None:
        """Save mission result to JSON file."""
        # Convert numpy arrays to lists for JSON serialization
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.floating, float)):
                return float(obj)
            elif isinstance(obj, (np.integer, int)):
                return int(obj)
            elif isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert(x) for x in obj]
            return obj

        serializable = convert(result)

        with open(filename, 'w') as f:
            json.dump(serializable, f, indent=2)

    def print_summary(self, result: Dict) -> None:
        """Print mission summary."""
        print("=" * 60)
        print("Mission Solution Summary")
        print("=" * 60)
        print(f"Launch date: {result['launch_date']}")
        print(f"Perilune distance: {result['parameters']['r_m']:.0f} km")
        print(f"Perihelion distance: {result['parameters']['r_p_au']:.4f} AU")
        print(f"Lunar flyby side: {result['parameters']['side']}")
        print()

        print("Velocity Budget:")
        print(f"  Phase 1 (Earth departure): {result['phase1_earth_to_moon']['delta_v_launch']:.4f} km/s")
        print(f"  Phase 2 (Moon residual):    {result['phase2_lunar_assist']['delta_v_residual']:.4f} km/s")
        print(f"  Phase 4 (Earth reentry):    {result['phase4_earth_return']['delta_v_reentry']:.4f} km/s")
        print(f"  --------------------------------")
        print(f"  Total Δv:                   {result['total']['delta_v_total']:.4f} km/s")
        print(f"  Savings vs no Moon:         {result['total']['savings_vs_no_moon']:.4f} km/s")
        print()

        print("Flight Time:")
        print(f"  Total: {result['total']['flight_time_days']:.2f} days")
        print()

        print("Constraints:")
        print(f"  r_m ≥ {MIN_R_M:.0f} km: {result['constraints']['r_m_valid']}")
        print(f"  r_p ≥ {MIN_R_P:.0f} km: {result['constraints']['r_p_valid']}")
        print(f"  Flight time ≤ {MAX_FLIGHT_TIME/DAY_SEC:.0f} days: {result['constraints']['flight_time_valid']}")
        print(f"  Reentry ≤ {MAX_REENTRY_V:.1f} km/s: {result['constraints']['reentry_velocity_valid']}")
        print()

        all_valid = all(result['constraints'].values())
        print(f"All constraints satisfied: {all_valid}")
        print("=" * 60)


def solve_for_today():
    """Solve mission for today's date as per Rule 13."""
    solver = MissionSolver()

    # Today's date
    today = datetime.now().strftime('%Y-%m-%d')

    # Use safe parameters
    r_m = 10000.0  # km
    r_p = 0.3 * AU  # km

    result = solver.solve_mission(today, r_m, r_p, side='leading')
    solver.print_summary(result)

    # Save to JSON (Rule 14)
    output_file = 'data/mission_result.json'
    import os
    os.makedirs('data', exist_ok=True)
    solver.save_result(result, output_file)
    print(f"Result saved to {output_file}")

    return result


if __name__ == '__main__':
    solve_for_today()