"""
Sensitivity and convergence analysis for mission parameters.
"""

import numpy as np
import os
from typing import Dict, List
import json
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *
from orbit_solver import MissionSolver


class SensitivityAnalysis:
    """Sensitivity analysis for mission parameters."""

    def __init__(self):
        """Initialize sensitivity analyzer."""
        self.solver = MissionSolver()

    def analyze_r_m_sensitivity(self,
                                launch_date: str,
                                r_m_nominal: float,
                                r_p: float,
                                side: str,
                                pct_range: float = 20) -> Dict:
        """
        Analyze sensitivity to perilune distance.

        Args:
            launch_date: Launch date
            r_m_nominal: Nominal perilune distance (km)
            r_p: Perihelion distance (km)
            side: Flyby side
            pct_range: Percentage range for variation

        Returns:
            Sensitivity results
        """
        r_m_values = np.linspace(
            r_m_nominal * (1 - pct_range/100),
            r_m_nominal * (1 + pct_range/100),
            11
        )

        results = []
        for r_m in r_m_values:
            try:
                result = self.solver.solve_mission(launch_date, r_m, r_p, side)
                results.append({
                    'r_m': r_m,
                    'r_m_au': r_m / AU,
                    'delta_v_total': result['total']['delta_v_total'],
                    'flight_time_days': result['total']['flight_time_days'],
                    'valid': all(result['constraints'].values()),
                })
            except Exception as e:
                results.append({
                    'r_m': r_m,
                    'error': str(e),
                    'valid': False,
                })

        # Compute sensitivity coefficients
        valid = [r for r in results if r['valid'] and 'error' not in r]
        if len(valid) >= 3:
            dv_values = np.array([r['delta_v_total'] for r in valid])
            rm_values = np.array([r['r_m'] for r in valid])

            # Linear fit: delta_v = a + b * r_m
            coeffs = np.polyfit(rm_values, dv_values, 1)
            sensitivity = coeffs[0]  # d(delta_v)/dr_m

            # Relative sensitivity
            nominal_idx = len(valid) // 2
            s_rel = sensitivity * r_m_nominal / dv_values[nominal_idx]
        else:
            sensitivity = 0
            s_rel = 0

        return {
            'parameter': 'r_m',
            'nominal_value': r_m_nominal,
            'pct_range': pct_range,
            'sensitivity': sensitivity,
            'sensitivity_percent': sensitivity * 100,
            'relative_sensitivity': s_rel,
            'results': results,
        }

    def analyze_launch_date_sensitivity(self,
                                        launch_date_nominal: str,
                                        r_m: float,
                                        r_p: float,
                                        side: str,
                                        day_range: int = 10) -> Dict:
        """
        Analyze sensitivity to launch date.

        Args:
            launch_date_nominal: Nominal launch date
            r_m: Perilune distance (km)
            r_p: Perihelion distance (km)
            side: Flyby side
            day_range: Days to vary (±)

        Returns:
            Sensitivity results
        """
        from datetime import datetime, timedelta

        base_date = datetime.strptime(launch_date_nominal, '%Y-%m-%d')

        results = []
        for day_offset in range(-day_range, day_range + 1):
            date = base_date + timedelta(days=day_offset)
            date_str = date.strftime('%Y-%m-%d')

            try:
                result = self.solver.solve_mission(date_str, r_m, r_p, side)
                results.append({
                    'date': date_str,
                    'day_offset': day_offset,
                    'delta_v_total': result['total']['delta_v_total'],
                    'flight_time_days': result['total']['flight_time_days'],
                    'valid': all(result['constraints'].values()),
                })
            except Exception as e:
                results.append({
                    'date': date_str,
                    'day_offset': day_offset,
                    'error': str(e),
                    'valid': False,
                })

        # Compute sensitivity
        valid = [r for r in results if r['valid'] and 'error' not in r]
        if len(valid) >= 3:
            dv_values = np.array([r['delta_v_total'] for r in valid])
            day_values = np.array([r['day_offset'] for r in valid])

            coeffs = np.polyfit(day_values, dv_values, 1)
            sensitivity = coeffs[0]  # d(delta_v)/d(day)

            # Relative sensitivity (per day)
            nominal_idx = len(valid) // 2
            s_rel = sensitivity / dv_values[nominal_idx] * 100  # % per day
        else:
            sensitivity = 0
            s_rel = 0

        return {
            'parameter': 'launch_date',
            'nominal_value': launch_date_nominal,
            'day_range': day_range,
            'sensitivity': sensitivity,  # km/s per day
            'sensitivity_percent_per_day': s_rel,
            'results': results,
        }

    def analyze_r_p_sensitivity(self,
                                launch_date: str,
                                r_m: float,
                                r_p_nominal: float,
                                side: str,
                                pct_range: float = 20) -> Dict:
        """
        Analyze sensitivity to perihelion distance.

        Args:
            launch_date: Launch date
            r_m: Perilune distance (km)
            r_p_nominal: Nominal perihelion distance (km)
            side: Flyby side
            pct_range: Percentage range for variation

        Returns:
            Sensitivity results
        """
        r_p_values = np.linspace(
            r_p_nominal * (1 - pct_range/100),
            r_p_nominal * (1 + pct_range/100),
            11
        )

        results = []
        for r_p in r_p_values:
            try:
                result = self.solver.solve_mission(launch_date, r_m, r_p, side)
                results.append({
                    'r_p': r_p,
                    'r_p_au': r_p / AU,
                    'delta_v_total': result['total']['delta_v_total'],
                    'flight_time_days': result['total']['flight_time_days'],
                    'valid': all(result['constraints'].values()),
                })
            except Exception as e:
                results.append({
                    'r_p': r_p,
                    'error': str(e),
                    'valid': False,
                })

        # Compute sensitivity
        valid = [r for r in results if r['valid'] and 'error' not in r]
        if len(valid) >= 3:
            dv_values = np.array([r['delta_v_total'] for r in valid])
            rp_values = np.array([r['r_p'] for r in valid])

            coeffs = np.polyfit(rp_values, dv_values, 1)
            sensitivity = coeffs[0]

            nominal_idx = len(valid) // 2
            s_rel = sensitivity * r_p_nominal / dv_values[nominal_idx]
        else:
            sensitivity = 0
            s_rel = 0

        return {
            'parameter': 'r_p',
            'nominal_value': r_p_nominal,
            'nominal_value_au': r_p_nominal / AU,
            'pct_range': pct_range,
            'sensitivity': sensitivity,
            'sensitivity_percent': sensitivity * 100,
            'relative_sensitivity': s_rel,
            'results': results,
        }


class ConvergenceAnalysis:
    """Convergence analysis for numerical integration."""

    def __init__(self):
        """Initialize convergence analyzer."""
        from nbody import NBodyIntegrator, Body

    def analyze_integrator_convergence(self, dt_values: List[float]) -> Dict:
        """
        Analyze convergence of the integrator with step size.

        Args:
            dt_values: List of step sizes to test

        Returns:
            Convergence results
        """
        from nbody import NBodyIntegrator, Body

        # Setup simple two-body system
        sun = Body('sun', MS, np.zeros(3), np.zeros(3))
        earth = Body('earth', ME, np.array([R1, 0, 0]), np.array([0, V_EARTH_ORBIT, 0]))

        results = []
        for dt in dt_values:
            integrator = NBodyIntegrator([sun, earth], dt=dt)

            # Propagate for one period
            T = 2 * np.pi * np.sqrt(R1**3 / KS)
            result = integrator.propagate((0, T), record_interval=max(1, int(T/dt/10)))

            # Compute position error
            positions = result['positions']
            earth_pos = positions[:, 1, :]
            sun_pos = positions[:, 0, :]

            initial_rel = earth_pos[0] - sun_pos[0]
            final_rel = earth_pos[-1] - sun_pos[-1]

            pos_error = np.linalg.norm(final_rel - initial_rel) / R1

            # Energy drift
            e_drift = result['energy_drift']['relative_drift']

            results.append({
                'dt': dt,
                'dt_hours': dt / 3600,
                'steps': result['steps'],
                'position_error': pos_error,
                'energy_drift': e_drift,
                'valid': bool(pos_error < 1e-4 and e_drift < 1e-6),
            })

        # Estimate convergence order
        valid = [r for r in results if r['position_error'] > 0]
        if len(valid) >= 2:
            # Richardson extrapolation to find order p: error ~ dt^p
            # log(error2/error1) / log(dt2/dt1) = p
            dt1, dt2 = valid[0]['dt'], valid[-1]['dt']
            err1, err2 = valid[0]['position_error'], valid[-1]['position_error']
            convergence_order = np.log(err2 / err1) / np.log(dt2 / dt1)
        else:
            convergence_order = 0

        return {
            'dt_values': dt_values,
            'convergence_order': convergence_order,
            'expected_order': 2.0,  # Velocity-Verlet is second order
            'results': results,
        }


def run_sensitivity_analysis():
    """Run sensitivity analysis for optimal parameters."""
    print("=" * 60)
    print("Sensitivity Analysis")
    print("=" * 60)

    analyzer = SensitivityAnalysis()

    # Nominal parameters (example)
    launch_date = '2026-06-15'
    r_m_nominal = 10000.0
    r_p_nominal = 0.3 * AU

    print(f"Nominal parameters:")
    print(f"  Launch date: {launch_date}")
    print(f"  Perilune: {r_m_nominal:.0f} km")
    print(f"  Perihelion: {r_p_nominal/AU:.3f} AU")
    print()

    # r_m sensitivity
    print("Analyzing r_m sensitivity...")
    rm_sens = analyzer.analyze_r_m_sensitivity(launch_date, r_m_nominal, r_p_nominal, 'leading')
    print(f"  Sensitivity: {rm_sens['sensitivity_percent']:.6f} km/s per km")
    print(f"  Relative: {rm_sens['relative_sensitivity']:.6f}")
    print()

    # r_p sensitivity
    print("Analyzing r_p sensitivity...")
    rp_sens = analyzer.analyze_r_p_sensitivity(launch_date, r_m_nominal, r_p_nominal, 'leading')
    print(f"  Sensitivity: {rp_sens['sensitivity_percent']:.6f} km/s per km")
    print(f"  Relative: {rp_sens['relative_sensitivity']:.6f}")
    print()

    # Launch date sensitivity
    print("Analyzing launch date sensitivity...")
    date_sens = analyzer.analyze_launch_date_sensitivity(launch_date, r_m_nominal, r_p_nominal, 'leading')
    print(f"  Sensitivity: {date_sens['sensitivity']:.6f} km/s per day")
    print(f"  Relative: {date_sens['sensitivity_percent_per_day']:.6f}% per day")
    print()

    # Save results
    os.makedirs('data', exist_ok=True)
    with open('data/sensitivity_analysis.json', 'w') as f:
        json.dump({
            'rm_sensitivity': rm_sens,
            'rp_sensitivity': rp_sens,
            'date_sensitivity': date_sens,
        }, f, indent=2)

    print("Sensitivity analysis saved to data/sensitivity_analysis.json")
    print("=" * 60)


def run_convergence_analysis():
    """Run convergence analysis for integrator."""
    print("=" * 60)
    print("Convergence Analysis")
    print("=" * 60)

    analyzer = ConvergenceAnalysis()

    # Test different step sizes
    dt_values = [3600, 1800, 900, 450]  # 1 hour, 30 min, 15 min, 7.5 min

    results = analyzer.analyze_integrator_convergence(dt_values)

    print(f"Convergence order: {results['convergence_order']:.2f}")
    print(f"Expected: {results['expected_order']:.2f} (Velocity-Verlet is second order)")
    print()

    print("Results:")
    for r in results['results']:
        status = "PASS ✓" if r['valid'] else "FAIL ✗"
        print(f"  dt = {r['dt_hours']:.1f} h: pos_err = {r['position_error']:.6e}, "
              f"e_drift = {r['energy_drift']:.6e} [{status}]")

    # Save results
    os.makedirs('data', exist_ok=True)
    with open('data/convergence_analysis.json', 'w') as f:
        json.dump(results, f, indent=2)

    print()
    print("Convergence analysis saved to data/convergence_analysis.json")
    print("=" * 60)


if __name__ == '__main__':
    run_sensitivity_analysis()
    run_convergence_analysis()