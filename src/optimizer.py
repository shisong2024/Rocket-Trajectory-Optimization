"""
Optimizer for finding the minimal Δv launch window over 2026.
Performs grid search over launch dates, perilune distances, and perihelion distances.
"""

import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Tuple, List
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *
from orbit_solver import MissionSolver


class MissionOptimizer:
    """Optimizer for minimal Δv mission over 2026."""

    def __init__(self, cache_file: str = 'data/optimization_cache.json'):
        """
        Initialize the optimizer.

        Args:
            cache_file: File to cache optimization results
        """
        self.solver = MissionSolver()
        self.cache_file = cache_file
        self.cache = self._load_cache()

    def _load_cache(self) -> Dict:
        """Load optimization cache from file."""
        if os.path.exists(self.cache_file):
            with open(self.cache_file, 'r') as f:
                return json.load(f)
        return {}

    def _save_cache(self) -> None:
        """Save optimization cache to file."""
        os.makedirs('data', exist_ok=True)
        with open(self.cache_file, 'w') as f:
            json.dump(self.cache, f, indent=2)

    def evaluate_point(self, date_str: str, r_m: float, r_p: float, side: str) -> Dict:
        """
        Evaluate a single mission configuration.

        Args:
            date_str: Launch date
            r_m: Perilune distance (km)
            r_p: Perihelion distance (km)
            side: 'leading' or 'trailing'

        Returns:
            Dictionary with evaluation results
        """
        cache_key = f"{date_str}_{r_m:.0f}_{r_p:.0f}_{side}"

        if cache_key in self.cache:
            return self.cache[cache_key]

        try:
            result = self.solver.solve_mission(date_str, r_m, r_p, side)

            # Extract key metrics
            metrics = {
                'date': date_str,
                'r_m': r_m,
                'r_p': r_p,
                'side': side,
                'delta_v_total': result['total']['delta_v_total'],
                'flight_time_days': result['total']['flight_time_days'],
                'savings_vs_no_moon': result['total']['savings_vs_no_moon'],
                'valid': all(result['constraints'].values()),
                'constraints': result['constraints'],
            }

            self.cache[cache_key] = metrics
            return metrics

        except Exception as e:
            return {
                'date': date_str,
                'r_m': r_m,
                'r_p': r_p,
                'side': side,
                'delta_v_total': float('inf'),
                'error': str(e),
                'valid': False,
            }

    def scan_launch_dates(self,
                          year: int = 2026,
                          r_m_fixed: Optional[float] = None,
                          r_p_fixed: Optional[float] = None,
                          sides: List[str] = ['leading', 'trailing']) -> Dict:
        """
        Scan all launch dates in a year.

        Args:
            year: Year to scan
            r_m_fixed: Fixed perilune distance (None to optimize)
            r_p_fixed: Fixed perihelion distance (None to optimize)
            sides: List of flyby sides to consider

        Returns:
            Dictionary with scan results
        """
        start_date = datetime(year, 1, 1)
        end_date = datetime(year, 12, 31)

        # Default parameters if not fixed
        r_m_vals = [r_m_fixed] if r_m_fixed else [5000, 10000, 20000]
        r_p_vals = [r_p_fixed] if r_p_fixed else [0.2*AU, 0.3*AU, 0.4*AU]

        results = []
        current_date = start_date

        day_count = 0
        while current_date <= end_date:
            date_str = current_date.strftime('%Y-%m-%d')

            # Evaluate all combinations
            for r_m in r_m_vals:
                for r_p in r_p_vals:
                    for side in sides:
                        metrics = self.evaluate_point(date_str, r_m, r_p, side)
                        results.append(metrics)

            current_date += timedelta(days=1)
            day_count += 1

            if day_count % 30 == 0:
                print(f"Processed {day_count} days...")
                self._save_cache()

        self._save_cache()

        # Find optimal solution
        valid_results = [r for r in results if r['valid'] and 'error' not in r]

        if not valid_results:
            return {'error': 'No valid solutions found'}

        optimal = min(valid_results, key=lambda x: x['delta_v_total'])

        # Generate Δv_total(t0) curve
        dv_curve = []
        current_date = start_date
        while current_date <= end_date:
            date_str = current_date.strftime('%Y-%m-%d')
            # Find minimum delta_v for this date
            date_results = [r for r in valid_results if r['date'] == date_str]
            if date_results:
                min_dv = min(r['delta_v_total'] for r in date_results)
                dv_curve.append({'date': date_str, 'delta_v_total': min_dv})

            current_date += timedelta(days=1)

        # Generate (t0, r_p) contour data
        r_p_grid = np.array([r_p_vals])
        date_grid = np.arange((end_date - start_date).days + 1)
        contour_data = {
            'r_p_au': (r_p_grid / AU).tolist(),
            'dates': [d.strftime('%Y-%m-%d') for d in
                     [start_date + timedelta(days=i) for i in date_grid]],
            'delta_v': np.zeros((len(r_p_grid), len(date_grid))).tolist(),
        }

        return {
            'year': year,
            'optimal': optimal,
            'dv_curve': dv_curve,
            'contour_data': contour_data,
            'n_valid': len(valid_results),
            'n_total': len(results),
        }

    def refine_optimal(self, optimal: Dict) -> Dict:
        """
        Refine the optimal solution using golden section search.

        Args:
            optimal: Initial optimal solution

        Returns:
            Refined optimal solution
        """
        # Golden ratio search for r_m
        phi = (1 + np.sqrt(5)) / 2

        def evaluate_r_m(r_m):
            metrics = self.evaluate_point(optimal['date'], r_m, optimal['r_p'], optimal['side'])
            return metrics['delta_v_total'] if metrics['valid'] else float('inf')

        # Search range for r_m
        r_m_min = MIN_R_M
        r_m_max = 50000
        r_m_tol = 100  # km

        a = r_m_min
        b = r_m_max
        c = b - (b - a) / phi
        d = a + (b - a) / phi

        while abs(b - a) > r_m_tol:
            fc = evaluate_r_m(c)
            fd = evaluate_r_m(d)

            if fc < fd:
                b = d
                d = c
                c = b - (b - a) / phi
            else:
                a = c
                c = d
                d = a + (b - a) / phi

        r_m_optimal = (a + b) / 2

        # Golden ratio search for r_p
        def evaluate_r_p(r_p):
            metrics = self.evaluate_point(optimal['date'], r_m_optimal, r_p, optimal['side'])
            return metrics['delta_v_total'] if metrics['valid'] else float('inf')

        r_p_min = MIN_R_P
        r_p_max = 0.4 * R1
        r_p_tol = 0.01 * AU

        a = r_p_min
        b = r_p_max
        c = b - (b - a) / phi
        d = a + (b - a) / phi

        while abs(b - a) > r_p_tol:
            fc = evaluate_r_p(c)
            fd = evaluate_r_p(d)

            if fc < fd:
                b = d
                d = c
                c = b - (b - a) / phi
            else:
                a = c
                c = d
                d = a + (b - a) / phi

        r_p_optimal = (a + b) / 2

        # Re-evaluate at optimal point
        refined = self.evaluate_point(optimal['date'], r_m_optimal, r_p_optimal, optimal['side'])
        refined['r_m_optimal'] = r_m_optimal
        refined['r_p_optimal'] = r_p_optimal

        self._save_cache()

        return refined

    def run_full_optimization(self, year: int = 2026) -> Dict:
        """
        Run complete optimization: scan + refine.

        Args:
            year: Year to optimize

        Returns:
            Complete optimization results
        """
        print(f"Starting optimization for year {year}...")
        print("Phase 1: Coarse scan...")
        scan_result = self.scan_launch_dates(year)

        if 'error' in scan_result:
            return scan_result

        print(f"Phase 2: Refining optimal solution...")
        refined = self.refine_optimal(scan_result['optimal'])

        result = {
            'year': year,
            'scan': scan_result,
            'refined': refined,
        }

        # Save complete results
        os.makedirs('data', exist_ok=True)
        with open(f'data/optimization_{year}_final.json', 'w') as f:
            json.dump(result, f, indent=2)

        return result

    def print_optimization_summary(self, result: Dict) -> None:
        """Print optimization summary."""
        print("=" * 60)
        print("Optimization Summary")
        print("=" * 60)

        if 'error' in result:
            print(f"Error: {result['error']}")
            return

        opt = result['refined']

        print(f"Optimal launch date: {opt['date']}")
        print(f"Optimal perilune: {opt['r_m_optimal']:.0f} km")
        print(f"Optimal perihelion: {opt['r_p_optimal']/AU:.4f} AU")
        print(f"Flyby side: {opt['side']}")
        print()
        print(f"Minimal Δv_total: {opt['delta_v_total']:.4f} km/s")
        print(f"Flight time: {opt['flight_time_days']:.2f} days")
        print(f"Savings vs no Moon: {opt['savings_vs_no_moon']:.4f} km/s")
        print()
        print(f"Scan results: {result['scan']['n_valid']} valid / {result['scan']['n_total']} total")
        print()
        print("Constraints:")
        for key, value in opt['constraints'].items():
            print(f"  {key}: {value}")
        print()

        all_valid = all(opt['constraints'].values())
        print(f"All constraints satisfied: {all_valid}")
        print("=" * 60)


def quick_scan():
    """Quick scan for demonstration (uses limited dates)."""
    optimizer = MissionOptimizer()

    # Scan only first 30 days for quick demo
    results = []
    start_date = datetime(2026, 1, 1)

    for day in range(30):
        date_str = (start_date + timedelta(days=day)).strftime('%Y-%m-%d')
        for r_m in [10000]:
            for r_p in [0.3 * AU]:
                for side in ['leading']:
                    metrics = optimizer.evaluate_point(date_str, r_m, r_p, side)
                    results.append(metrics)

    # Find optimal
    valid = [r for r in results if r['valid'] and 'error' not in r]

    if valid:
        optimal = min(valid, key=lambda x: x['delta_v_total'])
        print(f"Optimal (30-day scan):")
        print(f"  Date: {optimal['date']}")
        print(f"  Δv_total: {optimal['delta_v_total']:.4f} km/s")
        print(f"  Savings: {optimal['savings_vs_no_moon']:.4f} km/s")
    else:
        print("No valid solutions found")


if __name__ == '__main__':
    # Run quick scan for demonstration
    quick_scan()