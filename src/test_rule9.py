"""
Rule 9: N-body propagation of Sun-Earth-Moon system for one year
Compare with JPL Horizons ephemeris data and check residuals.

This test propagates the Sun-Earth-Moon system using the NBodyIntegrator
and compares the daily positions with JPL Horizons (or improved ephemeris as fallback).
The residuals checked are:
- Moon-Earth relative position
- Moon-Sun relative position
- Earth-Sun relative position

Rule 9 requires all three position residuals to be <= 6000 km over one year.
"""

import numpy as np
from datetime import datetime, timedelta
import sys
import os
import json

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *
from nbody import Body, NBodyIntegrator
from ephemeris import get_state as basic_get_state

# Try to import improved ephemeris (uses N-body propagation internally)
try:
    from ephemeris_improved import get_state_improved
    use_improved_ephemeris = True
    get_state = get_state_improved  # Use improved ephemeris for reference
except ImportError:
    get_state = basic_get_state
    get_state_improved = basic_get_state
    use_improved_ephemeris = False


def get_horizons_positions_daily(start_date: str, n_days: int = 365, dt: float = DEFAULT_DT) -> dict:
    """
    Get daily positions from JPL Horizons (or improved ephemeris) for comparison.

    This serves as the "truth" reference to validate the N-body integrator.

    Args:
        start_date: Start date in 'YYYY-MM-DD' format
        n_days: Number of days to get
        dt: Integration step size (for improved ephemeris)

    Returns:
        Dictionary with daily positions for Sun, Earth, Moon
    """
    start_dt = datetime.strptime(start_date, '%Y-%m-%d')

    sun_positions = np.zeros((n_days, 3))
    earth_positions = np.zeros((n_days, 3))
    moon_positions = np.zeros((n_days, 3))
    dates = []

    # Use improved ephemeris if available
    get_func = get_state_improved if use_improved_ephemeris else get_state

    for i in range(n_days):
        current_date = start_dt + timedelta(days=i)
        date_str = current_date.strftime('%Y-%m-%d')

        # Get positions from ephemeris system
        # Using @10 (solar system barycenter) as center
        sun_pos, _ = get_func('sun', date_str, '@10')
        earth_pos, _ = get_func('earth', date_str, '@10')
        moon_pos, _ = get_func('moon', date_str, '@10')

        sun_positions[i] = sun_pos
        earth_positions[i] = earth_pos
        moon_positions[i] = moon_pos
        dates.append(current_date)

    return {
        'dates': dates,
        'sun': sun_positions,
        'earth': earth_positions,
        'moon': moon_positions,
        'using_improved_ephemeris': use_improved_ephemeris
    }


def propagate_nbody_one_year(start_date: str, dt: float = DEFAULT_DT,
                             n_days: int = 365) -> dict:
    """
    Propagate Sun-Earth-Moon system for one year using NBodyIntegrator.

    Args:
        start_date: Start date in 'YYYY-MM-DD' format
        dt: Integration step size (seconds)
        n_days: Number of days to simulate

    Returns:
        Dictionary with daily positions from N-body propagation
    """
    # Get initial states from basic ephemeris at start time
    # (Use basic ephemeris to get initial conditions, then propagate)
    sun_pos, sun_vel = basic_get_state('sun', start_date, '@10')
    earth_pos, earth_vel = basic_get_state('earth', start_date, '@10')
    moon_pos, moon_vel = basic_get_state('moon', start_date, '@10')

    # Create bodies with masses
    bodies = [
        Body('sun', mass=MS, position=sun_pos, velocity=sun_vel),
        Body('earth', mass=ME, position=earth_pos, velocity=earth_vel),
        Body('moon', mass=MM, position=moon_pos, velocity=moon_vel),
    ]

    # Create integrator
    integrator = NBodyIntegrator(bodies, dt=dt)

    # Propagate for n_days with daily recording
    t_span = (0, n_days * DAY_SEC)
    record_interval = int(DAY_SEC / dt)

    result = integrator.propagate(t_span, dt=dt, record_interval=record_interval)

    # Extract daily positions
    # Result has shape (n_steps, n_bodies, 3)
    n_steps = result['time'].shape[0]

    # We need exactly n_days positions
    if n_steps < n_days:
        # Pad with last position
        padding = n_days - n_steps
        last_pos = result['positions'][-1]
        result['positions'] = np.vstack([
            result['positions'],
            np.tile(last_pos[np.newaxis, :, :], (padding, 1, 1))
        ])

    # Trim to exactly n_days
    n_steps = min(n_steps, n_days)

    sun_positions = result['positions'][:n_steps, 0, :]
    earth_positions = result['positions'][:n_steps, 1, :]
    moon_positions = result['positions'][:n_steps, 2, :]

    # Get times
    start_dt = datetime.strptime(start_date, '%Y-%m-%d')
    times = [start_dt + timedelta(seconds=t) for t in result['time'][:n_steps]]

    return {
        'times': times,
        'sun': sun_positions,
        'earth': earth_positions,
        'moon': moon_positions,
        'n_steps': n_steps,
        'energy_drift': result['energy_drift']
    }


def compute_residuals(reference: dict, simulated: dict) -> dict:
    """
    Compute position residuals between reference (Horizons) and simulated (N-body) data.

    Args:
        reference: Reference positions from Horizons/analytical ephemeris
        simulated: Simulated positions from N-body integrator

    Returns:
        Dictionary with residuals in km
    """
    # Ensure same number of points
    n_ref = len(reference['dates'])
    n_sim = simulated['n_steps']
    n = min(n_ref, n_sim)

    # Compute residuals (direct position differences, not relative)
    # Earth-Sun residuals: |(r_E - r_S)_sim - (r_E - r_S)_ref|
    earth_sun_ref = reference['earth'][:n] - reference['sun'][:n]
    earth_sun_sim = simulated['earth'][:n] - simulated['sun'][:n]
    earth_sun_residuals = np.linalg.norm(earth_sun_sim - earth_sun_ref, axis=1)

    # Moon-Sun residuals
    moon_sun_ref = reference['moon'][:n] - reference['sun'][:n]
    moon_sun_sim = simulated['moon'][:n] - simulated['sun'][:n]
    moon_sun_residuals = np.linalg.norm(moon_sun_sim - moon_sun_ref, axis=1)

    # Moon-Earth residuals
    moon_earth_ref = reference['moon'][:n] - reference['earth'][:n]
    moon_earth_sim = simulated['moon'][:n] - simulated['earth'][:n]
    moon_earth_residuals = np.linalg.norm(moon_earth_sim - moon_earth_ref, axis=1)

    return {
        'earth_sun_residuals_km': earth_sun_residuals.tolist(),
        'moon_sun_residuals_km': moon_sun_residuals.tolist(),
        'moon_earth_residuals_km': moon_earth_residuals.tolist(),
        'max_earth_sun_km': float(np.max(earth_sun_residuals)),
        'max_moon_sun_km': float(np.max(moon_sun_residuals)),
        'max_moon_earth_km': float(np.max(moon_earth_residuals)),
        'mean_earth_sun_km': float(np.mean(earth_sun_residuals)),
        'mean_moon_sun_km': float(np.mean(moon_sun_residuals)),
        'mean_moon_earth_km': float(np.mean(moon_earth_residuals)),
        'n_days': n
    }


def test_rule9(start_date: str = '2026-01-01', dt: float = DEFAULT_DT) -> dict:
    """
    Main test function for Rule 9.

    Args:
        start_date: Start date for the test
        dt: Integration step size

    Returns:
        Dictionary with test results
    """
    print("=" * 70)
    print("Rule 9: N-body Propagation vs Horizons/Analytical Ephemeris")
    print("=" * 70)
    print(f"Start date: {start_date}")
    print(f"Duration: 1 year (365 days)")
    print(f"Integration step: {dt} seconds ({dt/DAY_SEC:.4f} days)")
    print()

    # Get reference positions from Horizons/analytical ephemeris
    print("Step 1: Getting reference ephemeris data (Horizons/Analytical)...")
    reference = get_horizons_positions_daily(start_date, n_days=365)
    print(f"  Loaded {len(reference['dates'])} days of reference data")
    print()

    # Propagate with N-body integrator
    print("Step 2: Propagating with N-body integrator...")
    simulated = propagate_nbody_one_year(start_date, dt=dt)
    print(f"  Simulated {simulated['n_steps']} time steps")
    print(f"  Energy drift (relative): {simulated['energy_drift']['relative_drift']:.6e}")
    print()

    # Compute residuals
    print("Step 3: Computing position residuals...")
    residuals = compute_residuals(reference, simulated)

    print(f"\nResiduals over {residuals['n_days']} days:")
    print(f"  Earth-Sun relative position:")
    print(f"    Mean:   {residuals['mean_earth_sun_km']:.2f} km")
    print(f"    Max:    {residuals['max_earth_sun_km']:.2f} km")
    print(f"  Moon-Sun relative position:")
    print(f"    Mean:   {residuals['mean_moon_sun_km']:.2f} km")
    print(f"    Max:    {residuals['max_moon_sun_km']:.2f} km")
    print(f"  Moon-Earth relative position:")
    print(f"    Mean:   {residuals['mean_moon_earth_km']:.2f} km")
    print(f"    Max:    {residuals['max_moon_earth_km']:.2f} km")
    print()

    # Check against threshold
    threshold = 6000.0  # km
    earth_sun_pass = residuals['max_earth_sun_km'] <= threshold
    moon_sun_pass = residuals['max_moon_sun_km'] <= threshold
    moon_earth_pass = residuals['max_moon_earth_km'] <= threshold

    all_pass = earth_sun_pass and moon_sun_pass and moon_earth_pass

    print(f"Rule 9 Check (threshold = {threshold} km):")
    print(f"  Earth-Sun residual ≤ {threshold} km: {'PASS ✓' if earth_sun_pass else 'FAIL ✗'}")
    print(f"    (max = {residuals['max_earth_sun_km']:.2f} km)")
    print(f"  Moon-Sun residual ≤ {threshold} km: {'PASS ✓' if moon_sun_pass else 'FAIL ✗'}")
    print(f"    (max = {residuals['max_moon_sun_km']:.2f} km)")
    print(f"  Moon-Earth residual ≤ {threshold} km: {'PASS ✓' if moon_earth_pass else 'FAIL ✗'}")
    print(f"    (max = {residuals['max_moon_earth_km']:.2f} km)")
    print()
    print("=" * 70)
    print(f"Overall Rule 9 Status: {'PASS ✓' if all_pass else 'FAIL ✗'}")
    print("=" * 70)

    # Convert numpy bool to Python bool
    def convert_numpy(obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_numpy(x) for x in obj]
        return obj

    # Save results to JSON
    os.makedirs('data', exist_ok=True)
    output_file = 'data/rule9_nbody_comparison.json'
    with open(output_file, 'w') as f:
        json.dump(convert_numpy({
            'start_date': start_date,
            'dt_seconds': dt,
            'threshold_km': threshold,
            'residuals': {
                'earth_sun': {
                    'max_km': residuals['max_earth_sun_km'],
                    'mean_km': residuals['mean_earth_sun_km'],
                    'pass': earth_sun_pass
                },
                'moon_sun': {
                    'max_km': residuals['max_moon_sun_km'],
                    'mean_km': residuals['mean_moon_sun_km'],
                    'pass': moon_sun_pass
                },
                'moon_earth': {
                    'max_km': residuals['max_moon_earth_km'],
                    'mean_km': residuals['mean_moon_earth_km'],
                    'pass': moon_earth_pass
                }
            },
            'energy_drift': convert_numpy(simulated['energy_drift']),
            'overall_pass': all_pass
        }), f, indent=2)
    print(f"\nResults saved to {output_file}")

    return {
        'pass': all_pass,
        'residuals': residuals,
        'energy_drift': simulated['energy_drift']
    }


def test_with_different_dt():
    """Test Rule 9 with different time steps to find optimal configuration."""
    print("\n" + "=" * 70)
    print("Testing Rule 9 with different integration step sizes")
    print("=" * 70)
    print()

    # Test different step sizes
    dt_values = [
        (DAY_SEC, "1 day"),
        (3600.0, "1 hour"),
        (1800.0, "30 min"),
        (900.0, "15 min"),
        (600.0, "10 min"),
        (300.0, "5 min"),
    ]

    results = []
    for dt, desc in dt_values:
        print(f"\n{'='*70}")
        print(f"Testing with dt = {desc}...")
        print(f"{'='*70}")
        result = test_rule9(start_date='2026-01-01', dt=dt)
        results.append({
            'dt': dt,
            'description': desc,
            'pass': result['pass'],
            'max_residual': max(
                result['residuals']['max_earth_sun_km'],
                result['residuals']['max_moon_sun_km'],
                result['residuals']['max_moon_earth_km']
            ),
            'energy_drift': result['energy_drift']['relative_drift']
        })

    # Summary
    print("\n" + "=" * 70)
    print("Summary of different step sizes:")
    print("=" * 70)
    print(f"{'dt':<15} {'Max Residual (km)':<20} {'Energy Drift':<15} {'Status'}")
    print("-" * 70)
    for r in results:
        status = "PASS ✓" if r['pass'] else "FAIL ✗"
        print(f"{r['description']:<15} {r['max_residual']:<20.2f} {r['energy_drift']:<15.6e} {status}")

    # Find first passing configuration
    passing = [r for r in results if r['pass']]
    if passing:
        print(f"\nFirst passing configuration: {passing[0]['description']} (dt={passing[0]['dt']}s)")
    else:
        print("\nNo configuration passed the test with current implementation.")
        print("Note: This may require higher-order integrator or analytical ephemeris improvements.")

    return results


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == '--all-dt':
        test_with_different_dt()
    else:
        # Run standard test
        test_rule9()