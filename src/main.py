#!/usr/bin/env python3
"""
Main Runner Script.

Orchestrates the complete project pipeline:
  1. Patched conic method verification (Rules 4, 5)
  2. N-body integrator test (Rules 6, 7)
  3. JPL Horizons comparison (Rules 8, 9)
  4. Lunar gravity assist (Rules 10, 11, 12)
  5. Single-point trajectory (Rules 13, 14, 15, 16, 17, 18)
  6. Annual scan (Rule 19)
  7. Sensitivity analysis (Rules 20, 21)
  8. 3D extension (Rule 22)
  9. Differential corrector (Rule 23)
  10. Multi-assist (Rule 24)
  11. GR correction (Rule 26)
  12. Visualization & animation

Usage:
  python -m src.main [--quick] [--no-horizons] [--skip-animation]
"""

import argparse
import os
import sys
import json
import numpy as np

from src.utils import AU, R_SUN, R_MOON, R_SOI_MOON, V_EARTH, V2, T_EARTH_DAYS


def check_horizons_available():
    """Check if JPL Horizons is accessible."""
    try:
        from src.horizons import _init_ephemeris
        return _init_ephemeris()
    except Exception:
        return False


def step_patched_conic(output_dir='data'):
    """Step 1: Run patched conic verification."""
    print("\n" + "="*60)
    print("STEP 1: Patched Conic Method Verification (Rules 4, 5)")
    print("="*60)
    from src.conic_patcher import verify_against_test_case
    result, comparisons, all_pass = verify_against_test_case()

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'conic_verification.json'), 'w') as f:
        json.dump(comparisons, f, indent=2, default=str)

    return result, all_pass


def step_nbody_test(output_dir='data'):
    """Step 2: N-body integrator test."""
    print("\n" + "="*60)
    print("STEP 2: N-Body Integrator Test (Rules 6, 7)")
    print("="*60)
    from src.nbody import test_two_body_circular
    passed = test_two_body_circular()

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'nbody_test.json'), 'w') as f:
        json.dump({'two_body_circular_passed': bool(passed)}, f)

    return passed


def step_ephemeris_compare(output_dir='data', use_horizons=True):
    """Step 3: Ephemeris comparison."""
    print("\n" + "="*60)
    print("STEP 3: JPL Horizons Comparison (Rules 8, 9)")
    print("="*60)

    if not use_horizons or not check_horizons_available():
        print("  Skipping (Horizons not available)")
        return None

    from src.ephemeris_compare import run_comparison
    return run_comparison()


def step_lunar_assist(output_dir='data'):
    """Step 4: Lunar gravity assist test."""
    print("\n" + "="*60)
    print("STEP 4: Lunar Gravity Assist (Rules 10, 11, 12)")
    print("="*60)
    from src.lunar_gravity_assist import test_lunar_assist
    test_lunar_assist()
    return True


def step_single_trajectory(output_dir='data', use_horizons=False):
    """Step 5: Single-point trajectory solution."""
    print("\n" + "="*60)
    print("STEP 5: Single-Point Trajectory (Rules 13-18)")
    print("="*60)
    from src.horizons import jd_from_date
    from src.trajectory_solver import (
        compute_full_trajectory_2d, save_trajectory_json, save_trajectory_csv)

    # Use a sample date
    t0 = jd_from_date(2026, 6, 15)
    r_m = R_MOON + 5000
    r_p = 0.3 * AU

    result, summary = compute_full_trajectory_2d(
        t0, r_m, r_p, 'leading', use_horizons=use_horizons)

    os.makedirs(output_dir, exist_ok=True)
    save_trajectory_json(result, os.path.join(output_dir, 'trajectory_result.json'))
    save_trajectory_csv(result, os.path.join(output_dir, 'trajectory_result.csv'))

    return result


def step_annual_scan(output_dir='data', use_horizons=False, n_dates=None):
    """Step 6: Annual scan."""
    print("\n" + "="*60)
    print("STEP 6: Annual Scan (Rule 19)")
    print("="*60)
    from src.trajectory_scan import scan_annual

    if n_dates is None:
        n_dates = 5  # Quick mode

    results, optimal, best_result = scan_annual(
        use_horizons=use_horizons, n_dates=n_dates)
    return results, optimal, best_result


def step_sensitivity(output_dir='data', use_horizons=False):
    """Step 7: Sensitivity analysis."""
    print("\n" + "="*60)
    print("STEP 7: Sensitivity Analysis (Rules 20, 21)")
    print("="*60)
    from src.sensitivity import run_sensitivity_analysis
    from src.horizons import jd_from_date

    t0 = jd_from_date(2026, 6, 15)
    r_m = R_MOON + 5000
    r_p = 0.3 * AU

    return run_sensitivity_analysis(t0, r_m, r_p, use_horizons=use_horizons)


def step_extensions(output_dir='data', use_horizons=False):
    """Step 8: All extension modules."""
    print("\n" + "="*60)
    print("STEP 8: Extension Modules")
    print("="*60)
    from src.horizons import jd_from_date
    t0 = jd_from_date(2026, 6, 15)
    r_m = R_MOON + 5000
    r_p = 0.3 * AU

    # 3D extension (Rule 22)
    print("\n  --- 3D Extension (Rule 22) ---")
    from src.extension_3d import solve_3d_trajectory, plot_3d_trajectory
    result_3d, inc_effect = solve_3d_trajectory(t0, r_m, r_p)
    print(f"  3D Δv_total: {result_3d.delta_v_total:.4f} km/s")
    plot_3d_trajectory(t0, r_m, r_p, output_dir)

    # Differential corrector (Rule 23)
    print("\n  --- Differential Corrector (Rule 23) ---")
    from src.differential_corrector import (
        newton_raphson, lambert_universal, differential_correct_launch)
    corr_result = differential_correct_launch(r_p, r_m, t0, use_horizons)
    print(f"  Convergence: {corr_result['convergence']}")

    # Multi-assist (Rule 24)
    print("\n  --- Multi-Assist (Rule 24) ---")
    from src.multi_assist import analyze_multi_assist
    multi_result = analyze_multi_assist(t0, r_m, r_p, use_horizons=use_horizons)

    # GR correction (Rule 26)
    print("\n  --- GR Correction (Rule 26) ---")
    from src.gr_correction import analyze_gr_effect
    gr_result = analyze_gr_effect(r_p, output_dir)

    return True


def step_visualization(output_dir='data', scan_results=None,
                        sensitivity_results=None):
    """Step 9: Generate all visualizations."""
    print("\n" + "="*60)
    print("STEP 9: Visualization (Rule 22)")
    print("="*60)
    from src.visualization import generate_all_plots
    generate_all_plots(scan_results, sensitivity_results,
                        output_dir=output_dir)


def step_animation(output_dir='data'):
    """Step 10: Generate MP4 animation."""
    print("\n" + "="*60)
    print("STEP 10: Animation")
    print("="*60)
    from src.animation import run_animation
    run_animation(output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser(
        description='Rocket Trajectory Project - Complete Pipeline')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode (reduced computations)')
    parser.add_argument('--no-horizons', action='store_true',
                        help='Skip JPL Horizons queries')
    parser.add_argument('--skip-animation', action='store_true',
                        help='Skip MP4 animation generation')
    parser.add_argument('--output-dir', default='data',
                        help='Output directory for results')
    args = parser.parse_args()

    use_horizons = not args.no_horizons
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print("="*60)
    print("ROCKET TRAJECTORY OPTIMIZATION PROJECT")
    print("Earth → Moon (Gravity Assist) → Sun → Earth")
    print("Based on Qian Xuesen's Patched Conic Method")
    print("="*60)

    # Check Horizons
    horizons_available = check_horizons_available()
    if use_horizons and not horizons_available:
        print("\nNote: JPL Horizons not accessible (no internet). "
              "Using analytical ephemeris.")
        use_horizons = False

    # Step 1: Patched conic verification
    conic_result, conic_pass = step_patched_conic(output_dir)

    # Step 2: N-body test
    nbody_pass = step_nbody_test(output_dir)

    # Step 3: Ephemeris comparison (skip in quick mode or no horizons)
    if not args.quick and use_horizons:
        step_ephemeris_compare(output_dir, use_horizons)

    # Step 4: Lunar assist
    step_lunar_assist(output_dir)

    # Step 5: Single trajectory
    traj_result = step_single_trajectory(output_dir, use_horizons)

    # Step 6: Annual scan
    n_dates = 5 if args.quick else None
    scan_results, optimal, best_result = step_annual_scan(
        output_dir, use_horizons, n_dates)

    # Step 7: Sensitivity
    sens_results = step_sensitivity(output_dir, use_horizons)

    # Step 8: Extensions
    if not args.quick:
        step_extensions(output_dir, use_horizons)

    # Step 9: Visualization
    step_visualization(output_dir, scan_results, sens_results)

    # Step 10: Animation
    if not args.skip_animation:
        try:
            step_animation(output_dir)
        except Exception as e:
            print(f"  Animation skipped: {e}")

    # Final summary
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"Patched conic verification: {'PASS' if conic_pass else 'FAIL'}")
    print(f"N-body test:              {'PASS' if nbody_pass else 'FAIL'}")
    print(f"Optimal Δv_total:         {optimal.get('delta_v_total_star', 'N/A')}")
    print(f"Results saved to:         {output_dir}/")
    print(f"\nRun 'make pdf' to compile the report.")


if __name__ == '__main__':
    main()
