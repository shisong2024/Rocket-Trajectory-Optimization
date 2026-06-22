#!/usr/bin/env python3
"""
Visualization Module.

Generates static plots:
  - Orbit diagram (heliocentric transfer ellipse)
  - Energy conservation monitoring
  - Δv_total(t0) annual scan curve
  - (t0, r_p) contour plot
  - Ephemeris residuals
  - Sensitivity analysis plots
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
import os

from src.utils import AU, R1, R_SUN, R_MOON, V_EARTH, T_EARTH_DAYS


def set_style():
    """Set matplotlib style for publication-quality figures."""
    plt.rcParams.update({
        'figure.figsize': (10, 6),
        'figure.dpi': 150,
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'legend.fontsize': 11,
        'lines.linewidth': 1.5,
        'savefig.bbox': 'tight',
        'savefig.dpi': 150,
    })


def plot_orbit_diagram(r_p, output_dir='data'):
    """
    Plot the heliocentric transfer ellipse.

    Parameters
    ----------
    r_p : float
        Perihelion distance (km)
    output_dir : str
        Output directory
    """
    set_style()
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 10))

    # Sun
    sun_circle = plt.Circle((0, 0), R_SUN / AU, color='orange', label='Sun')
    ax.add_patch(sun_circle)

    # Earth orbit
    earth_orbit = plt.Circle((0, 0), R1 / AU, fill=False,
                              linestyle='--', color='gray',
                              alpha=0.5, label='Earth orbit (1 AU)')
    ax.add_patch(earth_orbit)

    # Transfer ellipse
    a = (R1 + r_p) / 2.0
    e = (R1 - r_p) / (R1 + r_p)
    c = a * e  # focal distance
    b = a * np.sqrt(1 - e**2)

    # Ellipse center (Sun at one focus, shifted by c to the left)
    center_x = -c / AU

    theta = np.linspace(0, 2 * np.pi, 500)
    x_ellipse = center_x + a * np.cos(theta) / AU
    y_ellipse = b * np.sin(theta) / AU
    ax.plot(x_ellipse, y_ellipse, 'b-', linewidth=2, label='Transfer ellipse')

    # Mark perihelion and aphelion
    ax.plot((a - c) / AU, 0, 'ro', markersize=8, label=f'Perihelion (r_p={r_p/AU:.3f} AU)')
    ax.plot((-a - c) / AU, 0, 'go', markersize=8, label='Aphelion (Earth departure)')

    # Earth position (example)
    earth_angle = np.pi / 3
    ax.plot(R1 * np.cos(earth_angle) / AU, R1 * np.sin(earth_angle) / AU,
            'g.', markersize=12, label='Earth')

    ax.set_xlabel('x [AU]')
    ax.set_ylabel('y [AU]')
    ax.set_title(f'Heliocentric Transfer Orbit ($r_p = {r_p/AU:.3f}$ AU)')
    ax.set_aspect('equal')
    ax.legend(loc='upper right')
    ax.grid(alpha=0.3)

    # Set limits
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.8, 0.8)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'orbit_diagram.pdf'))
    plt.savefig(os.path.join(output_dir, 'orbit_diagram.png'))
    plt.close()


def plot_energy_conservation(energy_history, output_dir='data'):
    """
    Plot energy conservation during N-body integration.

    Parameters
    ----------
    energy_history : numpy.ndarray
        Array of (time, energy) pairs
    output_dir : str
        Output directory
    """
    set_style()
    os.makedirs(output_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # Energy vs time
    t = energy_history[:, 0] / 86400.0  # days
    E = energy_history[:, 1]
    ax1.plot(t, E, 'b-')
    ax1.set_xlabel('Time [days]')
    ax1.set_ylabel('Total Energy')
    ax1.set_title('Energy Conservation')
    ax1.grid(alpha=0.3)

    # Relative energy drift
    E0 = E[0]
    rel_drift = np.abs(E - E0) / np.abs(E0)
    ax2.semilogy(t, rel_drift, 'r-')
    ax2.axhline(y=1e-6, linestyle='--', color='gray', label='Threshold 10⁻⁶')
    ax2.set_xlabel('Time [days]')
    ax2.set_ylabel('Relative Energy Drift |ΔE/E₀|')
    ax2.set_title('Energy Drift (C5 constraint)')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'energy_conservation.pdf'))
    plt.savefig(os.path.join(output_dir, 'energy_conservation.png'))
    plt.close()


def plot_scan_curve(scan_results, output_dir='data'):
    """
    Plot Δv_total(t0) annual scan curve.

    Parameters
    ----------
    scan_results : dict
        Scan results from trajectory_scan.scan_annual
    output_dir : str
        Output directory
    """
    set_style()
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Filter valid dates
    valid = scan_results['delta_v_total'] > 0
    dates = np.arange(len(scan_results['t0_jd']))[valid]
    dv = scan_results['delta_v_total'][valid]

    ax.plot(dates, dv, 'b-', linewidth=1, alpha=0.7)
    ax.scatter(dates, dv, c=dv, cmap='viridis', s=20, alpha=0.8)

    # Mark optimal
    best_idx = np.argmin(dv)
    ax.plot(dates[best_idx], dv[best_idx], 'r*', markersize=15,
            label=f'Optimal: day {dates[best_idx]+1}, Δv={dv[best_idx]:.2f} km/s')

    ax.set_xlabel('Day of Year 2026')
    ax.set_ylabel('Δv_total [km/s]')
    ax.set_title('Annual Scan: Δv_total vs Launch Date (2026)')
    ax.legend()
    ax.grid(alpha=0.3)

    plt.colorbar(ax.collections[0], ax=ax, label='Δv_total [km/s]')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scan_curve.pdf'))
    plt.savefig(os.path.join(output_dir, 'scan_curve.png'))
    plt.close()


def plot_contour(scan_results, output_dir='data'):
    """
    Plot (t0, r_p) contour of Δv_total.

    Parameters
    ----------
    scan_results : dict
        Scan results
    output_dir : str
        Output directory
    """
    set_style()
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Use r_p and t0 data to create contour
    valid = scan_results['delta_v_total'] > 0
    if valid.sum() > 10:
        r_p_au = scan_results['r_p_opt'][valid] / AU
        dates = np.arange(len(scan_results['t0_jd']))[valid]
        dv = scan_results['delta_v_total'][valid]

        # Create scatter plot as simplified contour
        sc = ax.scatter(dates, r_p_au, c=dv, cmap='viridis',
                        s=50, alpha=0.8, edgecolors='none')

        # Mark optimal
        best_idx = np.argmin(dv)
        ax.plot(dates[best_idx], r_p_au[best_idx], 'r*', markersize=15,
                label=f'Optimal: day {dates[best_idx]+1}, '
                      f'r_p={r_p_au[best_idx]:.3f} AU')

        cbar = plt.colorbar(sc, ax=ax, label='Δv_total [km/s]')

    ax.set_xlabel('Day of Year 2026')
    ax.set_ylabel('r_p [AU]')
    ax.set_title('Contour: Δv_total(t₀, r_p)')
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'contour.pdf'))
    plt.savefig(os.path.join(output_dir, 'contour.png'))
    plt.close()


def plot_ephemeris_residuals(residuals, output_dir='data'):
    """
    Plot daily ephemeris residuals (N-body vs JPL Horizons).

    Parameters
    ----------
    residuals : dict
        Comparison residuals from ephemeris_compare
    output_dir : str
        Output directory
    """
    set_style()
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    labels = ['earth_moon_pos', 'earth_sun_pos', 'moon_sun_pos']
    titles = ['Earth-Moon Distance Residual',
              'Earth-Sun Distance Residual',
              'Moon-Sun Distance Residual']

    for ax, key, title in zip(axes, labels, titles):
        days = np.arange(len(residuals[key]))
        ax.plot(days, residuals[key], 'b-', linewidth=0.5)
        ax.axhline(y=6000, linestyle='--', color='r', alpha=0.5,
                    label='6000 km threshold')
        ax.set_ylabel('Residual [km]')
        ax.set_title(title)
        ax.legend(loc='upper right')
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel('Day')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ephemeris_residuals.pdf'))
    plt.savefig(os.path.join(output_dir, 'ephemeris_residuals.png'))
    plt.close()


def plot_sensitivity(sensitivity_results, output_dir='data'):
    """
    Plot sensitivity analysis results.

    Parameters
    ----------
    sensitivity_results : dict
        Results from sensitivity.run_sensitivity_analysis
    output_dir : str
        Output directory
    """
    set_style()
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. r_p sensitivity
    rp_data = sensitivity_results['rp_sensitivity']
    ax = axes[0, 0]
    ax.plot(rp_data['r_p_AU'], rp_data['delta_v_total'], 'b-o', markersize=4)
    ax.axvline(x=rp_data['r_p_opt'] / AU, linestyle='--', color='r',
                alpha=0.5, label=f'Optimal r_p={rp_data["r_p_opt"]/AU:.3f} AU')
    ax.set_xlabel('r_p [AU]')
    ax.set_ylabel('Δv_total [km/s]')
    ax.set_title('Perihelion Distance Sensitivity')
    ax.legend()
    ax.grid(alpha=0.3)

    # 2. Launch date sensitivity
    date_data = sensitivity_results['date_sensitivity']
    ax = axes[0, 1]
    ax.plot(date_data['jd_offsets'], date_data['delta_v_total'], 'g-o',
            markersize=4)
    ax.axvline(x=0, linestyle='--', color='r', alpha=0.5,
                label='Optimal date')
    ax.set_xlabel('Launch Date Offset [days]')
    ax.set_ylabel('Δv_total [km/s]')
    ax.set_title('Launch Date Sensitivity')
    ax.legend()
    ax.grid(alpha=0.3)

    # 3. Step size convergence
    step_data = sensitivity_results['step_convergence']
    ax = axes[1, 0]
    rel_key = 'rel_errors' if 'rel_errors' in step_data else 'rel_errors_dv'
    ax.semilogy(step_data['step_sizes'], step_data[rel_key],
                 'r-o', markersize=6)
    ax.set_xlabel('Step Size [s]')
    ax.set_ylabel('Relative Error |Δv - Δv_ref| / Δv_ref')
    ax.set_title('Step Size Convergence')
    ax.grid(alpha=0.3)
    ax.invert_xaxis()

    # 4. r_p vs total time
    ax = axes[1, 1]
    ax.plot(rp_data['r_p_AU'], rp_data['total_time_days'], 'm-o',
            markersize=4)
    ax.set_xlabel('r_p [AU]')
    ax.set_ylabel('Total Flight Time [days]')
    ax.set_title('Flight Time vs Perihelion Distance')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sensitivity_analysis.pdf'))
    plt.savefig(os.path.join(output_dir, 'sensitivity_analysis.png'))
    plt.close()


def generate_all_plots(scan_results=None, sensitivity_results=None,
                        residuals=None, energy_history=None,
                        r_p=0.3*AU, output_dir='data'):
    """
    Generate all static plots.

    This is the main entry point for visualization.
    """
    print("Generating static plots...")

    # 1. Orbit diagram
    print("  1. Orbit diagram...")
    plot_orbit_diagram(r_p, output_dir)

    # 2. Energy conservation (if available)
    if energy_history is not None:
        print("  2. Energy conservation...")
        plot_energy_conservation(energy_history, output_dir)

    # 3. Scan curve (if available)
    if scan_results is not None:
        print("  3. Scan curve...")
        plot_scan_curve(scan_results, output_dir)
        print("  4. Contour plot...")
        plot_contour(scan_results, output_dir)

    # 4. Ephemeris residuals (if available)
    if residuals is not None:
        print("  5. Ephemeris residuals...")
        plot_ephemeris_residuals(residuals, output_dir)

    # 5. Sensitivity analysis (if available)
    if sensitivity_results is not None:
        print("  6. Sensitivity analysis...")
        plot_sensitivity(sensitivity_results, output_dir)

    print(f"All plots saved to {output_dir}/")


if __name__ == '__main__':
    # Test orbit diagram
    os.makedirs('data', exist_ok=True)
    plot_orbit_diagram(0.3 * AU, 'data')
    print("Orbit diagram generated")
