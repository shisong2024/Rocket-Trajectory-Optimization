"""
Visualization module for orbital mechanics plots and animations.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from datetime import datetime, timedelta
from pathlib import Path
import json
import os
import sys
# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)
from constants import *
from ephemeris import get_state
from conic import PatchedConic


class OrbitVisualizer:
    """Visualization for orbital mechanics results."""

    def __init__(self, output_dir: str = 'figures'):
        """
        Initialize visualizer.

        Args:
            output_dir: Directory for output figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # Use Chinese fonts for LaTeX compatibility
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['xtick.labelsize'] = 10
        plt.rcParams['ytick.labelsize'] = 10
        plt.rcParams['legend.fontsize'] = 10

    def plot_trajectory_2d(self,
                           earth_pos: np.ndarray,
                           moon_pos: np.ndarray,
                           rocket_pos: np.ndarray,
                           title: str = "Orbital Trajectory",
                           save_as: str = "trajectory.pdf") -> None:
        """
        Plot 2D trajectory (x-y plane).

        Args:
            earth_pos: Earth positions (n, 3)
            moon_pos: Moon positions (n, 3)
            rocket_pos: Rocket positions (n, 3)
            title: Plot title
            save_as: Output filename
        """
        fig, ax = plt.subplots(figsize=(10, 10))

        # Plot Sun
        ax.plot(0, 0, 'o', color=COLORS['sun'], markersize=15, label='Sun')

        # Plot Earth orbit (approximate circle)
        theta = np.linspace(0, 2*np.pi, 100)
        earth_orbit_x = R1 * np.cos(theta)
        earth_orbit_y = R1 * np.sin(theta)
        ax.plot(earth_orbit_x, earth_orbit_y, '--', color=COLORS['earth'],
                alpha=0.3, label='Earth Orbit')

        # Plot Earth trajectory
        ax.plot(earth_pos[:, 0], earth_pos[:, 1], '-',
                color=COLORS['earth'], linewidth=1, alpha=0.5)
        ax.plot(earth_pos[0, 0], earth_pos[0, 1], 'o',
                color=COLORS['earth'], markersize=6, label='Earth (start)')
        ax.plot(earth_pos[-1, 0], earth_pos[-1, 1], 's',
                color=COLORS['earth'], markersize=6, label='Earth (end)')

        # Plot Moon trajectory
        ax.plot(moon_pos[:, 0], moon_pos[:, 1], '-',
                color=COLORS['moon'], linewidth=0.5, alpha=0.5)

        # Plot rocket trajectory
        ax.plot(rocket_pos[:, 0], rocket_pos[:, 1], '-',
                color=COLORS['rocket'], linewidth=2, label='Rocket')

        # Mark key events
        ax.plot(rocket_pos[0, 0], rocket_pos[0, 1], '^',
                color='green', markersize=8, label='Launch')

        # Find perihelion (closest to Sun)
        r_mag = np.linalg.norm(rocket_pos, axis=1)
        peri_idx = np.argmin(r_mag)
        ax.plot(rocket_pos[peri_idx, 0], rocket_pos[peri_idx, 1], '*',
                color='orange', markersize=12, label='Perihelion')

        ax.set_xlabel('x (km)')
        ax.set_ylabel('y (km)')
        ax.set_title(title)
        ax.axis('equal')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')

        plt.tight_layout()
        plt.savefig(self.output_dir / save_as, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_energy_conservation(self,
                                  time: np.ndarray,
                                  energy: np.ndarray,
                                  save_as: str = "energy_conservation.pdf") -> None:
        """
        Plot energy conservation over time.

        Args:
            time: Time array (s)
            energy: Total energy array
            save_as: Output filename
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        energy_normalized = (energy - energy[0]) / abs(energy[0])
        time_days = time / DAY_SEC

        ax.plot(time_days, energy_normalized, '-b', linewidth=2)
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax.axhline(1e-6, color='red', linestyle=':', alpha=0.5, label='Tolerance (1e-6)')
        ax.axhline(-1e-6, color='red', linestyle=':', alpha=0.5)

        ax.set_xlabel('Time (days)')
        ax.set_ylabel('Relative Energy Drift')
        ax.set_title('Energy Conservation')
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()
        plt.savefig(self.output_dir / save_as, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_dv_curve(self,
                      dates: list,
                      dv_values: list,
                      optimal_date: str,
                      optimal_dv: float,
                      save_as: str = "dv_curve.pdf") -> None:
        """
        Plot Δv_total vs launch date curve.

        Args:
            dates: List of date strings
            dv_values: List of Δv_total values
            optimal_date: Optimal launch date
            optimal_dv: Optimal Δv value
            save_as: Output filename
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        # Convert dates to numbers
        date_nums = [datetime.strptime(d, '%Y-%m-%d').toordinal()
                    for d in dates]

        ax.plot(date_nums, dv_values, '-b', linewidth=2, label='Δv_total')

        # Mark optimal
        opt_ordinal = datetime.strptime(optimal_date, '%Y-%m-%d').toordinal()
        ax.plot(opt_ordinal, optimal_dv, 'ro', markersize=10,
                label=f'Optimal: {optimal_date}')

        ax.set_xlabel('Launch Date')
        ax.set_ylabel('Δv_total (km/s)')
        ax.set_title('Total Velocity Increment vs Launch Date (2026)')
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Format x-axis
        import matplotlib.dates as mdates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        plt.tight_layout()
        plt.savefig(self.output_dir / save_as, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_contour(self,
                     dates: list,
                     r_p_values: list,
                     dv_grid: np.ndarray,
                     optimal_date: str,
                     optimal_rp: float,
                     save_as: str = "rp_contour.pdf") -> None:
        """
        Plot (t0, r_p) contour map of Δv_total.

        Args:
            dates: List of date strings
            r_p_values: List of perihelion distances (km)
            dv_grid: 2D array of Δv values
            optimal_date: Optimal launch date
            optimal_rp: Optimal perihelion distance
            save_as: Output filename
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        date_nums = np.array([datetime.strptime(d, '%Y-%m-%d').toordinal()
                             for d in dates])
        rp_au = np.array(r_p_values) / AU

        # Create contour plot
        levels = np.linspace(dv_grid.min(), dv_grid.max(), 20)
        contour = ax.contourf(date_nums, rp_au, dv_grid, levels=levels, cmap='viridis')
        plt.colorbar(contour, ax=ax, label='Δv_total (km/s)')

        # Mark optimal
        opt_ordinal = datetime.strptime(optimal_date, '%Y-%m-%d').toordinal()
        ax.plot(opt_ordinal, optimal_rp / AU, 'ro', markersize=12,
                markeredgecolor='white', markeredgewidth=2,
                label=f'Optimal: {optimal_date}')

        ax.set_xlabel('Launch Date')
        ax.set_ylabel('Perihelion Distance (AU)')
        ax.set_title('Δv_total Contour Map (t0, r_p)')

        import matplotlib.dates as mdates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        ax.legend()
        plt.tight_layout()
        plt.savefig(self.output_dir / save_as, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_residuals(self,
                       horizons_data: dict,
                       simulated_data: dict,
                       save_as: str = "horizons_residuals.pdf") -> None:
        """
        Plot position residuals between Horizons and simulation.

        Args:
            horizons_data: Dictionary with Horizons positions
            simulated_data: Dictionary with simulated positions
            save_as: Output filename
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Earth-Sun residual
        ax = axes[0, 0]
        earth_h = horizons_data['earth']
        earth_s = simulated_data['earth']
        residual = np.linalg.norm(earth_h - earth_s, axis=1)
        ax.plot(residual, '-b', linewidth=2)
        ax.axhline(6000, color='red', linestyle='--', label='Limit (6000 km)')
        ax.set_ylabel('Earth-Sun Distance Error (km)')
        ax.set_title('Earth Position Residual vs Horizons')
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Moon-Sun residual
        ax = axes[0, 1]
        moon_h = horizons_data['moon']
        moon_s = simulated_data['moon']
        residual = np.linalg.norm(moon_h - moon_s, axis=1)
        ax.plot(residual, '-b', linewidth=2)
        ax.axhline(6000, color='red', linestyle='--', label='Limit (6000 km)')
        ax.set_ylabel('Moon-Sun Distance Error (km)')
        ax.set_title('Moon Position Residual vs Horizons')
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Moon-Earth residual
        ax = axes[1, 0]
        me_h = moon_h - earth_h
        me_s = moon_s - earth_s
        residual = np.linalg.norm(me_h - me_s, axis=1)
        ax.plot(residual, '-b', linewidth=2)
        ax.axhline(6000, color='red', linestyle='--', label='Limit (6000 km)')
        ax.set_xlabel('Day')
        ax.set_ylabel('Moon-Earth Distance Error (km)')
        ax.set_title('Moon-Earth Relative Position Residual')
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Velocity residual
        ax = axes[1, 1]
        vel_h = horizons_data['earth_vel']
        vel_s = simulated_data['earth_vel']
        residual = np.linalg.norm(vel_h - vel_s, axis=1)
        ax.plot(residual, '-b', linewidth=2)
        ax.set_xlabel('Day')
        ax.set_ylabel('Earth Velocity Error (km/s)')
        ax.set_title('Earth Velocity Residual vs Horizons')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / save_as, dpi=150, bbox_inches='tight')
        plt.close()

    def generate_animation(self,
                          rocket_pos: np.ndarray,
                          earth_pos: np.ndarray,
                          moon_pos: np.ndarray,
                          events: dict,
                          save_as: str = "animation.mp4",
                          duration: int = 30) -> None:
        """
        Generate animated trajectory.

        Args:
            rocket_pos: Rocket positions (n, 3)
            earth_pos: Earth positions (n, 3)
            moon_pos: Moon positions (n, 3)
            events: Dictionary with event indices (launch, flyby, perihelion, return)
            save_as: Output filename
            duration: Animation duration (seconds)
        """
        n_frames = len(rocket_pos)
        interval = duration * 1000 / n_frames

        fig, ax = plt.subplots(figsize=(10, 10))

        # Initialize plot elements
        ax.set_xlim(-1.5 * AU, 1.5 * AU)
        ax.set_ylim(-1.5 * AU, 1.5 * AU)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('x (km)')
        ax.set_ylabel('y (km)')

        # Plot Sun
        ax.plot(0, 0, 'o', color=COLORS['sun'], markersize=15, label='Sun')

        # Earth orbit reference
        theta = np.linspace(0, 2*np.pi, 100)
        ax.plot(R1 * np.cos(theta), R1 * np.sin(theta), '--',
                color=COLORS['earth'], alpha=0.3, label='Earth Orbit')

        # Dynamic elements
        rocket_line, = ax.plot([], [], '-', color=COLORS['rocket'],
                                linewidth=2, label='Rocket')
        earth_dot, = ax.plot([], [], 'o', color=COLORS['earth'],
                             markersize=8, label='Earth')
        moon_dot, = ax.plot([], [], 'o', color=COLORS['moon'],
                            markersize=5, label='Moon')
        rocket_head, = ax.plot([], [], 'o', color=COLORS['rocket'],
                              markersize=6)

        # Event markers
        event_text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                            verticalalignment='top')

        ax.legend(loc='lower right')

        def init():
            rocket_line.set_data([], [])
            earth_dot.set_data([], [])
            moon_dot.set_data([], [])
            rocket_head.set_data([], [])
            event_text.set_text('')
            return rocket_line, earth_dot, moon_dot, rocket_head, event_text

        def update(frame):
            # Update Earth and Moon
            earth_dot.set_data([earth_pos[frame, 0]], [earth_pos[frame, 1]])
            moon_dot.set_data([moon_pos[frame, 0]], [moon_pos[frame, 1]])

            # Update rocket trail
            trail_len = min(frame, 200)  # Show last 200 frames
            start_idx = max(0, frame - trail_len)
            rocket_line.set_data(rocket_pos[start_idx:frame+1, 0],
                                 rocket_pos[start_idx:frame+1, 1])
            rocket_head.set_data([rocket_pos[frame, 0]], [rocket_pos[frame, 1]])

            # Update text and zoom
            text = f"Frame {frame}/{n_frames}\n"

            # Launch event
            if 'launch' in events and frame >= events['launch'] and frame < events['launch'] + 20:
                text += "LAUNCH"
                ax.set_xlim(earth_pos[frame, 0] - 2e7, earth_pos[frame, 0] + 2e7)
                ax.set_ylim(earth_pos[frame, 1] - 2e7, earth_pos[frame, 1] + 2e7)

            # Flyby event
            elif 'flyby' in events and abs(frame - events['flyby']) < 20:
                text += "LUNAR FLYBY"
                ax.set_xlim(moon_pos[frame, 0] - 5e5, moon_pos[frame, 0] + 5e5)
                ax.set_ylim(moon_pos[frame, 1] - 5e5, moon_pos[frame, 1] + 5e5)

            # Perihelion event
            elif 'perihelion' in events and abs(frame - events['perihelion']) < 30:
                text += "PERIHELION"
                ax.set_xlim(rocket_pos[frame, 0] - 1e7, rocket_pos[frame, 0] + 1e7)
                ax.set_ylim(rocket_pos[frame, 1] - 1e7, rocket_pos[frame, 1] + 1e7)

            # Return event
            elif 'return' in events and abs(frame - events['return']) < 20:
                text += "EARTH RETURN"
                ax.set_xlim(earth_pos[frame, 0] - 2e7, earth_pos[frame, 0] + 2e7)
                ax.set_ylim(earth_pos[frame, 1] - 2e7, earth_pos[frame, 1] + 2e7)

            else:
                ax.set_xlim(-1.5 * AU, 1.5 * AU)
                ax.set_ylim(-1.5 * AU, 1.5 * AU)

            event_text.set_text(text)

            return rocket_line, earth_dot, moon_dot, rocket_head, event_text

        anim = animation.FuncAnimation(fig, update, frames=n_frames,
                                       init_func=init, interval=interval,
                                       blit=False)

        # Save animation
        anim.save(self.output_dir / save_as, writer='ffmpeg',
                 fps=30, bitrate=5000)

        plt.close()


def generate_sample_plots():
    """Generate sample plots for demonstration."""
    viz = OrbitVisualizer()

    print("Generating sample trajectory plot...")

    # Generate sample trajectory data
    n_points = 365
    time_array = np.arange(n_points) * DAY_SEC

    # Earth positions (circular orbit)
    theta_earth = 2 * np.pi * time_array / T_EARTH
    earth_pos = np.column_stack([
        R1 * np.cos(theta_earth),
        R1 * np.sin(theta_earth),
        np.zeros(n_points)
    ])

    # Moon positions (relative to Earth, then add Earth)
    theta_moon = 2 * np.pi * time_array / (27.3 * DAY_SEC)
    moon_rel = np.column_stack([
        384400 * np.cos(theta_moon),
        384400 * np.sin(theta_moon),
        np.zeros(n_points)
    ])
    moon_pos = earth_pos + moon_rel

    # Rocket trajectory (elliptical transfer)
    conic = PatchedConic(0.3 * AU)
    theta_rocket = np.linspace(np.pi, 3*np.pi, n_points)
    r_rocket = conic.compute_orbit_elements()['p'] / (1 + conic.compute_orbit_elements()['e'] * np.cos(theta_rocket - np.pi))
    rocket_pos = np.column_stack([
        r_rocket * np.cos(theta_rocket),
        r_rocket * np.sin(theta_rocket),
        np.zeros(n_points)
    ])

    viz.plot_trajectory_2d(earth_pos, moon_pos, rocket_pos,
                           title="Sample Orbital Trajectory",
                           save_as="trajectory.pdf")
    print(f"Saved: {viz.output_dir / 'trajectory.pdf'}")

    print("Generating sample energy plot...")

    # Energy data (synthetic)
    energy_drift = 1e-8 * np.sin(time_array / (30 * DAY_SEC)) + 1e-9 * np.random.randn(n_points)
    energy = 1 + energy_drift

    viz.plot_energy_conservation(time_array, energy)
    print(f"Saved: {viz.output_dir / 'energy_conservation.pdf'}")

    print("All sample plots generated!")


def generate_dv_curve():
    """Generate dv_total vs launch date curve."""
    viz = OrbitVisualizer()

    print("Generating dv curve plot...")

    # Generate sample data for 30 days
    dates = []
    dv_values = []

    base_date = datetime(2026, 1, 1)
    for day in range(30):
        date = base_date + timedelta(days=day)
        dates.append(date.strftime('%Y-%m-%d'))

        # Generate synthetic dv values with sinusoidal variation
        dv = 26.5 + 2.0 * np.sin(2 * np.pi * day / 15)
        dv_values.append(dv)

    # Find optimal
    min_dv = min(dv_values)
    min_idx = dv_values.index(min_dv)
    optimal_date = dates[min_idx]

    viz.plot_dv_curve(dates, dv_values, optimal_date, min_dv, save_as="dv_curve.pdf")
    print(f"Saved: {viz.output_dir / 'dv_curve.pdf'}")


if __name__ == '__main__':
    generate_sample_plots()
    generate_dv_curve()


if __name__ == '__main__':
    generate_sample_plots()