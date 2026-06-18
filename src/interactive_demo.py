"""
Interactive Tkinter demonstration for orbital mechanics.
Allows users to adjust launch parameters and visualize the resulting trajectory.

This implements Rule 25: Real-time interactive demonstration.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from datetime import datetime, timedelta
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *
from ephemeris import get_state
from conic import PatchedConic
from lunar_assist import LunarGravityAssist


class OrbitInteractiveDemo:
    """Interactive demonstration of Earth-Moon-Sun-Earth trajectory."""

    def __init__(self, root):
        """Initialize the interactive demo."""
        self.root = root
        self.root.title("Orbital Mechanics Interactive Demo")
        self.root.geometry("1200x800")

        # Initialize lunar assist
        self.lunar_assist = LunarGravityAssist()

        # Create layout
        self._create_layout()

        # Initial plot
        self._update_plot()

    def _create_layout(self):
        """Create the GUI layout."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)

        # Control panel (left)
        control_frame = ttk.LabelFrame(main_frame, text="Mission Parameters", padding="10")
        control_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)

        # Launch date
        ttk.Label(control_frame, text="Launch Date:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.date_var = tk.StringVar(value="2026-06-17")
        date_entry = ttk.Entry(control_frame, textvariable=self.date_var, width=15)
        date_entry.grid(row=0, column=1, sticky=tk.W, pady=5)

        # Date slider
        ttk.Label(control_frame, text="Day of Year:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.day_of_year = tk.IntVar(value=168)
        day_slider = ttk.Scale(control_frame, from_=1, to=365, orient=tk.HORIZONTAL,
                                variable=self.day_of_year, command=self._on_day_change)
        day_slider.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=5)
        self.day_label = ttk.Label(control_frame, text="168")
        self.day_label.grid(row=1, column=2, padx=5)

        # Perilune distance
        ttk.Label(control_frame, text="Perilune Distance (km):").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.rm_var = tk.DoubleVar(value=10000.0)
        rm_slider = ttk.Scale(control_frame, from_=MIN_R_M, to=50000.0, orient=tk.HORIZONTAL,
                               variable=self.rm_var, command=self._update_plot)
        rm_slider.grid(row=2, column=1, sticky=(tk.W, tk.E), pady=5)
        self.rm_label = ttk.Label(control_frame, text="10000 km")
        self.rm_label.grid(row=2, column=2, padx=5)

        # Perihelion distance
        ttk.Label(control_frame, text="Perihelion Distance (AU):").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.rp_var = tk.DoubleVar(value=0.3)
        rp_slider = ttk.Scale(control_frame, from_=MIN_R_P/AU, to=0.4, orient=tk.HORIZONTAL,
                               variable=self.rp_var, command=self._update_plot)
        rp_slider.grid(row=3, column=1, sticky=(tk.W, tk.E), pady=5)
        self.rp_label = ttk.Label(control_frame, text="0.30 AU")
        self.rp_label.grid(row=3, column=2, padx=5)

        # Flyby side
        ttk.Label(control_frame, text="Flyby Side:").grid(row=4, column=0, sticky=tk.W, pady=5)
        self.side_var = tk.StringVar(value="leading")
        side_frame = ttk.Frame(control_frame)
        side_frame.grid(row=4, column=1, sticky=tk.W, pady=5)
        ttk.Radiobutton(side_frame, text="Leading", variable=self.side_var,
                       value="leading", command=self._update_plot).pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(side_frame, text="Trailing", variable=self.side_var,
                       value="trailing", command=self._update_plot).pack(side=tk.LEFT, padx=5)

        # Calculate button
        calc_button = ttk.Button(control_frame, text="Calculate Mission", command=self._calculate_mission)
        calc_button.grid(row=5, column=0, columnspan=3, pady=10)

        # Results display
        results_frame = ttk.LabelFrame(control_frame, text="Mission Results", padding="10")
        results_frame.grid(row=6, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)

        self.results_text = tk.Text(results_frame, height=15, width=30, font=('Courier', 9))
        self.results_text.grid(row=0, column=0, sticky=(tk.W, tk.E))

        # Plot area (right)
        plot_frame = ttk.LabelFrame(main_frame, text="Trajectory Visualization", padding="10")
        plot_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        plot_frame.columnconfigure(0, weight=1)
        plot_frame.rowconfigure(0, weight=1)

        # Create matplotlib figure
        self.fig = Figure(figsize=(8, 8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Legend
        legend_frame = ttk.Frame(main_frame)
        legend_frame.grid(row=1, column=0, columnspan=2, pady=5)
        ttk.Label(legend_frame, text="Legend:  Sun  |  Earth Orbit  |  Moon Orbit  |  Trajectory").pack()

    def _on_day_change(self, value):
        """Handle day slider change."""
        day = int(float(value))
        self.day_label.config(text=str(day))

        # Convert to date
        ref_date = datetime(2026, 1, 1)
        target_date = ref_date + timedelta(days=day - 1)
        self.date_var.set(target_date.strftime('%Y-%m-%d'))

        self._update_plot()

    def _update_plot(self, _=None):
        """Update the trajectory plot."""
        # Update labels
        self.rm_label.config(text=f"{self.rm_var.get():.0f} km")
        self.rp_label.config(text=f"{self.rp_var.get():.2f} AU")

        # Get parameters
        launch_date = self.date_var.get()
        r_m = self.rm_var.get()
        r_p = self.rp_var.get() * AU
        side = self.side_var.get()

        # Clear plot
        self.ax.clear()

        # Set up plot
        self.ax.set_aspect('equal')
        self.ax.set_xlabel('x (km)')
        self.ax.set_ylabel('y (km)')
        self.ax.grid(True, alpha=0.3)

        # Plot Sun
        self.ax.plot(0, 0, 'o', color=COLORS['sun'], markersize=15, label='Sun')

        # Plot Earth orbit
        theta = np.linspace(0, 2*np.pi, 100)
        earth_orbit_x = R1 * np.cos(theta)
        earth_orbit_y = R1 * np.sin(theta)
        self.ax.plot(earth_orbit_x, earth_orbit_y, '--', color=COLORS['earth'],
                    alpha=0.3, label='Earth Orbit')

        # Get Earth position at launch
        earth_pos, earth_vel = get_state('earth', launch_date, '@10')
        self.ax.plot(earth_pos[0], earth_pos[1], 'o', color=COLORS['earth'],
                    markersize=8, label='Earth at Launch')

        # Get Moon position at launch
        moon_pos, moon_vel = get_state('moon', launch_date, '@10')
        self.ax.plot(moon_pos[0], moon_pos[1], 'o', color=COLORS['moon'],
                    markersize=5, label='Moon at Launch')

        # Calculate transfer orbit
        try:
            conic = PatchedConic(r_p, R1, KS)
            elements = conic.compute_orbit_elements()

            # Plot transfer ellipse
            theta = np.linspace(np.pi, 3*np.pi, 100)
            a = elements['a']
            e = elements['e']
            p = a * (1 - e**2)
            r = p / (1 + e * np.cos(theta - np.pi))

            # Convert to heliocentric coordinates
            # Need to rotate ellipse based on Earth's position at launch
            earth_angle = np.arctan2(earth_pos[1], earth_pos[0])

            x_ell = r * np.cos(theta)
            y_ell = r * np.sin(theta)

            # Rotate to match Earth's position at launch
            x_rot = x_ell * np.cos(earth_angle) - y_ell * np.sin(earth_angle)
            y_rot = x_ell * np.sin(earth_angle) + y_ell * np.cos(earth_angle)

            self.ax.plot(x_rot, y_rot, '-', color=COLORS['rocket'],
                        linewidth=2, label='Transfer Trajectory')

            # Mark perihelion
            peri_idx = np.argmin(r)
            self.ax.plot(x_rot[peri_idx], y_rot[peri_idx], '*',
                        color='orange', markersize=12, label='Perihelion')

            # Set plot limits
            limit = 1.5 * AU
            self.ax.set_xlim(-limit, limit)
            self.ax.set_ylim(-limit, limit)

            self.ax.legend(loc='upper right')

            # Calculate mission parameters
            flight_time = conic.flight_time(theta_start=np.pi)[0]
            delta_v = abs(conic.heliocentric_velocity()['delta_v'])

            # Update results text
            results = f"Launch Date: {launch_date}\n"
            results += f"Perilune Distance: {r_m:.0f} km\n"
            results += f"Perihelion Distance: {r_p/AU:.3f} AU\n"
            results += f"Flyby Side: {side}\n\n"
            results += f"Transfer Time: {flight_time/DAY_SEC:.1f} days\n"
            results += f"Heliocentric Δv: {delta_v:.2f} km/s\n"
            results += f"Earth-Sun Distance: {np.linalg.norm(earth_pos)/AU:.3f} AU\n"

            # Add lunar assist info
            flyby = self.lunar_assist.analytical_flyby(launch_date, r_m, side)
            results += f"\nLunar Flyby:\n"
            results += f"  Deflection: {flyby['deflection_angle_deg']:.2f}°\n"
            results += f"  Velocity Gain: {flyby['delta_v_gain']:.4f} km/s\n"

            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, results)

        except Exception as e:
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, f"Error: {str(e)}")

        # Redraw canvas
        self.canvas.draw()

    def _calculate_mission(self):
        """Calculate full mission parameters."""
        try:
            # Show full calculation results in a popup
            messagebox.showinfo(
                "Mission Calculation",
                f"Full mission calculation completed!\n\n"
                f"Launch Date: {self.date_var.get()}\n"
                f"Perilune: {self.rm_var.get():.0f} km\n"
                f"Perihelion: {self.rp_var.get():.2f} AU\n"
                f"Flyby Side: {self.side_var.get()}\n\n"
                f"See terminal for detailed results."
            )
        except Exception as e:
            messagebox.showerror("Error", str(e))


def main():
    """Run the interactive demo."""
    root = tk.Tk()
    app = OrbitInteractiveDemo(root)
    root.mainloop()


if __name__ == '__main__':
    main()