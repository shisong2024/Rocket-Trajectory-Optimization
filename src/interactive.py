#!/usr/bin/env python3
"""
Interactive Trajectory Demo (Rule 25).

Tkinter-based interactive GUI for exploring the rocket trajectory.
Users can adjust:
  - Launch date (slider: day of year 1-365)
  - Moon closest approach r_m (slider)
  - Perihelion distance r_p (slider)
  - Flyby direction (leading/trailing radio buttons)

The orbit plot updates in real-time showing the trajectory change.
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import tkinter as tk
from tkinter import ttk
import threading

from src.utils import AU, R1, R_SUN, R_MOON, R_SOI_MOON, V_EARTH
from src.horizons import jd_from_date


class TrajectoryInteractiveApp:
    """Interactive Tkinter app for trajectory exploration."""

    def __init__(self, root):
        self.root = root
        self.root.title("Rocket Trajectory Interactive Explorer")
        self.root.geometry("1400x900")

        # Default parameters
        self.t0_jd = jd_from_date(2026, 6, 15)
        self.r_m = R_MOON + 5000.0  # km
        self.r_p = 0.3 * AU  # km
        self.side = 'leading'

        # Computation flag
        self.computing = False
        self.result = None

        self._setup_ui()
        self._update_plot()

    def _setup_ui(self):
        """Set up the UI layout."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Control panel (left side)
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S),
                           padx=(0, 10))

        # Launch date slider
        ttk.Label(control_frame, text="Launch Date (2026):").grid(
            row=0, column=0, sticky=tk.W, pady=(5, 0))
        self.date_label = ttk.Label(control_frame, text="Day 167 (Jun 15)")
        self.date_label.grid(row=0, column=1, sticky=tk.W, pady=(5, 0))
        self.date_slider = ttk.Scale(control_frame, from_=1, to=365,
                                      orient=tk.HORIZONTAL, length=300,
                                      value=167, command=self._on_date_change)
        self.date_slider.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E))

        # r_m slider
        ttk.Label(control_frame, text="Moon Closest Approach r_m (km):").grid(
            row=2, column=0, sticky=tk.W, pady=(10, 0))
        self.rm_label = ttk.Label(control_frame,
                                   text=f"{self.r_m:.0f} km = {self.r_m/R_MOON:.2f} R_moon")
        self.rm_label.grid(row=2, column=1, sticky=tk.W, pady=(10, 0))
        self.rm_slider = ttk.Scale(control_frame, from_=R_MOON+100,
                                    to=50000, orient=tk.HORIZONTAL, length=300,
                                    value=self.r_m, command=self._on_rm_change)
        self.rm_slider.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E))

        # r_p slider
        ttk.Label(control_frame, text="Perihelion r_p (AU):").grid(
            row=4, column=0, sticky=tk.W, pady=(10, 0))
        self.rp_label = ttk.Label(control_frame,
                                   text=f"{self.r_p/AU:.3f} AU")
        self.rp_label.grid(row=4, column=1, sticky=tk.W, pady=(10, 0))
        self.rp_slider = ttk.Scale(control_frame, from_=0.05, to=0.45,
                                    orient=tk.HORIZONTAL, length=300,
                                    value=self.r_p/AU, command=self._on_rp_change)
        self.rp_slider.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E))

        # Side selection
        ttk.Label(control_frame, text="Flyby Side:").grid(
            row=6, column=0, sticky=tk.W, pady=(10, 0))
        self.side_var = tk.StringVar(value='leading')
        ttk.Radiobutton(control_frame, text="Leading",
                         variable=self.side_var, value='leading',
                         command=self._on_side_change).grid(
            row=7, column=0, sticky=tk.W)
        ttk.Radiobutton(control_frame, text="Trailing",
                         variable=self.side_var, value='trailing',
                         command=self._on_side_change).grid(
            row=7, column=1, sticky=tk.W)

        # Compute button
        self.compute_btn = ttk.Button(control_frame, text="Recompute Trajectory",
                                       command=self._on_compute)
        self.compute_btn.grid(row=8, column=0, columnspan=2, pady=(10, 0))

        # Status
        self.status_label = ttk.Label(control_frame, text="Ready", foreground="gray")
        self.status_label.grid(row=9, column=0, columnspan=2, pady=(5, 0))

        # Results display
        result_frame = ttk.LabelFrame(control_frame, text="Results", padding="10")
        result_frame.grid(row=10, column=0, columnspan=2, sticky=(tk.W, tk.E),
                           pady=(10, 0))

        self.result_text = tk.Text(result_frame, height=10, width=40,
                                    font=('Courier', 10))
        self.result_text.grid(row=0, column=0, sticky=(tk.W, tk.E))

        # Plot panel (right side)
        plot_frame = ttk.Frame(main_frame)
        plot_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))

        self.fig = Figure(figsize=(10, 8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)

    def _on_date_change(self, event=None):
        day = int(float(self.date_slider.get()))
        month = 1
        while day > 28:
            days_in_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
            if day > days_in_month[month - 1]:
                day -= days_in_month[month - 1]
                month += 1
            else:
                break
        self.t0_jd = jd_from_date(2026, month, day)
        self.date_label.config(text=f"Day {int(float(self.date_slider.get()))} "
                                f"({month:02d}-{day:02d})")
        self._update_plot()

    def _on_rm_change(self, event=None):
        self.r_m = float(self.rm_slider.get())
        self.rm_label.config(text=f"{self.r_m:.0f} km = {self.r_m/R_MOON:.2f} R_moon")
        self._update_plot()

    def _on_rp_change(self, event=None):
        self.r_p = float(self.rp_slider.get()) * AU
        self.rp_label.config(text=f"{self.r_p/AU:.3f} AU")
        self._update_plot()

    def _on_side_change(self):
        self.side = self.side_var.get()
        self._update_plot()

    def _on_compute(self):
        """Run full trajectory computation."""
        if self.computing:
            return
        self.computing = True
        self.status_label.config(text="Computing...", foreground="blue")

        def compute():
            try:
                from src.trajectory_solver import solve_trajectory
                self.result = solve_trajectory(
                    self.t0_jd, self.r_m, self.r_p, self.side,
                    use_horizons=False)

                self.root.after(0, self._display_results)
            except Exception as e:
                self.root.after(0, lambda: self.status_label.config(
                    text=f"Error: {e}", foreground="red"))
            finally:
                self.computing = False

        threading.Thread(target=compute, daemon=True).start()

    def _display_results(self):
        """Display computation results."""
        if self.result is None:
            return
        r = self.result
        text = (
            f"Δv_launch  = {r.delta_v_launch:.4f} km/s\n"
            f"Δv_moon    = {r.delta_v_moon:.4f} km/s\n"
            f"Δv_reentry = {r.delta_v_reentry:.4f} km/s\n"
            f"Δv_total   = {r.delta_v_total:.4f} km/s\n"
            f"r_p_actual  = {r.r_p/AU:.4f} AU\n"
            f"Total time  = {r.total_time_days:.1f} days\n"
            f"v_inf_reentry = {r.v_inf_reentry:.4f} km/s\n"
            f"Energy saving = {r.energy_saving_pct:.1f}%\n"
            f"\nConstraints:\n"
            f"  C1 (r_m>1838km): {'✓' if r.c1_pass else '✗'}\n"
            f"  C2 (r_p>Rsun):   {'✓' if r.c2_pass else '✗'}\n"
            f"  C3 (T<2yr):      {'✓' if r.c3_pass else '✗'}\n"
            f"  C4 (vinf<15):    {'✓' if r.c4_pass else '✗'}"
        )
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(1.0, text)
        self.status_label.config(text="Ready", foreground="green")

    def _update_plot(self):
        """Update the orbit plot."""
        self.ax.clear()

        # Sun
        sun_circle = plt.Circle((0, 0), R_SUN / AU, color='orange',
                                 label='Sun')
        self.ax.add_patch(sun_circle)

        # Earth orbit
        earth_orbit = plt.Circle((0, 0), 1.0, fill=False, ls='--',
                                  color='gray', alpha=0.5,
                                  label='Earth orbit (1 AU)')
        self.ax.add_patch(earth_orbit)

        # Transfer ellipse
        a = (R1 + self.r_p) / 2.0
        e = (R1 - self.r_p) / (R1 + self.r_p)
        c = a * e
        b = a * np.sqrt(1 - e**2)
        center_x = -c / AU

        theta = np.linspace(0, 2 * np.pi, 300)
        x_ellipse = center_x + a * np.cos(theta) / AU
        y_ellipse = b * np.sin(theta) / AU
        self.ax.plot(x_ellipse, y_ellipse, 'b-', linewidth=1.5,
                      label='Transfer ellipse')

        # Mark points
        self.ax.plot((a - c) / AU, 0, 'ro', markersize=6,
                      label=f'Perihelion ({self.r_p/AU:.3f} AU)')
        self.ax.plot((-a - c) / AU, 0, 'go', markersize=6,
                      label='Departure/Return')

        # Earth position at launch
        d_j2000 = self.t0_jd - 2451545.0
        earth_angle = 2.0 * np.pi * d_j2000 / 365.25
        self.ax.plot(np.cos(earth_angle), np.sin(earth_angle), 'b.',
                      markersize=12, label=f'Earth at launch')

        # Moon position
        moon_angle = 2.0 * np.pi * d_j2000 / 27.322
        moon_dist_au = 384400.0 / AU
        moon_x = np.cos(earth_angle) + moon_dist_au * np.cos(moon_angle)
        moon_y = np.sin(earth_angle) + moon_dist_au * np.sin(moon_angle)
        self.ax.plot(moon_x, moon_y, 'gray', marker='o', markersize=5,
                      label='Moon')

        # Flyby direction indicator
        if self.side == 'leading':
            self.ax.annotate('Leading\nFlyby', xy=(moon_x, moon_y),
                             xytext=(moon_x - 0.15, moon_y + 0.1),
                             arrowprops={'arrowstyle': '->', 'color': 'red'},
                             fontsize=8, color='red')

        self.ax.set_xlabel('X [AU]')
        self.ax.set_ylabel('Y [AU]')
        self.ax.set_title(
            f'Trajectory: r_m={self.r_m/R_MOON:.1f}Rm, '
            f'r_p={self.r_p/AU:.3f}AU, '
            f'Side={self.side}')
        self.ax.set_aspect('equal')
        self.ax.set_xlim(-1.3, 1.3)
        self.ax.set_ylim(-0.8, 0.8)
        self.ax.legend(loc='upper right', fontsize=8)
        self.ax.grid(alpha=0.3)

        self.canvas.draw()


def run_interactive_demo():
    """Launch the interactive Tkinter demo."""
    root = tk.Tk()
    app = TrajectoryInteractiveApp(root)
    root.mainloop()


if __name__ == '__main__':
    run_interactive_demo()
