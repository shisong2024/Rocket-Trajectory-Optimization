#!/usr/bin/env python3
"""
Orbit Animation Module.

Generates a 30-60 second MP4 animation of the complete trajectory:
  - Earth launch
  - Moon gravity assist (zoom-in)
  - Heliocentric transfer around Sun
  - Earth return

Uses matplotlib animation with ffmpeg encoder.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Circle, FancyArrowPatch
import os

from src.utils import AU, R1, R_SUN, R_MOON, R_EARTH, R_SOI_MOON, V_EARTH


def generate_trajectory_data(t0_jd, r_m, r_p, side='leading',
                              n_frames=1200, use_horizons=False):
    """
    Generate full trajectory data for animation.

    Returns positions of all bodies at each frame.
    """
    from src.horizons import jd_from_date
    from src.trajectory_solver import _get_states, solve_trajectory

    # Get solution
    result = solve_trajectory(t0_jd, r_m, r_p, side, use_horizons)
    total_time_s = result.total_time_days * 86400.0

    # Sample times
    times = np.linspace(0, total_time_s, n_frames)
    jd_start = result.t_launch_jd
    jd_end = result.t_return_jd

    # Get initial states
    states_start, _ = _get_states(t0_jd, use_horizons)

    # Generate positions
    sun_pos = np.zeros((n_frames, 2))
    earth_pos = np.zeros((n_frames, 2))
    moon_pos = np.zeros((n_frames, 2))
    rocket_pos = np.zeros((n_frames, 2))

    for i, t in enumerate(times):
        jd = jd_start + t / 86400.0

        # Sun at origin (approximate)
        sun_pos[i] = [0, 0]

        # Earth position (circular orbit approximation)
        earth_angle = 2.0 * np.pi * (jd - jd_start) / 365.25
        earth_angle += np.arctan2(states_start['earth'][0][1],
                                   states_start['earth'][0][0])
        earth_pos[i] = [R1 * np.cos(earth_angle), R1 * np.sin(earth_angle)]

        # Moon position (approximate)
        moon_angle_geo = 2.0 * np.pi * (jd - jd_start) / 27.322
        moon_dist = 384400.0
        moon_pos[i] = earth_pos[i] + [moon_dist * np.cos(moon_angle_geo),
                                       moon_dist * np.sin(moon_angle_geo)]

        # Rocket position (simplified trajectory)
        frac = t / total_time_s if total_time_s > 0 else 0

        if frac < 0.05:
            # Phase 1: Launch from Earth to Moon
            # Linear interpolation from Earth to Moon
            moon_frac = frac / 0.05
            rocket_pos[i] = (earth_pos[i] * (1 - moon_frac)
                             + moon_pos[i] * moon_frac)
        elif frac < 0.1:
            # Phase 2: Moon assist (stay near Moon)
            rocket_pos[i] = moon_pos[i]
        else:
            # Phase 3: Heliocentric transfer
            # Simplified elliptical orbit
            transfer_frac = (frac - 0.1) / 0.9
            a = (R1 + r_p) / 2.0
            e = (R1 - r_p) / (R1 + r_p)
            c = a * e

            # Parametric position on ellipse
            E = transfer_frac * 2.0 * np.pi  # Eccentric anomaly
            x_ellipse = -c + a * np.cos(E)
            y_ellipse = a * np.sqrt(1 - e**2) * np.sin(E)

            rocket_pos[i] = [x_ellipse, y_ellipse]

    return {
        'sun': sun_pos,
        'earth': earth_pos,
        'moon': moon_pos,
        'rocket': rocket_pos,
        'times': times,
        'r_p': r_p,
        'r_m': r_m,
        't0_jd': t0_jd,
    }


def create_animation(traj_data, output_file='data/trajectory_animation.mp4',
                      duration=45, fps=30, dpi=150):
    """
    Create MP4 animation of the trajectory.

    Parameters
    ----------
    traj_data : dict
        Trajectory data from generate_trajectory_data
    output_file : str
        Output MP4 file path
    duration : float
        Animation duration in seconds (30-60)
    fps : int
        Frames per second
    dpi : int
        Resolution
    """
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    n_frames_total = int(duration * fps)
    # Subsample trajectory data to match desired frame count
    n_traj = len(traj_data['times'])
    indices = np.linspace(0, n_traj - 1, n_frames_total, dtype=int)

    sun = traj_data['sun'][indices]
    earth = traj_data['earth'][indices]
    moon = traj_data['moon'][indices]
    rocket = traj_data['rocket'][indices]
    r_p = traj_data['r_p']

    # Set up figure
    fig, (ax_main, ax_zoom) = plt.subplots(1, 2, figsize=(16, 8),
                                            gridspec_kw={'width_ratios': [3, 1]})

    # Main view: heliocentric
    ax_main.set_xlim(-1.3 * AU, 1.3 * AU)
    ax_main.set_ylim(-1.3 * AU, 1.3 * AU)
    ax_main.set_aspect('equal')
    ax_main.set_xlabel('x [AU]')
    ax_main.set_ylabel('y [AU]')
    ax_main.set_title('Rocket Trajectory: Earth → Moon → Sun → Earth')
    ax_main.grid(alpha=0.3)

    # Zoom view: Earth-Moon system
    zoom_size = 1.5e6  # 1.5 million km
    ax_zoom.set_xlim(-zoom_size, zoom_size)
    ax_zoom.set_ylim(-zoom_size, zoom_size)
    ax_zoom.set_aspect('equal')
    ax_zoom.set_xlabel('x [km]')
    ax_zoom.set_ylabel('y [km]')
    ax_zoom.set_title('Earth-Moon Zoom')
    ax_zoom.grid(alpha=0.3)

    # Static elements
    # Sun
    sun_patch = Circle((0, 0), 0.05 * AU, color='orange', zorder=5)
    ax_main.add_patch(sun_patch)

    # Earth orbit circle
    earth_orbit = Circle((0, 0), R1, fill=False, ls='--', color='gray',
                          alpha=0.3)
    ax_main.add_patch(earth_orbit)

    # Transfer ellipse
    a = (R1 + r_p) / 2.0
    e = (R1 - r_p) / (R1 + r_p)
    c = a * e
    b = a * np.sqrt(1 - e**2)
    theta_ellipse = np.linspace(0, 2 * np.pi, 300)
    x_ellipse = -c + a * np.cos(theta_ellipse)
    y_ellipse = b * np.sin(theta_ellipse)
    ax_main.plot(x_ellipse, y_ellipse, 'b-', alpha=0.3, linewidth=1,
                 label='Transfer ellipse')

    # Dynamic elements
    earth_dot, = ax_main.plot([], [], 'bo', markersize=8, label='Earth')
    moon_dot, = ax_main.plot([], [], 'gray', marker='o', markersize=4,
                              label='Moon')
    rocket_dot, = ax_main.plot([], [], 'r-', linewidth=1.5, alpha=0.7,
                                label='Rocket')
    rocket_point, = ax_main.plot([], [], 'ro', markersize=5)

    earth_zoom, = ax_zoom.plot([], [], 'bo', markersize=10)
    moon_zoom, = ax_zoom.plot([], [], 'gray', marker='o', markersize=6)
    rocket_zoom, = ax_zoom.plot([], [], 'ro', markersize=4)

    # Trail
    trail_length = 100
    trail_line, = ax_main.plot([], [], 'r-', linewidth=0.5, alpha=0.3)

    # Time display
    time_text = ax_main.text(0.02, 0.98, '', transform=ax_main.transAxes,
                              fontsize=12, verticalalignment='top')
    # Info display
    info_text = ax_main.text(0.02, 0.93, '', transform=ax_main.transAxes,
                              fontsize=10, verticalalignment='top')

    ax_main.legend(loc='upper right')

    def init():
        earth_dot.set_data([], [])
        moon_dot.set_data([], [])
        rocket_dot.set_data([], [])
        rocket_point.set_data([], [])
        trail_line.set_data([], [])
        earth_zoom.set_data([], [])
        moon_zoom.set_data([], [])
        rocket_zoom.set_data([], [])
        time_text.set_text('')
        info_text.set_text('')
        return (earth_dot, moon_dot, rocket_dot, rocket_point,
                trail_line, earth_zoom, moon_zoom, rocket_zoom,
                time_text, info_text)

    def animate(i):
        # Update main view
        earth_dot.set_data([earth[i, 0]], [earth[i, 1]])
        moon_dot.set_data([moon[i, 0]], [moon[i, 1]])

        # Trail
        trail_start = max(0, i - trail_length)
        trail_line.set_data(rocket[trail_start:i+1, 0],
                            rocket[trail_start:i+1, 1])

        rocket_point.set_data([rocket[i, 0]], [rocket[i, 1]])

        # Zoom view: center on Earth
        zoom_earth = np.array([0.0, 0.0])
        zoom_moon = moon[i] - earth[i]
        zoom_rocket = rocket[i] - earth[i]

        earth_zoom.set_data([0], [0])
        moon_zoom.set_data([zoom_moon[0]], [zoom_moon[1]])
        rocket_zoom.set_data([zoom_rocket[0]], [zoom_rocket[1]])

        # Time
        days = traj_data['times'][indices[i]] / 86400.0
        time_text.set_text(f'Time: {days:.1f} days')

        # Distance to Sun
        r_sun = np.linalg.norm(rocket[i])
        info_text.set_text(f'r = {r_sun/AU:.3f} AU | '
                           f'r_p target = {r_p/AU:.3f} AU')

        return (earth_dot, moon_dot, rocket_point, trail_line,
                earth_zoom, moon_zoom, rocket_zoom,
                time_text, info_text)

    # Create animation
    anim = FuncAnimation(fig, animate, init_func=init,
                         frames=n_frames_total, interval=1000/fps,
                         blit=True)

    # Save
    writer = FFMpegWriter(fps=fps, metadata={'title': 'Rocket Trajectory Animation'})
    anim.save(output_file, writer=writer, dpi=dpi)
    plt.close()

    print(f"Animation saved to {output_file}")
    return output_file


def run_animation(t0_jd=None, r_m=None, r_p=None, output_dir='data'):
    """Generate the trajectory animation."""
    from src.horizons import jd_from_date

    if t0_jd is None:
        t0_jd = jd_from_date(2026, 6, 15)
    if r_m is None:
        r_m = R_MOON + 5000
    if r_p is None:
        r_p = 0.3 * AU

    print("Generating trajectory animation...")
    print(f"  t0 = JD {t0_jd:.1f}")
    print(f"  r_m = {r_m:.0f} km")
    print(f"  r_p = {r_p/AU:.3f} AU")

    traj_data = generate_trajectory_data(t0_jd, r_m, r_p)
    output_file = os.path.join(output_dir, 'trajectory_animation.mp4')
    create_animation(traj_data, output_file)

    return output_file


if __name__ == '__main__':
    run_animation()
