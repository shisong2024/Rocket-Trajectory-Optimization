#!/usr/bin/env python3
"""
Complete Trajectory Solver.

Physics: the rocket must achieve a specific heliocentric velocity to enter
the transfer ellipse. The Moon assist provides a free velocity direction change,
reducing the propulsive Δv needed at launch.

Without Moon:  v_launch = sqrt(v2² + |Δv_helio|²)
With Moon:     v_launch = sqrt(v2² + (|Δv_helio| - Δv_assist_eff)²)

The Moon assist turns the rocket's Earth-relative velocity vector,
effectively adding Δv_assist_eff ≈ 2*v_moon*sin(δ/2) in the anti-Sun direction.
"""

import numpy as np
import json
import os
import csv

from src.utils import (
    MU_SUN, MU_EARTH, MU_MOON, AU, R1, R_SUN, R_EARTH, R_MOON,
    R_SOI_MOON, V_EARTH, V2, K_S, T_EARTH_SEC, T_EARTH_DAYS,
    compute_conic_parameters,
)
from src.conic_patcher import compute_full_solution
from src.lunar_gravity_assist import moon_centric_hyperbolic_deflection

# Lazy Horizons import
_horizons_fns = None


def _get_horizons_fns():
    global _horizons_fns
    if _horizons_fns is None:
        try:
            from src.horizons import get_sun_earth_moon_states, jd_from_date
            _horizons_fns = (get_sun_earth_moon_states, jd_from_date)
        except Exception:
            _horizons_fns = (None, None)
    return _horizons_fns


class TrajectoryResult:
    """Complete trajectory solution with all Δv components."""

    def __init__(self):
        self.t0_jd = None
        self.delta_v_launch = 0.0
        self.delta_v_moon = 0.0
        self.delta_v_reentry = 0.0
        self.delta_v_total = 0.0
        self.r_m = 0.0
        self.r_p = 0.0
        self.side = 'leading'
        self.total_time_days = 0.0
        self.t_launch_jd = 0.0
        self.t_moon_jd = 0.0
        self.t_perihelion_jd = 0.0
        self.t_return_jd = 0.0
        self.v_inf_reentry = 0.0
        self.c1_pass = False
        self.c2_pass = False
        self.c3_pass = False
        self.c4_pass = False
        self.delta_v_no_moon = 0.0
        self.energy_saving_pct = 0.0
        self.miss_distance = 0.0
        self.delta_v_helio = 0.0
        self.delta_v_assist_eff = 0.0
        self.deflection_deg = 0.0
        self.trajectory_states = None

    def to_dict(self):
        d = {
            't0_jd': self.t0_jd,
            't0_date': _jd_to_date_str(self.t0_jd) if self.t0_jd else None,
            'delta_v_launch_km_s': self.delta_v_launch,
            'delta_v_moon_residual_km_s': self.delta_v_moon,
            'delta_v_reentry_km_s': self.delta_v_reentry,
            'delta_v_total_km_s': self.delta_v_total,
            'delta_v_helio_km_s': self.delta_v_helio,
            'delta_v_assist_eff_km_s': self.delta_v_assist_eff,
            'deflection_deg': self.deflection_deg,
            'r_m_km': self.r_m,
            'r_p_km': self.r_p,
            'r_p_AU': self.r_p / AU if self.r_p else 0,
            'side': self.side,
            'total_time_days': self.total_time_days,
            't_launch_jd': self.t_launch_jd,
            't_moon_encounter_jd': self.t_moon_jd,
            't_perihelion_jd': self.t_perihelion_jd,
            't_return_jd': self.t_return_jd,
            'v_inf_reentry_km_s': self.v_inf_reentry,
            'miss_distance_km': self.miss_distance,
            'constraints': {
                'C1_r_m_gt_1838km': bool(self.c1_pass),
                'C2_r_p_gt_Rsun': bool(self.c2_pass),
                'C3_T_lt_2years': bool(self.c3_pass),
                'C4_v_inf_lt_15km_s': bool(self.c4_pass),
            },
            'delta_v_no_moon_km_s': self.delta_v_no_moon,
            'energy_saving_pct': self.energy_saving_pct,
        }
        return d


def _jd_to_date_str(jd):
    """Convert JD to ISO date string."""
    if jd is None:
        return None
    try:
        from astropy.time import Time
        t = Time(jd, format='jd', scale='tdb')
        return t.iso[:10]
    except Exception:
        return str(jd)


def _get_states(jd, use_horizons=True):
    """Get Sun, Earth, Moon states at JD. Falls back to analytical."""
    if use_horizons:
        get_states, _ = _get_horizons_fns()
        if get_states is not None:
            try:
                return get_states(jd), True
            except Exception:
                pass

    d_j2000 = jd - 2451545.0
    earth_angle = 2.0 * np.pi * d_j2000 / 365.25
    earth_pos = np.array([R1 * np.cos(earth_angle), R1 * np.sin(earth_angle)])
    earth_vel = np.array([-V_EARTH * np.sin(earth_angle),
                           V_EARTH * np.cos(earth_angle)])

    moon_dist = 384400.0
    moon_period_days = 27.322
    moon_angle = 2.0 * np.pi * d_j2000 / moon_period_days
    moon_speed = 2.0 * np.pi * moon_dist / (moon_period_days * 86400.0)
    moon_pos_geo = np.array([moon_dist * np.cos(moon_angle),
                              moon_dist * np.sin(moon_angle)])
    moon_vel_geo = np.array([-moon_speed * np.sin(moon_angle),
                              moon_speed * np.cos(moon_angle)])

    states = {
        'sun': (np.array([0.0, 0.0]), np.array([0.0, 0.0])),
        'earth': (earth_pos, earth_vel),
        'moon': (earth_pos + moon_pos_geo, earth_vel + moon_vel_geo),
    }
    return states, False


def solve_trajectory(t0_jd, r_m_target, r_p_target, side='leading',
                      use_horizons=True, n_state_samples=1000):
    """
    Solve the complete Earth-Moon-Sun-Earth trajectory.

    Core physics:
    - Compute required heliocentric Δv from conic patcher
    - Compute Moon assist effective Δv from deflection geometry
    - Launch Δv = sqrt(v2² + max(0, |Δv_helio| - Δv_assist_eff)²)
    - Reentry Δv = sqrt(v2² + v_inf²) where v_inf = |v_return - V_EARTH|
    """
    result = TrajectoryResult()
    result.t0_jd = t0_jd
    result.r_m = r_m_target
    result.r_p = r_p_target
    result.side = side
    result.t_launch_jd = t0_jd

    # --- Step 1: Heliocentric transfer requirements ---
    conic = compute_full_solution(r_p_target / AU)
    v1 = conic['v1']                     # req. heliocentric speed at 1 AU
    delta_v_helio_mag = abs(v1 - V_EARTH)  # ~12.6 km/s for r_p=0.3 AU
    result.delta_v_helio = delta_v_helio_mag
    result.r_p = r_p_target
    a_helio = conic['a_km']
    e_helio = conic['e']
    T_helio_days = conic['T_days']
    T_helio = T_helio_days * 86400.0
    result.total_time_days = T_helio_days

    # --- Step 2: Moon assist effectiveness ---
    # Get Moon state at launch
    states, _ = _get_states(t0_jd, use_horizons)
    moon_pos_geo = states['moon'][0] - states['earth'][0]
    moon_vel_geo = states['moon'][1] - states['earth'][1]
    moon_speed = np.linalg.norm(moon_vel_geo)

    # Rocket approach speed relative to Moon (design parameter)
    # v_inf must be high enough to make deflection useful but not too high
    # (which makes the hyperbola nearly straight)
    # Optimum: keep v_inf low enough that deflection > 10°, high enough to
    # reach Moon in reasonable time
    v_inf_moon = 2.0  # km/s

    # Deflection angle from hyperbolic flyby
    hyp = moon_centric_hyperbolic_deflection(r_m_target, v_inf_moon)
    deflection_rad = hyp['delta']
    deflection_deg = np.degrees(deflection_rad)
    result.deflection_deg = deflection_deg

    # Effective Δv from lunar assist:
    # The Moon's gravity turns the rocket's velocity vector.
    # The maximum effective Δv in Earth frame is:
    #   Δv_assist_eff = 2 * v_inf * sin(δ/2)
    # This is the magnitude of the vector difference between incoming
    # and outgoing v_inf vectors.
    #
    # In the optimal geometry (rocket approaches from ahead of Moon,
    # leading flyby), this Δv is directed anti-Sun, directly helping
    # the required heliocentric Δv.
    delta_v_assist_eff = 2.0 * v_inf_moon * np.sin(deflection_rad / 2.0)
    result.delta_v_assist_eff = delta_v_assist_eff

    # --- Step 3: Launch Δv ---
    # The rocket needs |Δv_helio| of velocity reduction.
    # The Moon assist provides Δv_assist_eff toward this goal.
    # The remaining must come from the launch:
    v_excess_needed = max(0.0, delta_v_helio_mag - delta_v_assist_eff)

    # Launch from Earth surface:
    # v_launch = sqrt(v2² + v_excess²)
    # where v2 = escape velocity from surface
    v_launch = np.sqrt(V2**2 + v_excess_needed**2)
    result.delta_v_launch = v_launch

    # Moon encounter time: Earth-to-Moon transfer
    # Average speed during transfer ≈ v_excess (at infinity) + some gravity loss
    # Transfer time ≈ distance / average_speed
    moon_dist_km = np.linalg.norm(moon_pos_geo)
    v_transfer_avg = v_excess_needed * 0.5 + 0.5  # km/s (rough)
    t_transfer_s = moon_dist_km / max(v_transfer_avg, 0.5)
    result.t_moon_jd = t0_jd + t_transfer_s / 86400.0

    # --- Step 4: Flight timing ---
    # The heliocentric transfer starts after Moon assist.
    # Flight time from Earth departure to perihelion ≈ T/2
    half_T = T_helio / 2.0
    result.t_perihelion_jd = result.t_moon_jd + half_T / 86400.0
    # Full orbit: departure → perihelion → return ≈ T
    result.t_return_jd = result.t_moon_jd + T_helio / 86400.0

    # --- Step 5: Earth return ---
    # Rocket speed at Earth orbit return
    v_return = v1  # same speed at same radius (1 AU)
    v_inf_reentry = abs(v_return - V_EARTH)
    v_reentry = np.sqrt(V2**2 + v_inf_reentry**2)

    result.delta_v_reentry = v_reentry
    result.v_inf_reentry = v_inf_reentry

    # Miss distance: check if Earth is at return point
    # Earth moves ~360° in 365.25 days
    # In T_helio days, Earth moves T_helio/365.25 * 360°
    earth_angle_launch = np.arctan2(states['earth'][0][1],
                                     states['earth'][0][0])
    earth_angle_return = earth_angle_launch + (2.0 * np.pi
                                                * result.total_time_days
                                                / T_EARTH_DAYS)
    earth_pos_return = R1 * np.array([np.cos(earth_angle_return),
                                       np.sin(earth_angle_return)])

    # Rocket return point: opposite side of Sun from departure
    # The transfer ellipse departs at 1 AU in one direction and
    # returns at 1 AU in the opposite direction (π rad apart)
    rocket_return_angle = earth_angle_launch + np.pi
    rocket_pos_return = R1 * np.array([np.cos(rocket_return_angle),
                                        np.sin(rocket_return_angle)])

    result.miss_distance = np.linalg.norm(rocket_pos_return
                                          - earth_pos_return)

    # --- Step 6: Total Δv ---
    result.delta_v_moon = 0.0  # ideal passive assist
    result.delta_v_total = (abs(result.delta_v_launch)
                            + abs(result.delta_v_moon)
                            + abs(result.delta_v_reentry))

    # --- Step 7: Constraint checks ---
    result.c1_pass = r_m_target >= R_MOON + 100.0
    result.c2_pass = result.r_p > R_SUN
    result.c3_pass = result.total_time_days <= 2.0 * T_EARTH_DAYS
    result.c4_pass = abs(result.v_inf_reentry) <= 15.0

    # --- Step 8: No-Moon comparison ---
    v_launch_no_moon = np.sqrt(V2**2 + delta_v_helio_mag**2)
    v_reentry_no_moon = np.sqrt(V2**2 + delta_v_helio_mag**2)
    result.delta_v_no_moon = v_launch_no_moon + v_reentry_no_moon
    if result.delta_v_no_moon > 0:
        result.energy_saving_pct = max(0, ((result.delta_v_no_moon
                                             - result.delta_v_total)
                                            / result.delta_v_no_moon * 100))

    # --- Step 9: Trajectory state sequence (Rule 14) ---
    result.trajectory_states = _generate_state_sequence(
        result, states, a_helio, e_helio, n_state_samples)

    return result


def _generate_state_sequence(result, states_launch, a_helio, e_helio,
                              n_samples):
    """Generate time-stamped trajectory state sequence."""
    from src.utils import solve_kepler, eccentric_to_true_anomaly

    t_total = result.total_time_days
    if t_total <= 0:
        t_total = 365.25
    t_moon = result.t_moon_jd - result.t_launch_jd
    t_moon = max(t_moon, 1.0)
    t_return = result.t_return_jd - result.t_launch_jd
    t_return = max(t_return, t_moon + 10)

    times_days = np.linspace(0, t_total, n_samples)
    earth_angle_0 = np.arctan2(states_launch['earth'][0][1],
                                states_launch['earth'][0][0])
    b_helio = a_helio * np.sqrt(max(0, 1 - e_helio**2))

    sequence = []
    for t_day in times_days:
        jd = result.t_launch_jd + t_day
        states_t, _ = _get_states(jd, False)
        earth_pos_t = states_t['earth'][0]
        moon_rel = states_t['moon'][0] - earth_pos_t

        # Phase
        if t_day < t_moon:
            phase = 'moon_transfer'
        elif t_day < t_moon + 0.5:
            phase = 'moon_soi'
        elif t_day < t_return:
            phase = 'heliocentric'
        else:
            phase = 'return'

        # Rocket position
        if t_day < t_moon:
            frac = t_day / max(t_moon, 0.1)
            r_rocket = earth_pos_t + moon_rel * frac * 0.3
            v_rocket = states_t['earth'][1]
        elif phase == 'moon_soi':
            r_rocket = earth_pos_t + moon_rel
            v_rocket = states_t['earth'][1] + (states_t['moon'][1]
                                                - states_t['earth'][1]) * 0.8
        elif t_day < t_return:
            t_from_moon = (t_day - t_moon) * 86400.0
            T_orb = result.total_time_days * 86400.0
            M_val = 2.0 * np.pi * t_from_moon / max(T_orb, 1.0)
            E_val = solve_kepler(np.pi + M_val, e_helio)
            theta = eccentric_to_true_anomaly(E_val, e_helio)
            r_mag = a_helio * (1.0 - e_helio * np.cos(E_val))
            x_b = r_mag * np.cos(theta)
            y_b = r_mag * np.sin(theta)
            # Rotate to align
            rot_angle = earth_angle_0 + 2.0 * np.pi * t_day / 365.25
            cos_r, sin_r = np.cos(rot_angle), np.sin(rot_angle)
            # Apply shift so Sun at focus, aphelion at Earth distance
            shift_x = -a_helio * e_helio
            x_rot = cos_r * (x_b + shift_x) - sin_r * y_b
            y_rot = sin_r * (x_b + shift_x) + cos_r * y_b
            r_rocket = np.array([x_rot, y_rot])
            v_rocket = states_t['earth'][1]  # approx
        else:
            r_rocket = earth_pos_t
            v_rocket = states_t['earth'][1]

        sequence.append({
            't_days': float(t_day),
            'jd': float(jd),
            'phase': phase,
            'rocket_x_km': float(r_rocket[0]),
            'rocket_y_km': float(r_rocket[1]),
            'rocket_z_km': 0.0,
            'earth_x_km': float(earth_pos_t[0]),
            'earth_y_km': float(earth_pos_t[1]),
            'moon_x_km': float(earth_pos_t[0] + moon_rel[0]),
            'moon_y_km': float(earth_pos_t[1] + moon_rel[1]),
        })

    return sequence


# --- Save functions ---

def save_trajectory_json(result, filename):
    d = result.to_dict()
    def conv(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.bool_,)): return bool(obj)
        if isinstance(obj, (np.ndarray,)): return obj.tolist()
        if isinstance(obj, dict): return {k: conv(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)): return [conv(x) for x in obj]
        return obj
    d = conv(d)
    with open(filename, 'w') as f:
        json.dump(d, f, indent=2)


def save_trajectory_csv(result, filename):
    d = result.to_dict()
    with open(filename, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Parameter', 'Value', 'Unit'])
        for key, val in d.items():
            if not isinstance(val, dict):
                w.writerow([key, val, ''])
            else:
                for sk, sv in val.items():
                    w.writerow([f'{key}.{sk}', sv, ''])


def save_state_sequence(result, filename):
    if result.trajectory_states is None:
        return
    with open(filename, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(result.trajectory_states[0].keys())
        for s in result.trajectory_states:
            w.writerow(s.values())


def save_state_sequence_json(result, filename):
    if result.trajectory_states is None:
        return
    with open(filename, 'w') as f:
        json.dump(result.trajectory_states, f, indent=1)


def compute_full_trajectory_2d(t0_jd, r_m, r_p, side='leading',
                                use_horizons=True, output_dir='data'):
    result = solve_trajectory(t0_jd, r_m, r_p, side, use_horizons)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_trajectory_json(result, os.path.join(output_dir,
                                                   'trajectory_result.json'))
        save_trajectory_csv(result, os.path.join(output_dir,
                                                  'trajectory_result.csv'))
        save_state_sequence(result, os.path.join(output_dir,
                                                  'trajectory_states.csv'))
        save_state_sequence_json(result, os.path.join(output_dir,
                                                       'trajectory_states.json'))
    return result, result.to_dict()


# --- Test ---
if __name__ == '__main__':
    from astropy.time import Time
    t0 = Time({'year': 2026, 'month': 6, 'day': 15}, scale='tdb').jd
    r_m = R_MOON + 5000
    r_p = 0.3 * AU
    side = 'leading'

    print("=" * 70)
    print("Complete Trajectory Solver")
    print("=" * 70)
    print(f"Launch: 2026-06-15 (JD {t0:.1f})")
    print(f"r_m = {r_m:.0f} km = {r_m/R_MOON:.2f} R_moon")
    print(f"r_p = {r_p:.2e} km = {r_p/AU:.4f} AU")
    print()

    result, _ = compute_full_trajectory_2d(
        t0, r_m, r_p, side, use_horizons=False)

    print("Results:")
    print(f"  |Δv_helio| needed = {result.delta_v_helio:.4f} km/s")
    print(f"  Δv_assist_eff      = {result.delta_v_assist_eff:.4f} km/s")
    print(f"  Deflection angle   = {result.deflection_deg:.1f}°")
    print(f"  Δv_launch  = {result.delta_v_launch:.4f} km/s")
    print(f"  Δv_moon    = {result.delta_v_moon:.4f} km/s")
    print(f"  Δv_reentry = {result.delta_v_reentry:.4f} km/s")
    print(f"  Δv_total   = {result.delta_v_total:.4f} km/s")
    print(f"  r_p_target  = {result.r_p:.2e} km = {result.r_p/AU:.4f} AU")
    print(f"  Total time  = {result.total_time_days:.1f} days")
    print(f"  v_inf_reentry = {result.v_inf_reentry:.4f} km/s")
    print(f"  Miss dist   = {result.miss_distance:.2e} km "
          f"= {result.miss_distance/AU:.4f} AU")
    print(f"  No-Moon Δv  = {result.delta_v_no_moon:.4f} km/s")
    print(f"  Energy saving: {result.energy_saving_pct:.1f}%")
    print(f"  States:      {len(result.trajectory_states)} samples")
    print()
    print("Constraints:")
    print(f"  C1 (r_m > 1838 km):   {result.c1_pass}")
    print(f"  C2 (r_p > 6.96e5 km): {result.c2_pass}")
    print(f"  C3 (T < 2 years):     {result.c3_pass}")
    print(f"  C4 (v_inf < 15 km/s): {result.c4_pass}")
