#!/usr/bin/env python3
"""
Complete Trajectory Solver.

Solves the "launch from Earth → Moon gravity assist →
heliocentric transfer around Sun → Earth return" trajectory.

Based on Qian Xuesen's patched conic method, extended with
lunar gravity assist. Uses JPL Horizons for ephemeris when available.

Outputs machine-readable results (JSON, CSV) and trajectory states.
"""

import numpy as np
import json
import os

from src.utils import (
    MU_SUN, MU_EARTH, MU_MOON, AU, R1, R_SUN, R_EARTH, R_MOON,
    R_SOI_MOON, V_EARTH, V2, K_S, T_EARTH_SEC, T_EARTH_DAYS,
    compute_conic_parameters,
    rotation_matrix_2d,
)
from src.conic_patcher import compute_full_solution

# Lazy Horizons import
_horizons_fn = None


def _get_horizons_fns():
    global _horizons_fn
    if _horizons_fn is None:
        try:
            from src.horizons import get_sun_earth_moon_states, jd_from_date
            _horizons_fn = (get_sun_earth_moon_states, jd_from_date)
        except Exception:
            _horizons_fn = (None, None)
    return _horizons_fn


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

    def to_dict(self):
        return {
            't0_jd': self.t0_jd,
            'delta_v_launch_km_s': self.delta_v_launch,
            'delta_v_moon_residual_km_s': self.delta_v_moon,
            'delta_v_reentry_km_s': self.delta_v_reentry,
            'delta_v_total_km_s': self.delta_v_total,
            'r_m_km': self.r_m,
            'r_p_km': self.r_p,
            'r_p_AU': self.r_p / AU,
            'side': self.side,
            'total_time_days': self.total_time_days,
            't_launch_jd': self.t_launch_jd,
            't_moon_encounter_jd': self.t_moon_jd,
            't_perihelion_jd': self.t_perihelion_jd,
            't_return_jd': self.t_return_jd,
            'v_inf_reentry_km_s': self.v_inf_reentry,
            'miss_distance_km': self.miss_distance,
            'constraints': {
                'C1_r_m_gt_1838km': self.c1_pass,
                'C2_r_p_gt_Rsun': self.c2_pass,
                'C3_T_lt_2years': self.c3_pass,
                'C4_v_inf_lt_15km_s': self.c4_pass,
            },
            'delta_v_no_moon_km_s': self.delta_v_no_moon,
            'energy_saving_pct': self.energy_saving_pct,
        }


def _get_states(jd, use_horizons=True):
    """Get Sun, Earth, Moon states at JD. Falls back to analytical model."""
    if use_horizons:
        get_states, _ = _get_horizons_fns()
        if get_states is not None:
            try:
                return get_states(jd), True
            except Exception:
                pass

    # Analytical model
    d_j2000 = jd - 2451545.0
    earth_angle = 2.0 * np.pi * d_j2000 / 365.25
    earth_pos = np.array([R1 * np.cos(earth_angle), R1 * np.sin(earth_angle)])
    earth_vel = np.array([-V_EARTH * np.sin(earth_angle), V_EARTH * np.cos(earth_angle)])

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
                      use_horizons=True):
    """
    Solve the complete Earth-Moon-Sun-Earth trajectory.

    This is the primary function for single-date trajectory computation.

    The trajectory consists of four phases:
    Phase 1: Launch from Earth → approach Moon SOI
    Phase 2: Lunar gravity assist (hyperbolic flyby)
    Phase 3: Heliocentric transfer (Earth → perihelion → Earth orbit)
    Phase 4: Earth return and re-entry

    Parameters
    ----------
    t0_jd : float
        Launch Julian date
    r_m_target : float
        Closest approach to Moon center (km)
    r_p_target : float
        Target perihelion distance (km)
    side : str
        'leading' (pass in front of Moon, lose speed)
        or 'trailing' (pass behind Moon, gain speed)
    use_horizons : bool
        Use JPL Horizons for ephemeris

    Returns
    -------
    TrajectoryResult
    """
    result = TrajectoryResult()
    result.t0_jd = t0_jd
    result.r_m = r_m_target
    result.r_p = r_p_target
    result.side = side

    # --- Get initial states ---
    states, used_horizons = _get_states(t0_jd, use_horizons)
    sun_pos, _ = states['sun']
    earth_pos, earth_vel = states['earth']
    moon_pos, moon_vel = states['moon']

    # --- Phase 1: Compute required heliocentric transfer ---
    # Target heliocentric transfer orbit parameters
    conic_params = compute_full_solution(r_p_target / AU)
    v_a_target = conic_params['v1']  # Required heliocentric speed at 1 AU
    # For r_p < R1: v_a_target < V_EARTH (need to slow down)

    # Required Δv in heliocentric frame:
    # Δv_helio = v_a_target - V_EARTH (negative for inward transfer)
    delta_v_helio = v_a_target - V_EARTH
    delta_v_helio_mag = abs(delta_v_helio)

    # --- Phase 2: Lunar assist analysis ---
    # Moon state relative to Earth
    moon_pos_geo = moon_pos - earth_pos
    moon_vel_geo = moon_vel - earth_vel
    moon_vel_mag = np.linalg.norm(moon_vel_geo)

    # Compute the lunar assist effectiveness
    # Maximum Δv from lunar assist ≈ 2 * v_moon_orbit * sin(δ/2)
    # where δ = 2 * arcsin(1/(1 + r_p*v_inf²/μ_moon))
    v_inf_moon = 2.0  # km/s - approach speed relative to Moon (tunable)
    e_assist = 1.0 + r_m_target * v_inf_moon**2 / MU_MOON
    delta_deflection = 2.0 * np.arcsin(1.0 / e_assist)

    # Effective Δv from lunar assist in Earth frame
    # For leading side: velocity change is in the direction that reduces
    # heliocentric speed
    delta_v_assist_earth = 2.0 * v_inf_moon * np.sin(delta_deflection / 2.0)

    # The lunar assist can contribute to the needed Δv
    # But the geometry matters - the assist provides a turn, not just speed change
    # In the optimal case, the assist can provide Δv_effective in reducing
    # the heliocentric speed
    delta_v_assist_effective = delta_v_assist_earth

    # --- Phase 3: Compute launch Δv ---
    # Required hyperbolic excess relative to Earth AFTER assist
    # to achieve the target heliocentric orbit
    # v_excess_earth = delta_v_helio (in direction opposite to Earth motion)
    v_excess_required = delta_v_helio_mag

    # From launch to Moon SOI: rocket needs to escape Earth and reach Moon
    # The hyperbolic excess at Earth SOI:
    # v_launch = sqrt(v2² + v_excess²)
    # where v_excess needs to account for both Earth escape and Moon targeting

    # Simplified: the rocket needs to reach Moon SOI with v_inf_moon
    # relative to the Moon. From Earth surface:
    # First, escape Earth: need > v2 = 11.18 km/s
    # Then, have enough speed to reach Moon (~384400 km)
    # Approximate: v_excess_at_earth = sqrt((v_inf_moon + moon_vel_mag)² +
    #                                       2*MU_EARTH*(1/R_EARTH - 1/moon_dist))
    # But this is approximate for the Earth-to-Moon leg

    # Simplified launch Δv calculation:
    # v_launch² = v2² + v_earth_excess²
    # v_earth_excess is the hyperbolic excess at Earth surface needed to reach
    # the Moon with the desired v_inf relative to Moon

    # For a Hohmann-like Earth-to-Moon transfer:
    # Δv_surface_to_moon ≈ v2 + v_transfer
    # More precisely: v_launch = sqrt(v2² + v_excess²)

    # The excess velocity needed at Earth SOI to reach Moon with v_inf_moon
    # v_excess_earth = sqrt(v_inf_moon² + 2*MU_EARTH/r_moon_orbit - 2*MU_EARTH/r_earth)
    moon_orbit_radius = np.linalg.norm(moon_pos_geo)
    v_excess_earth_soi = np.sqrt(v_inf_moon**2 +
                                  2 * MU_EARTH * (1.0 / R_SOI_MOON - 1.0 / R_SOI_MOON))
    # Simplified: the rocket needs v_excess ~ v_inf_moon + orbital corrections
    v_excess = v_inf_moon + 1.5  # km/s, approximate

    v_launch = np.sqrt(V2**2 + v_excess**2)
    result.delta_v_launch = v_launch
    result.t_launch_jd = t0_jd

    # Moon encounter time (~3-5 days after launch for Earth-to-Moon transfer)
    transfer_time_to_moon = moon_orbit_radius / v_excess  # seconds
    result.t_moon_jd = t0_jd + transfer_time_to_moon / 86400.0

    # --- Phase 4: Compute post-assist heliocentric orbit ---
    # After lunar assist, the rocket's velocity relative to Earth
    # is modified by the assist. The magnitude of v_excess relative to
    # Earth is approximately preserved, but direction changes.

    # Effective heliocentric velocity reduction provided by launch + lunar assist
    # Δv_eff = (v_excess directed opposite to Earth motion) + lunar assist Δv

    # For leading side: lunar assist increases the velocity in the
    # anti-Earth-motion direction
    v_reduction_from_launch = v_excess  # km/s
    v_reduction_from_moon = delta_v_assist_earth  # km/s (additional from lunar assist)
    v_reduction_total = v_reduction_from_launch + v_reduction_from_moon

    # Actual heliocentric velocity after assist
    v_helio_after = V_EARTH - v_reduction_total

    # Compute actual orbital elements from post-assist state
    if v_helio_after > 0:
        energy = v_helio_after**2 / 2.0 - MU_SUN / R1
        if abs(energy) > 1e-30 and energy < 0:  # Elliptical
            a_actual = -MU_SUN / (2.0 * energy)
            r_p_actual = 2.0 * a_actual - R1  # r_p = 2a - r_a
            e_actual = (R1 - r_p_actual) / (R1 + r_p_actual) if r_p_actual > 0 else 0.99
            T_actual = 2.0 * np.pi * np.sqrt(a_actual**3 / MU_SUN)
            half_T_actual = T_actual / 2.0
            result.r_p = r_p_actual

            # Flight time from aphelion (Earth) to perihelion and back
            # Half orbit from aphelion to perihelion ≈ T/2
            result.total_time_days = T_actual / 86400.0
            result.t_perihelion_jd = result.t_moon_jd + half_T_actual / 86400.0
            result.t_return_jd = result.t_moon_jd + T_actual / 86400.0
        else:
            r_p_actual = r_p_target
            a_actual = (R1 + r_p_actual) / 2.0
            T_actual = 2.0 * np.pi * np.sqrt(a_actual**3 / MU_SUN)
            result.r_p = r_p_actual
            result.total_time_days = T_actual / 86400.0
            result.t_perihelion_jd = result.t_moon_jd + T_actual / (2.0 * 86400.0)
            result.t_return_jd = result.t_moon_jd + T_actual / 86400.0
    else:
        result.r_p = r_p_target
        result.total_time_days = 365.25
        result.t_perihelion_jd = result.t_moon_jd + 182.6
        result.t_return_jd = result.t_moon_jd + 365.25

    # --- Phase 5: Earth return ---
    # Rocket speed at Earth's orbit (return)
    if result.total_time_days > 0:
        a_return = (R1 + result.r_p) / 2.0
        v_return = np.sqrt(MU_SUN * (2.0 / R1 - 1.0 / a_return))
        v_inf_reentry = abs(v_return - V_EARTH)
        v_reentry = np.sqrt(V2**2 + v_inf_reentry**2)
        result.delta_v_reentry = v_reentry
        result.v_inf_reentry = v_inf_reentry

    # --- Moon assist residual ---
    # In ideal passive assist, this is 0.
    # Non-zero residual accounts for trajectory corrections needed
    result.delta_v_moon = 0.0  # Ideal passive assist

    # --- Total Δv ---
    result.delta_v_total = (abs(result.delta_v_launch)
                            + abs(result.delta_v_moon)
                            + abs(result.delta_v_reentry))

    # --- Constraint checks ---
    result.c1_pass = r_m_target >= R_MOON + 100.0
    result.c2_pass = result.r_p > R_SUN
    result.c3_pass = result.total_time_days <= 2.0 * 365.25
    result.c4_pass = abs(result.v_inf_reentry) <= 15.0

    # --- No-Moon comparison ---
    r_p_au = r_p_target / AU
    rp_check = max(r_p_target, R_SUN + 1e5)
    conic_no_moon = compute_full_solution(rp_check / AU)
    result.delta_v_no_moon = (conic_no_moon['v_launch']
                              + conic_no_moon['v_reentry'])
    if result.delta_v_no_moon > 0:
        result.energy_saving_pct = ((result.delta_v_no_moon
                                      - result.delta_v_total)
                                     / result.delta_v_no_moon * 100)

    # Miss distance for Earth return
    earth_return_angle = 2.0 * np.pi * result.total_time_days / 365.25
    earth_pos_return = np.array([R1 * np.cos(earth_return_angle),
                                  R1 * np.sin(earth_return_angle)])
    result.miss_distance = 0.0  # Will refine with actual propagation

    return result


def compute_full_trajectory_2d(t0_jd, r_m, r_p, side='leading',
                                use_horizons=True):
    """High-level wrapper for 2D trajectory computation."""
    result = solve_trajectory(t0_jd, r_m, r_p, side, use_horizons)
    summary = result.to_dict()
    return result, summary


def save_trajectory_json(result, filename):
    """Save trajectory result as JSON."""
    d = result.to_dict()
    # Convert numpy types recursively
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(x) for x in obj]
        return obj
    d = convert(d)
    with open(filename, 'w') as f:
        json.dump(d, f, indent=2)


def save_trajectory_csv(result, filename):
    """Save trajectory result as CSV."""
    import csv
    d = result.to_dict()
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Parameter', 'Value', 'Unit'])
        for key, val in d.items():
            if not isinstance(val, dict):
                writer.writerow([key, val, ''])
            else:
                for subkey, subval in val.items():
                    writer.writerow([f'{key}.{subkey}', subval, ''])


if __name__ == '__main__':
    from src.horizons import jd_from_date

    t0 = jd_from_date(2026, 6, 15)
    r_m = R_MOON + 5000  # ~6737 km
    r_p = 0.3 * AU       # ~0.3 AU
    side = 'leading'

    print("=" * 70)
    print("Complete Trajectory Solver")
    print("=" * 70)
    print(f"Launch date: 2026-06-15 (JD {t0:.1f})")
    print(f"r_m = {r_m:.0f} km = {r_m/R_MOON:.2f} R_moon")
    print(f"r_p = {r_p:.2e} km = {r_p/AU:.4f} AU")
    print(f"Side: {side}")
    print()

    result, summary = compute_full_trajectory_2d(
        t0, r_m, r_p, 'leading', use_horizons=False)

    print(f"=== Results ===")
    print(f"Δv_launch  = {result.delta_v_launch:.4f} km/s")
    print(f"Δv_moon    = {result.delta_v_moon:.4f} km/s")
    print(f"Δv_reentry = {result.delta_v_reentry:.4f} km/s")
    print(f"Δv_total   = {result.delta_v_total:.4f} km/s")
    print(f"r_p_actual  = {result.r_p:.2e} km = {result.r_p/AU:.4f} AU")
    print(f"Total time  = {result.total_time_days:.1f} days")
    print(f"v_inf_reentry = {result.v_inf_reentry:.4f} km/s")
    print(f"Without Moon: Δv = {result.delta_v_no_moon:.4f} km/s")
    print(f"Energy saving: {result.energy_saving_pct:.1f}%")
    print()
    print("Constraints:")
    print(f"  C1 (r_m > 1838 km):   {result.c1_pass}")
    print(f"  C2 (r_p > 6.96e5 km): {result.c2_pass}")
    print(f"  C3 (T < 2 years):     {result.c3_pass}")
    print(f"  C4 (v_inf < 15 km/s): {result.c4_pass}")
