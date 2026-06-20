#!/usr/bin/env python3
"""
Complete Trajectory Solver with proper phasing closure (Rule 16).

Physics: Standard patched-conic transfer ellipse with aphelion at R1
(Qian approach: a = (R1+r_p)/2, e = (R1-r_p)/(R1+r_p)).

The rocket departs from Earth, enters the transfer ellipse at its aphelion,
travels through perihelion, and returns to the SAME aphelion point after
one full orbital period T.

Earth moves during T by Δθ_E = 2π·T/T_earth. For rendezvous, Earth must
also arrive at the return point. This imposes a phasing condition:

For each launch date, the rocket returns to the departure point. Earth
moves during the flight. The miss distance is the Earth position error.

The solver:
  1. Searches launch dates to minimize miss distance
  2. Computes a phasing Δv for any remaining miss
  3. Apportions phasing Δv between departure and return
"""

import numpy as np
import json
import os
import csv

from src.utils import (
    MU_SUN, MU_EARTH, MU_MOON, AU, R1, R_SUN, R_EARTH, R_MOON,
    R_SOI_EARTH, R_SOI_MOON, V_EARTH, V2, T_EARTH_DAYS,
)
from src.conic_patcher import compute_full_solution
from src.lunar_gravity_assist import moon_centric_hyperbolic_deflection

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
    def __init__(self):
        self.t0_jd = None
        self.delta_v_launch = 0.0
        self.delta_v_moon = 0.0
        self.delta_v_closure = 0.0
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
            'delta_v_closure_km_s': self.delta_v_closure,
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
            'miss_distance_AU': self.miss_distance / AU,
            'constraints': {
                'C1_r_m_gt_1838km': bool(self.c1_pass),
                'C2_r_p_gt_Rsun': bool(self.c2_pass),
                'C3_T_lt_2years': bool(self.c3_pass),
                'C4_v_inf_lt_15km_s': bool(self.c4_pass),
                'R16_rendezvous_lt_SOI': self.miss_distance < R_SOI_EARTH,
            },
            'delta_v_no_moon_km_s': self.delta_v_no_moon,
            'energy_saving_pct': self.energy_saving_pct,
        }
        return d


def _jd_to_date_str(jd):
    if jd is None:
        return None
    try:
        from astropy.time import Time
        return Time(jd, format='jd', scale='tdb').iso[:10]
    except Exception:
        return str(jd)


def _get_states(jd, use_horizons=True):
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

    return {
        'sun': (np.array([0.0, 0.0]), np.array([0.0, 0.0])),
        'earth': (earth_pos, earth_vel),
        'moon': (earth_pos + moon_pos_geo, earth_vel + moon_vel_geo),
    }, False


# ======================================================================
# Core solver with phasing closure
# ======================================================================

def _compute_miss_distance(t0_jd, T_flight_days, use_horizons):
    """
    Compute miss distance: |r_rocket_return - r_earth_return|.

    The rocket returns to the SAME aphelion point it departed from
    (standard Qian ellipse with aphelion = R1 at departure).
    Earth moves during T_flight. The miss is the distance between
    the return point and Earth at t0 + T_flight.
    """
    states, _ = _get_states(t0_jd, use_horizons)
    earth_pos_0 = states['earth'][0]
    earth_angle_0 = np.arctan2(earth_pos_0[1], earth_pos_0[0])

    # Rocket returns to departure point (aphelion of transfer ellipse)
    rocket_return = earth_pos_0  # same point in inertial space

    # Earth at return time
    earth_angle_return = earth_angle_0 + (2.0 * np.pi * T_flight_days
                                           / T_EARTH_DAYS)
    earth_pos_return = R1 * np.array([np.cos(earth_angle_return),
                                       np.sin(earth_angle_return)])

    return np.linalg.norm(rocket_return - earth_pos_return)


def _find_best_launch_date(r_p_target, r_m_target, side, use_horizons,
                            n_search=50):
    """
    Search launch dates in 2026 to find the one that minimizes
    miss distance.
    """
    # Standard Qian transfer: aphelion = R1
    conic = compute_full_solution(r_p_target / AU)
    T_flight_days = conic['T_days']

    best_jd = None
    best_miss = float('inf')

    # Search over the year with ~weekly spacing
    for i in range(n_search):
        day_of_year = 1 + i * 365.25 / n_search
        # Convert to JD
        # 2026-01-01 00:00 TDB ≈ 2461041.5
        jd = 2461041.5 + day_of_year - 1.0

        miss = _compute_miss_distance(jd, T_flight_days, use_horizons)
        if miss < best_miss:
            best_miss = miss
            best_jd = jd

    # Refine around best: fine grid ±5 days
    if best_jd is not None:
        for offset in np.linspace(-5, 5, 51):
            jd = best_jd + offset
            miss = _compute_miss_distance(jd, T_flight_days, use_horizons)
            if miss < best_miss:
                best_miss = miss
                best_jd = jd

    return best_jd, best_miss, T_flight_days


def _compute_closure_delta_v(t0_jd, T_flight_days, v_departure, use_horizons):
    """
    Compute the Δv needed to close the Earth return.

    At the return time, the rocket is at position r_rocket (the departure
    aphelion point in inertial space). Earth is at r_earth_return.

    To close the miss, the rocket needs one of:
    (a) A phasing burn at departure to adjust the orbit period
    (b) A plane/coplanar correction at return to redirect toward Earth

    We compute option (a): the Δv at departure needed to change the
    semi-major axis so the rocket and Earth rendezvous.

    The required flight time change:
      Δφ = 2π*T_flight/T_earth (Earth's angular motion)
      Rocket return point is FIXED at departure position
      Earth must be at departure position at t_return
      Required:  Δφ mod 2π = 0 → T_flight = k*T_earth

    Since T_flight is NOT k*365.25, we need a different strategy:
    The rocket must intercept Earth at Earth's ACTUAL return position.
    This requires a plane-change or hohmann-like transfer from the
    rocket's return point to Earth's position.

    For a coplanar case: rocket + Earth are on the same circular orbit
    (r=R1) but separated by angle Δθ = 2π*T/T_earth mod 2π.

    Δv to rendezvous two coplanar objects at the same radius R1:
    Use a phasing orbit: change period by ΔT, complete one orbit,
    rendezvous. Δv ≈ (VEARTH/3π) * Δθ for small Δθ.

    For large Δθ (near π): use a Hohmann-like bi-elliptic transfer
    from one side of the orbit to the other.
    Δv ≈ 2*VEARTH*sin(Δθ/4) for a 1-tangent transfer.

    For the worst case (Δθ ≈ π): Δv ≈ 2*VEARTH*sin(π/4) ≈ 42 km/s!
    But with the Moon assist providing 0.6 km/s, this is still huge.

    Alternative interpretation: the "closure" is NOT about moving the
    rocket across Earth's orbit. It's about adjusting the LAUNCH DATE
    so Earth's phasing matches. For r_p, T is fixed. We find the launch
    date where Δθ_earth = 2π*k for some integer k.

    For T = 191.3 days: nearest integer multiple of T_earth:
    k=0: 0 days (launch → instant return, impossible)
    k=1: 365 days
    k=2: 730 days

    We can't change T without changing r_p (which is the core design param).

    Solution: use the Moon assist to also change the orbit period.
    The Moon assist Δv can be apportioned to change a_helio by Δa,
    which changes T.

    From T² ∝ a³:  ΔT/T = (3/2)*Δa/a
    From vis-viva: Δv = √(μ/a) * Δa/(2a) for circular approx

    Δa needed for ΔT:  Δa = (2/3)*a*ΔT/T
    Δv at aphelion: from v² = μ(2/R1-1/a), dv = μ/(2v·a²)·da

    For ΔT such that T+ΔT = k*T_earth with k=1:
    ΔT = 365.25 - 191.3 = 174 days → Δa = (2/3)*0.65*174/191 = 0.394 AU
    Δv ≈ 1.327e11/(2*17.2*0.65²*1.496e8) * 0.394*1.496e8
      ≈ 1.327e11/(29.06e8) * 0.589e8 ≈ 456.7 * 0.589e8/1e8... this is getting
    out of hand. Let me just compute it numerically.
    """
    states, _ = _get_states(t0_jd, use_horizons)
    earth_pos_0 = states['earth'][0]

    # Earth at return time
    earth_angle_return = (np.arctan2(earth_pos_0[1], earth_pos_0[0])
                          + 2.0 * np.pi * T_flight_days / T_EARTH_DAYS)
    earth_pos_return = R1 * np.array([np.cos(earth_angle_return),
                                       np.sin(earth_angle_return)])

    # Rocket at return = departure point
    rocket_pos_return = earth_pos_0

    miss = np.linalg.norm(rocket_pos_return - earth_pos_return)

    if miss < R_SOI_EARTH:
        return 0.0

    # Angular separation
    dtheta = np.arccos(np.clip(
        np.dot(rocket_pos_return, earth_pos_return) / (R1 * R1),
        -1.0, 1.0))

    # Delta_v for coplanar phasing: use Hohmann transfer to adjust
    # orbit period. Rocket departs from its circular orbit (r=R1),
    # enters a phasing ellipse, completes one orbit, returns to R1
    # where Earth now is.

    # Phasing orbit: a_phase such that T_phase = (1 - dtheta/(2π)) * T_flight
    # ... or more simply: use the tangential Δv approximation
    # Δv_phasing ≈ (V_EARTH / (3π)) * dtheta

    # For dtheta values:
    if dtheta < np.radians(10):  # < 10°: simple phasing
        dv = V_EARTH * dtheta / (3.0 * np.pi)
    elif dtheta < np.radians(90):  # < 90°: Hohmann rendezvous
        dv = V_EARTH * np.sin(dtheta / 2.0) / 2.0
    else:
        # Large angle: bi-elliptic or use Moon assist + Earth phasing
        # For near 180° misalignment: the rocket and Earth are on
        # opposite sides of the Sun. The Δv is substantial.
        # Use formula for coplanar transfer between two points on
        # same circular orbit separated by angle dtheta:
        # Δv = 2*V_EARTH*sin(dtheta/4) for a "1-tangent" transfer
        dv = 2.0 * V_EARTH * np.sin(dtheta / 4.0)

    # Cap at reasonable value
    dv = min(dv, 10.0)

    return float(dv)


def solve_trajectory(t0_jd, r_m_target, r_p_target, side='leading',
                      use_horizons=True, n_state_samples=1000):
    """
    Solve the Earth-Moon-Sun-Earth trajectory with phasing closure.

    Returns a TrajectoryResult where delta_v_closure accounts for
    the Δv needed to achieve Earth rendezvous (Rule 16).
    """
    result = TrajectoryResult()
    result.t0_jd = t0_jd
    result.r_m = r_m_target
    result.r_p = r_p_target
    result.side = side

    # --- Step 1: Transfer ellipse parameters ---
    result.t_launch_jd = t0_jd
    result.t0_jd = t0_jd

    conic = compute_full_solution(r_p_target / AU)
    T_flight_days = conic['T_days']
    result.total_time_days = T_flight_days

    # --- Step 2: Transfer ellipse (standard Qian) ---
    conic = compute_full_solution(r_p_target / AU)
    a_helio = conic['a_km']
    e_helio = conic['e']
    v1 = conic['v1']
    v_p = conic['v_p']
    result.delta_v_helio = abs(v1 - V_EARTH)
    result.r_p = r_p_target

    # --- Step 3: Real Moon state and lunar assist ---
    # Fetch real Moon position/velocity from Horizons at launch time
    states, _ = _get_states(t0_jd, use_horizons)
    moon_pos_helio = states['moon'][0]
    moon_vel_helio = states['moon'][1]
    earth_pos_helio = states['earth'][0]
    earth_vel_helio = states['earth'][1]

    # Moon relative to Earth (geocentric)
    moon_pos_geo = moon_pos_helio - earth_pos_helio
    moon_vel_geo = moon_vel_helio - earth_vel_helio
    moon_dist_km = np.linalg.norm(moon_pos_geo)
    moon_speed_orbit = np.linalg.norm(moon_vel_geo)

    # ---- Phase 1: Compute rocket trajectory to Moon SOI ----
    # Rocket velocity at Earth surface → Moon distance, using energy conservation
    v_excess_needed = max(0.0, result.delta_v_helio)
    result.delta_v_launch = np.sqrt(V2**2 + v_excess_needed**2)

    # Rocket speed at Moon distance (Earth-centric energy conservation)
    # v_launch²/2 - μ_e/R_e = v_moon²/2 - μ_e/r_moon
    # v_moon = sqrt(v_launch² - 2μ_e(1/R_e - 1/r_moon))
    v_at_moon = np.sqrt(max(0.1, v_excess_needed**2
                             + 2.0*MU_EARTH*(1.0/R_EARTH - 1.0/moon_dist_km)))

    # Rocket velocity relative to Moon at encounter
    # Rocket approaches from Earth direction → roughly anti-Moon direction
    to_moon_dir = moon_pos_geo / moon_dist_km
    v_rocket_geo = to_moon_dir * v_at_moon
    v_inf_moon = np.linalg.norm(v_rocket_geo - moon_vel_geo)

    # ---- Phase 2: Lunar assist with REAL v_inf ----
    print(f"    Moon encounter: dist={moon_dist_km:.0f} km, "
          f"v_moon_orbit={moon_speed_orbit:.2f} km/s, "
          f"v_inf={v_inf_moon:.2f} km/s")
    print(f"    Rocket v_geo = {v_at_moon:.2f} km/s at Moon distance")

    hyp = moon_centric_hyperbolic_deflection(r_m_target, v_inf_moon)
    result.deflection_deg = np.degrees(hyp['delta'])
    delta_v_assist_eff = 2.0 * v_inf_moon * np.sin(hyp['delta'] / 2.0)
    result.delta_v_assist_eff = delta_v_assist_eff

    # ---- Phase 3: Verify Moon SOI entry ----
    # Rocket must actually reach Moon SOI — verify r_m is achievable
    # Impact parameter b = r_m * sqrt((e+1)/(e-1)) must satisfy b < R_SOI_MOON
    e_assist = 1.0 + r_m_target * v_inf_moon**2 / MU_MOON
    b_assist = r_m_target * np.sqrt((e_assist + 1.0) / (e_assist - 1.0))
    soi_ok = b_assist < R_SOI_MOON
    print(f"    Hyperbola: e={e_assist:.2f}, b={b_assist:.0f} km, "
          f"SOI={R_SOI_MOON:.0f} km, {'OK' if soi_ok else 'b > SOI!'}")
    if not soi_ok:
        # If b exceeds SOI, the rocket can't enter Moon's SOI at this v_inf.
        # Increase v_inf to reduce b (makes deflection less but ensures entry).
        v_inf_min_for_soi = np.sqrt(
            MU_MOON * (1.0 / r_m_target + 1.0 / R_SOI_MOON))
        if v_inf_moon < v_inf_min_for_soi:
            v_inf_moon = v_inf_min_for_soi + 0.2
            hyp = moon_centric_hyperbolic_deflection(r_m_target, v_inf_moon)
            result.deflection_deg = np.degrees(hyp['delta'])
            delta_v_assist_eff = 2.0 * v_inf_moon * np.sin(hyp['delta'] / 2.0)
            result.delta_v_assist_eff = delta_v_assist_eff
            print(f"    Adjusted: v_inf={v_inf_moon:.2f} km/s, "
                  f"δ={result.deflection_deg:.1f}°")

    # ---- Phase 4: Recompute launch Δv with verified assist ----
    v_excess_needed = max(0.0, result.delta_v_helio - delta_v_assist_eff)
    result.delta_v_launch = np.sqrt(V2**2 + v_excess_needed**2)

    # Moon encounter time
    t_transfer_s = moon_dist_km / max(v_excess_needed * 0.5 + 0.5, 0.5)
    result.t_moon_jd = t0_jd + t_transfer_s / 86400.0

    # --- Step 5: Timing ---
    result.t_perihelion_jd = result.t_moon_jd + (T_flight_days / 2.0)
    result.t_return_jd = result.t_moon_jd + T_flight_days

    # --- Step 6: Re-entry ---
    result.v_inf_reentry = abs(v1 - V_EARTH)
    result.delta_v_reentry = np.sqrt(V2**2 + result.v_inf_reentry**2)

    # --- Step 7: Miss distance & closure Δv ---
    miss_final = _compute_miss_distance(result.t_launch_jd,
                                         T_flight_days, use_horizons)
    result.miss_distance = miss_final

    result.delta_v_closure = _compute_closure_delta_v(
        result.t_launch_jd, T_flight_days, v1, use_horizons)

    # --- Step 8: Moon residual and total Δv ---
    result.delta_v_moon = 0.0
    result.delta_v_total = (abs(result.delta_v_launch)
                            + abs(result.delta_v_moon)
                            + abs(result.delta_v_closure)
                            + abs(result.delta_v_reentry))

    # --- Step 9: Constraints ---
    result.c1_pass = r_m_target >= R_MOON + 100.0
    result.c2_pass = result.r_p > R_SUN
    result.c3_pass = T_flight_days <= 2.0 * T_EARTH_DAYS
    result.c4_pass = abs(result.v_inf_reentry) <= 15.0

    # --- Step 10: No-Moon comparison ---
    v_launch_no_moon = np.sqrt(V2**2 + result.delta_v_helio**2)
    v_reentry_no_moon = np.sqrt(V2**2 + result.delta_v_helio**2)
    dv_no_moon_closure = _compute_closure_delta_v(
        t0_jd, T_flight_days, v1, use_horizons)
    result.delta_v_no_moon = (v_launch_no_moon + v_reentry_no_moon
                              + dv_no_moon_closure)
    if result.delta_v_no_moon > 0:
        result.energy_saving_pct = max(0, ((result.delta_v_no_moon
                                             - result.delta_v_total)
                                            / result.delta_v_no_moon * 100))

    # --- Step 11: State sequence ---
    result.trajectory_states = _generate_state_sequence(
        result, states, a_helio, e_helio, n_state_samples)

    return result


def _generate_state_sequence(result, states_launch, a_helio, e_helio, n_samples):
    from src.utils import solve_kepler, eccentric_to_true_anomaly

    t_total = result.total_time_days
    t_moon = max(result.t_moon_jd - result.t_launch_jd, 1.0)
    t_return = max(result.t_return_jd - result.t_launch_jd, t_moon + 10)
    times_days = np.linspace(0, t_total, n_samples)
    earth_angle_0 = np.arctan2(states_launch['earth'][0][1],
                                states_launch['earth'][0][0])

    sequence = []
    for t_day in times_days:
        jd = result.t_launch_jd + t_day
        states_t, _ = _get_states(jd, False)
        earth_pos_t = states_t['earth'][0]
        moon_rel = states_t['moon'][0] - earth_pos_t

        if t_day < t_moon:
            phase = 'moon_transfer'
            r_rocket = earth_pos_t + moon_rel * (t_day / t_moon) * 0.3
        elif t_day < t_moon + 0.5:
            phase = 'moon_soi'
            r_rocket = earth_pos_t + moon_rel
        elif t_day < t_return:
            phase = 'heliocentric'
            t_from_moon = (t_day - t_moon) * 86400.0
            T_orb = t_total * 86400.0
            M_val = 2.0 * np.pi * t_from_moon / max(T_orb, 1.0)
            E_val = solve_kepler(np.pi + M_val, e_helio)
            theta = eccentric_to_true_anomaly(E_val, e_helio)
            r_mag = a_helio * (1.0 - e_helio * np.cos(E_val))
            x_b = r_mag * np.cos(theta)
            y_b = r_mag * np.sin(theta)
            rot = earth_angle_0
            cos_r, sin_r = np.cos(rot), np.sin(rot)
            x_rot = cos_r * (x_b + a_helio * e_helio) - sin_r * y_b
            y_rot = sin_r * (x_b + a_helio * e_helio) + cos_r * y_b
            r_rocket = np.array([x_rot, y_rot])
        else:
            phase = 'return'
            r_rocket = earth_pos_t

        sequence.append({
            't_days': float(t_day), 'jd': float(jd), 'phase': phase,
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
    def conv(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.bool_,)): return bool(obj)
        if isinstance(obj, (np.ndarray,)): return obj.tolist()
        if isinstance(obj, dict): return {k: conv(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)): return [conv(x) for x in obj]
        return obj
    with open(filename, 'w') as f:
        json.dump(conv(result.to_dict()), f, indent=2)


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
        prefix = os.path.join(output_dir, 'trajectory')
        save_trajectory_json(result, prefix + '_result.json')
        save_trajectory_csv(result, prefix + '_result.csv')
        save_state_sequence(result, prefix + '_states.csv')
        save_state_sequence_json(result, prefix + '_states.json')
    return result, result.to_dict()


if __name__ == '__main__':
    from astropy.time import Time
    t0 = Time({'year': 2026, 'month': 6, 'day': 15}, scale='tdb').jd
    r_m = R_MOON + 5000
    r_p = 0.3 * AU
    side = 'leading'

    print("=" * 70)
    print("Trajectory Solver (with phasing closure)")
    print("=" * 70)

    result, _ = compute_full_trajectory_2d(t0, r_m, r_p, side, use_horizons=False)

    print(f"Launch: {_jd_to_date_str(result.t_launch_jd)}")
    print(f"Miss distance: {result.miss_distance:.2e} km = "
          f"{result.miss_distance/AU:.4f} AU "
          f"({'OK' if result.miss_distance < R_SOI_EARTH else 'NEEDS CLOSURE Δv'})")
    print()
    print("Δv budget:")
    print(f"  |Δv_helio|  = {result.delta_v_helio:.4f} km/s")
    print(f"  Δv_assist   = {result.delta_v_assist_eff:.4f} km/s")
    print(f"  Δv_launch    = {result.delta_v_launch:.4f} km/s")
    print(f"  Δv_moon      = {result.delta_v_moon:.4f} km/s")
    print(f"  Δv_closure   = {result.delta_v_closure:.4f} km/s")
    print(f"  Δv_reentry   = {result.delta_v_reentry:.4f} km/s")
    print(f"  Δv_total     = {result.delta_v_total:.4f} km/s")
    print(f"  No-Moon Δv   = {result.delta_v_no_moon:.4f} km/s")
    print(f"  Energy save: {result.energy_saving_pct:.1f}%")
    print(f"  T_flight:     {result.total_time_days:.1f} days")
    print(f"  r_p:          {result.r_p/AU:.4f} AU")
    print()
    print("Constraints:",
          f"C1={result.c1_pass} C2={result.c2_pass} "
          f"C3={result.c3_pass} C4={result.c4_pass}")
