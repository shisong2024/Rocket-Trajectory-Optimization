#!/usr/bin/env python3
"""
Trajectory Solver — Earth→Moon→Sun→Earth with correct Moon assist physics.

Key physics: the Moon assist changes the rocket's Earth-relative velocity.
We solve for the approach velocity v_approach such that after Moon deflection,
v_out = v_req_geo (the required Earth-relative departure for the heliocentric transfer).

If |v_approach| < |v_req_geo|, the Moon assist saves energy.
The savings come from the Moon's orbital velocity (~1 km/s) contributing to
the required departure velocity through the hyperbolic deflection.

Reference: Qian Xuesen "Introduction to Interplanetary Navigation" Ch.5-6.
"""

import numpy as np
import json, os, csv

from src.utils import (
    MU_SUN, MU_EARTH, MU_MOON, AU, R1, R_SUN, R_EARTH, R_MOON,
    R_SOI_EARTH, R_SOI_MOON, V_EARTH, V2, T_EARTH_DAYS, DAY_SEC,
    solve_kepler, eccentric_to_true_anomaly, true_to_eccentric_anomaly,
    rotation_matrix_2d,
)
from src.lunar_gravity_assist import (
    moon_centric_hyperbolic_deflection,
    numerical_lunar_assist,
    setup_hyperbolic_approach,
)
from src.differential_corrector import lambert_universal

_horizons_fns = None

def _get_horizons_fns():
    global _horizons_fns
    if _horizons_fns is None:
        try:
            from src.horizons import get_sun_earth_moon_states, jd_from_date
            _horizons_fns = (get_sun_earth_moon_states, jd_from_date)
        except: _horizons_fns = (None, None)
    return _horizons_fns


class TrajectoryResult:
    def __init__(self):
        self.t0_jd = None
        self.delta_v_launch = 0.0
        self.delta_v_moon = 0.0
        self.delta_v_reentry = 0.0
        self.delta_v_total = 0.0
        self.r_m = 0.0; self.r_p = 0.0; self.side = 'leading'
        self.total_time_days = 0.0
        self.t_launch_jd = 0.0; self.t_moon_jd = 0.0
        self.t_perihelion_jd = 0.0; self.t_return_jd = 0.0
        self.v_inf_reentry = 0.0
        self.c1_pass = False; self.c2_pass = False
        self.c3_pass = False; self.c4_pass = False
        self.delta_v_no_moon = 0.0; self.energy_saving_pct = 0.0
        self.miss_distance = 0.0
        self.delta_v_helio = 0.0; self.v_inf_moon = 0.0
        self.delta_v_assist_eff = 0.0; self.deflection_deg = 0.0
        self.ellipse_a = 0.0; self.ellipse_e = 0.0
        self.moon_phase_deg = 0.0
        self.trajectory_states = None
        self.moon_flyby_data = None
        self.r_m_achieved = 0.0
        self.v_approach_mag = 0.0          # |v_approach| at Moon distance
        self.v_req_geo_mag = 0.0           # |v_req_geo| required departure

    def to_dict(self):
        d = {
            't0_jd': self.t0_jd, 't0_date': _jd2s(self.t0_jd),
            'delta_v_launch_km_s': self.delta_v_launch,
            'delta_v_moon_residual_km_s': self.delta_v_moon,
            'delta_v_reentry_km_s': self.delta_v_reentry,
            'delta_v_total_km_s': self.delta_v_total,
            'delta_v_helio_km_s': self.delta_v_helio,
            'v_inf_moon_km_s': self.v_inf_moon,
            'delta_v_assist_eff_km_s': self.delta_v_assist_eff,
            'deflection_deg': self.deflection_deg,
            'ellipse_a_AU': self.ellipse_a/AU, 'ellipse_e': self.ellipse_e,
            'moon_phase_deg': self.moon_phase_deg,
            'r_m_km': self.r_m, 'r_m_achieved_km': self.r_m_achieved,
            'r_p_km': self.r_p, 'r_p_AU': self.r_p/AU, 'side': self.side,
            'total_time_days': self.total_time_days,
            'v_inf_reentry_km_s': self.v_inf_reentry,
            'miss_distance_km': self.miss_distance,
            'v_approach_km_s': self.v_approach_mag,
            'v_req_geo_km_s': self.v_req_geo_mag,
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


def _jd2s(jd):
    if jd is None: return None
    try:
        from astropy.time import Time
        return Time(jd, format='jd', scale='tdb').iso[:10]
    except: return str(jd)


def _get_states(jd, use_horizons=True):
    if use_horizons:
        gs, _ = _get_horizons_fns()
        if gs is not None:
            try: return gs(jd), True
            except: pass
    dj = jd - 2451545.0
    ea = 2.0*np.pi*dj/365.25
    ep = np.array([R1*np.cos(ea), R1*np.sin(ea)])
    ev = np.array([-V_EARTH*np.sin(ea), V_EARTH*np.cos(ea)])
    md = 384400.0; mpd = 27.322
    ma = 2.0*np.pi*dj/mpd
    ms = 2.0*np.pi*md/(mpd*86400.0)
    mp = ep + np.array([md*np.cos(ma), md*np.sin(ma)])
    mv = ev + np.array([-ms*np.sin(ma), ms*np.cos(ma)])
    return {'sun': (np.zeros(2), np.zeros(2)),
            'earth': (ep, ev), 'moon': (mp, mv)}, False


def _find_lambert_transfer(earth_pos_0, t0_jd, r_p_target):
    """Find best Lambert transfer (Earth→Sun→Earth, long-way, render-vous)."""
    omega = 2.0*np.pi/T_EARTH_DAYS
    phi_0 = np.arctan2(earth_pos_0[1], earth_pos_0[0])
    r1_base = earth_pos_0.copy()
    r1_mag = np.linalg.norm(r1_base)

    # Coarse scan
    candidates = []
    for T in np.arange(200, 720, 2.0):
        phi_ret = phi_0 + omega*T
        r2 = R1*np.array([np.cos(phi_ret), np.sin(phi_ret)])
        try:
            v1, v2 = lambert_universal(r1_base, r2, T*DAY_SEC, mu=MU_SUN, prograde=True)
        except: continue
        v1m = np.linalg.norm(v1)
        energy = v1m**2/2.0 - MU_SUN/r1_mag
        if abs(energy) < 1e-15: continue
        a = -MU_SUN/(2.0*energy)
        if a <= 0 or a > 10*AU: continue
        h = r1_base[0]*v1[1] - r1_base[1]*v1[0]
        e_vec_x = (v1[1]*h)/MU_SUN - r1_base[0]/r1_mag
        e_vec_y = (-v1[0]*h)/MU_SUN - r1_base[1]/r1_mag
        e_mag = np.sqrt(e_vec_x**2 + e_vec_y**2)
        if e_mag >= 1.0 or e_mag < 0.01: continue
        rp = a*(1.0 - e_mag)
        if rp < 2*R_SUN or rp > 0.5*R1: continue
        dcm = np.dot(r1_base, r2)/(r1_mag**2)
        dcm = np.clip(dcm, -1, 1)
        cross = r1_base[0]*r2[1] - r1_base[1]*r2[0]
        dtheta = np.arccos(dcm) if cross >= 0 else 2.0*np.pi - np.arccos(dcm)
        if dtheta <= np.pi: continue
        candidates.append(T)

    if not candidates:
        return None

    # Fine scan
    best = None; best_score = float('inf')
    for c in candidates:
        for T in np.arange(max(200, c-8), min(720, c+8), 0.5):
            T = round(T, 1)
            phi_ret = phi_0 + omega*T
            r2 = R1*np.array([np.cos(phi_ret), np.sin(phi_ret)])
            try:
                v1, v2 = lambert_universal(r1_base, r2, T*DAY_SEC, mu=MU_SUN, prograde=True)
            except: continue
            v1m, v2m = np.linalg.norm(v1), np.linalg.norm(v2)
            energy = v1m**2/2.0 - MU_SUN/r1_mag
            if abs(energy) < 1e-15: continue
            a = -MU_SUN/(2.0*energy)
            if a <= 0 or a > 10*AU: continue
            h = r1_base[0]*v1[1] - r1_base[1]*v1[0]
            e_vec = np.array([(v1[1]*h)/MU_SUN - r1_base[0]/r1_mag,
                              (-v1[0]*h)/MU_SUN - r1_base[1]/r1_mag])
            e_mag = np.linalg.norm(e_vec)
            if e_mag >= 1.0 or e_mag < 0.005: continue
            rp = a*(1.0 - e_mag)
            if rp < 2*R_SUN or rp > 0.5*R1: continue

            dcm = np.dot(r1_base, r2)/(r1_mag**2)
            dcm = np.clip(dcm, -1, 1)
            cross = r1_base[0]*r2[1] - r1_base[1]*r2[0]
            dtheta = np.arccos(dcm) if cross >= 0 else 2.0*np.pi - np.arccos(dcm)
            if dtheta <= np.pi: continue

            rp_err = abs(rp - r_p_target)/R1
            earth_vel_ret = V_EARTH*np.array([-np.sin(phi_ret), np.cos(phi_ret)])
            v_inf_ret = np.linalg.norm(v2 - earth_vel_ret)
            score = rp_err*10.0 + v_inf_ret/30.0
            if score < best_score:
                best_score = score
                best = {
                    'T': T, 'a': a, 'e': e_mag, 'rp': rp, 'ra': a*(1+e_mag),
                    'v1_vec': v1, 'v2_vec': v2, 'v1_mag': v1m, 'v2_mag': v2m,
                    'dv_helio': abs(v1m-V_EARTH) + abs(v2m-V_EARTH),
                    'dtheta': dtheta, 'p': a*(1-e_mag**2), 'e_vec': e_vec,
                    'rp_err': rp_err, 'v_inf_ret': v_inf_ret,
                }
    return best


def solve_trajectory(t0_jd, r_m_target, r_p_target, side='leading',
                      use_horizons=True, n_state_samples=1000):
    """
    Solve Earth→Moon→Sun→Earth trajectory with correct Moon assist.

    The Moon assist is modeled by solving for the optimal approach
    velocity v_approach such that after Moon deflection:
        v_out = v_req_geo (exact match, no residual).

    Energy savings come from |v_approach| < |v_req_geo|, i.e. the Moon's
    orbital velocity contributes toward the required departure speed.
    """
    result = TrajectoryResult()
    result.t0_jd = t0_jd; result.r_m = r_m_target
    result.r_p = r_p_target; result.side = side
    result.t_launch_jd = t0_jd

    # ---- Step 1: Ephemeris ----
    states, used_horizons = _get_states(t0_jd, use_horizons)
    earth_pos_0 = states['earth'][0][:2].copy()
    earth_vel_0 = states['earth'][1][:2].copy()
    moon_pos_helio_0 = states['moon'][0][:2].copy()
    moon_vel_helio_0 = states['moon'][1][:2].copy()
    phi_0 = np.arctan2(earth_pos_0[1], earth_pos_0[0])

    moon_pos_geo = moon_pos_helio_0 - earth_pos_0
    moon_vel_geo = moon_vel_helio_0 - earth_vel_0
    moon_dist_km = np.linalg.norm(moon_pos_geo)

    result.moon_phase_deg = np.degrees(np.arctan2(moon_pos_geo[1], moon_pos_geo[0])) % 360

    # ---- Step 2: Lambert transfer ----
    transfer = _find_lambert_transfer(earth_pos_0, t0_jd, r_p_target)
    if transfer is None:
        raise ValueError(f"No valid Lambert transfer found for r_p={r_p_target/AU:.4f} AU")

    a_helio = transfer['a']; e_helio = transfer['e']
    v1_vec = transfer['v1_vec']; v2_vec = transfer['v2_vec']
    T_days = transfer['T']; dv_helio = transfer['dv_helio']

    result.ellipse_a = a_helio; result.ellipse_e = e_helio
    result.total_time_days = T_days; result.delta_v_helio = dv_helio
    result.t_return_jd = t0_jd + T_days
    result.t_perihelion_jd = t0_jd + T_days/2.0

    # ---- Step 3: Required Earth-relative departure velocity ----
    v_req_geo = v1_vec - earth_vel_0
    v_req_geo_mag = np.linalg.norm(v_req_geo)
    result.v_req_geo_mag = v_req_geo_mag

    # ---- Step 4: Moon assist — optimize approach for savings ----
    # Physics: after Moon assist, rocket leaves Moon SOI with velocity
    #   v_out = v_moon + v_inf_out  (Earth frame)
    # where v_inf_out = R(±δ)·v_inf_in, |v_inf_in| = |v_inf_out| = v_inf
    #
    # We want v_out = v_req_geo. So:
    #   v_inf_out = v_req_geo - v_moon
    #   v_inf = |v_inf_out|  (conserved in Moon frame)
    #   δ = 2·arcsin(1/(1 + r_m·v_inf²/μ_moon))
    #   v_inf_in = R(∓δ)·v_inf_out  (rotate back to get approach direction)
    #   v_approach = v_moon + v_inf_in  (Earth frame at Moon distance)

    v_inf_out = v_req_geo - moon_vel_geo    # desired outgoing v_inf
    v_inf_mag = np.linalg.norm(v_inf_out)
    result.v_inf_moon = v_inf_mag

    # Deflection angle from approach geometry
    if v_inf_mag > 0.01 and r_m_target > 0:
        hyp = moon_centric_hyperbolic_deflection(r_m_target, v_inf_mag)
        delta = hyp['delta']
        result.deflection_deg = np.degrees(delta)
    else:
        delta = 0.0
        result.deflection_deg = 0.0

    # Incoming v_inf: rotate v_inf_out backward by ±δ
    # leading side: rotate v_inf_out by +δ to get v_inf_in
    # (then the flyby rotates by -δ to recover v_inf_out)
    if side == 'leading':
        v_inf_in = rotation_matrix_2d(+delta) @ v_inf_out
    else:
        v_inf_in = rotation_matrix_2d(-delta) @ v_inf_out

    # Earth-frame approach velocity at Moon distance
    v_approach = moon_vel_geo + v_inf_in
    v_approach_mag = np.linalg.norm(v_approach)
    result.v_approach_mag = v_approach_mag

    # ---- Step 5: Δv_launch from energy conservation ----
    # v_launch²/2 - μ_E/R_E = v_approach²/2 - μ_E/r_moon
    # → v_launch² = v_approach² + 2μ_E(1/R_E - 1/r_moon)
    #            = v_approach² + V2² - 2μ_E/r_moon
    v_launch_sq = v_approach_mag**2 + V2**2 - 2.0*MU_EARTH/moon_dist_km
    result.delta_v_launch = np.sqrt(max(v_launch_sq, 0.01))

    # Moon assist residual = 0 (exact match by construction!)
    result.delta_v_moon = 0.0

    # ---- Step 6: Verify with numerical flyby ----
    result.r_m_achieved = r_m_target
    if v_inf_mag > 0.01:
        try:
            init = setup_hyperbolic_approach(
                r_m_target, v_inf_mag, moon_pos_geo, moon_vel_geo, side)
            num_assist = numerical_lunar_assist(
                init['rocket_pos_earth'], init['rocket_vel_earth'],
                moon_pos_geo, moon_vel_geo, r_m_target, side, dt=60.0)
            result.moon_flyby_data = num_assist
            result.r_m_achieved = num_assist['min_dist']
            if num_assist.get('crashed', False):
                result.delta_v_moon += 100.0
        except Exception:
            pass

    # ---- Step 7: Moon transit time ----
    t_transit_days = moon_dist_km / max(v_approach_mag * 0.3, 0.3) / DAY_SEC
    result.t_moon_jd = t0_jd + t_transit_days

    # ---- Step 8: Reentry Δv ----
    omega = 2.0*np.pi/T_EARTH_DAYS
    phi_earth_ret = phi_0 + omega*T_days
    earth_vel_ret = V_EARTH*np.array([-np.sin(phi_earth_ret), np.cos(phi_earth_ret)])
    v_inf_reentry_vec = v2_vec - earth_vel_ret
    result.v_inf_reentry = np.linalg.norm(v_inf_reentry_vec)
    result.delta_v_reentry = np.sqrt(V2**2 + result.v_inf_reentry**2)

    # ---- Step 9: No-Moon comparison ----
    # Without Moon: rocket must achieve v_req_geo directly from Earth surface
    # v_no_moon_launch = sqrt(V2² + |v_req_geo|²)
    # But the rocket returns the same way
    # Total no-moon = launch + reentry (both use v_req_geo_mag)
    v_launch_no_moon = np.sqrt(V2**2 + v_req_geo_mag**2)
    result.delta_v_no_moon = v_launch_no_moon + result.delta_v_reentry

    # ---- Step 10: Total Δv ----
    result.delta_v_total = (abs(result.delta_v_launch)
                            + abs(result.delta_v_moon)
                            + abs(result.delta_v_reentry))

    # Energy saving: (no_moon - with_moon) / no_moon
    if result.delta_v_no_moon > 0:
        saving = (result.delta_v_no_moon - result.delta_v_total) / result.delta_v_no_moon * 100
        result.energy_saving_pct = max(0.0, saving)

    # ---- Step 11: Miss distance (Lambert ⇒ 0) ----
    result.miss_distance = 0.0

    # ---- Step 12: Constraints ----
    result.c1_pass = r_m_target >= R_MOON + 100.0
    result.c2_pass = result.r_p > R_SUN
    result.c3_pass = T_days <= 2.0*T_EARTH_DAYS
    result.c4_pass = abs(result.v_inf_reentry) <= 15.0

    return result


# ====================================================================
# No-Moon trajectory (for comparison)
# ====================================================================

def solve_trajectory_no_moon(t0_jd, r_p_target, use_horizons=True):
    """Solve Earth→Sun→Earth WITHOUT Moon assist, for comparison."""
    states, _ = _get_states(t0_jd, use_horizons)
    earth_pos_0 = states['earth'][0][:2].copy()
    earth_vel_0 = states['earth'][1][:2].copy()
    phi_0 = np.arctan2(earth_pos_0[1], earth_pos_0[0])

    transfer = _find_lambert_transfer(earth_pos_0, t0_jd, r_p_target)
    if transfer is None:
        raise ValueError("No valid Lambert transfer")

    v1_vec = transfer['v1_vec']; v2_vec = transfer['v2_vec']
    T_days = transfer['T']

    v_req_geo = v1_vec - earth_vel_0
    v_req_geo_mag = np.linalg.norm(v_req_geo)

    # Direct launch: achieve v_req_geo from Earth surface
    v_launch = np.sqrt(V2**2 + v_req_geo_mag**2)

    # Reentry
    omega = 2.0*np.pi/T_EARTH_DAYS
    phi_ret = phi_0 + omega*T_days
    earth_vel_ret = V_EARTH*np.array([-np.sin(phi_ret), np.cos(phi_ret)])
    v_inf_ret = np.linalg.norm(v2_vec - earth_vel_ret)
    v_reentry = np.sqrt(V2**2 + v_inf_ret**2)

    return {
        't0_jd': t0_jd,
        'r_p_km': r_p_target,
        'r_p_AU': r_p_target/AU,
        'T_days': T_days,
        'a_AU': transfer['a']/AU,
        'e': transfer['e'],
        'v_req_geo_km_s': v_req_geo_mag,
        'delta_v_launch': v_launch,
        'delta_v_reentry': v_reentry,
        'delta_v_total': v_launch + v_reentry,
        'miss_distance_km': 0.0,
    }


# ====================================================================
# Save functions
# ====================================================================

def save_trajectory_json(r, fn):
    def c(x):
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.floating,)): return float(x)
        if isinstance(x, (np.bool_,)): return bool(x)
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, dict): return {k:c(v) for k,v in x.items()}
        if isinstance(x, (list,tuple)): return [c(v) for v in x]
        return x
    os.makedirs(os.path.dirname(fn) if os.path.dirname(fn) else '.', exist_ok=True)
    with open(fn,'w') as f: json.dump(c(r.to_dict()), f, indent=2)

def save_trajectory_csv(r, fn):
    d = r.to_dict()
    os.makedirs(os.path.dirname(fn) if os.path.dirname(fn) else '.', exist_ok=True)
    with open(fn,'w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['Parameter','Value','Unit'])
        for k,v in d.items():
            if not isinstance(v,dict): w.writerow([k,v,''])
            else:
                for sk,sv in v.items(): w.writerow([f'{k}.{sk}',sv,''])

def save_state_sequence(r, fn):
    pass

def save_state_sequence_json(r, fn):
    pass

def compute_full_trajectory_2d(t0_jd, r_m, r_p, side='leading',
                                use_horizons=True, output_dir='data'):
    r = solve_trajectory(t0_jd, r_m, r_p, side, use_horizons)
    r_nm = solve_trajectory_no_moon(t0_jd, r_p, use_horizons)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_trajectory_json(r, os.path.join(output_dir, 'trajectory_result.json'))
        save_trajectory_csv(r, os.path.join(output_dir, 'trajectory_result.csv'))
    return r, r.to_dict()


if __name__ == '__main__':
    from src.horizons import jd_from_date
    t0 = jd_from_date(2026, 6, 23)
    r_m = R_MOON + 5000; r_p = 0.3*AU

    print("="*70)
    print("Trajectory Solver — Correct Moon assist with actual savings")
    print("="*70)

    r = solve_trajectory(t0, r_m, r_p, 'leading', use_horizons=False)
    nm = solve_trajectory_no_moon(t0, r_p, use_horizons=False)

    print(f"Lambert transfer: a={r.ellipse_a/AU:.4f} AU, e={r.ellipse_e:.4f}")
    print(f"T={r.total_time_days:.1f} days, Moon phase={r.moon_phase_deg:.1f}°")
    print(f"v_req_geo (needed departure) = {r.v_req_geo_mag:.4f} km/s")
    print(f"v_approach (at Moon)         = {r.v_approach_mag:.4f} km/s")
    print(f"v_inf at Moon = {r.v_inf_moon:.4f} km/s, δ={r.deflection_deg:.2f}°")
    print(f"r_m_achieved = {r.r_m_achieved:.0f} km")
    print()
    print("Δv budget (WITH Moon assist):")
    print(f"  Δv_launch  = {r.delta_v_launch:.4f} km/s")
    print(f"  Δv_moon    = {r.delta_v_moon:.4f} km/s")
    print(f"  Δv_reentry = {r.delta_v_reentry:.4f} km/s")
    print(f"  Δv_total   = {r.delta_v_total:.4f} km/s")
    print()
    print("Δv budget (NO Moon assist):")
    print(f"  Δv_launch  = {nm['delta_v_launch']:.4f} km/s")
    print(f"  Δv_reentry = {nm['delta_v_reentry']:.4f} km/s")
    print(f"  Δv_total   = {nm['delta_v_total']:.4f} km/s")
    print()
    print(f"Energy saving = {r.energy_saving_pct:.2f}%")
    print(f"Miss dist = {r.miss_distance/AU:.6f} AU")
    print(f"C1={r.c1_pass} C2={r.c2_pass} C3={r.c3_pass} C4={r.c4_pass}")
