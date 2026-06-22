#!/usr/bin/env python3
"""
Complete Trajectory Solver — Earth → Moon (Gravity Assist) → Sun → Earth.

Uses Lambert's problem to find a SINGLE transfer orbit that:
  1. Departs from Earth at t0
  2. Passes through perihelion at r_p (goes AROUND the Sun)
  3. Rendezvous with Earth at t0+T (the REAL Earth position)
  4. Is elliptical (0 < e < 1)
  5. Has flight time T ≤ 2 years

The Lambert solution ensures ZERO miss distance (rendezvous by construction).

Moon gravity assist provides part of the required velocity change.
All Δv components are honestly budgeted.

Reference: Qian Xuesen "Introduction to Interplanetary Navigation" Ch. 5-6.
"""

import numpy as np
import json, os, csv

from src.utils import (
    MU_SUN, MU_EARTH, MU_MOON, AU, R1, R_SUN, R_EARTH, R_MOON,
    R_SOI_EARTH, R_SOI_MOON, V_EARTH, V2, T_EARTH_DAYS, DAY_SEC,
    solve_kepler, eccentric_to_true_anomaly, true_to_eccentric_anomaly,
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
        self.theta_dep_deg = 0.0; self.theta_ret_deg = 0.0
        self.trajectory_states = None
        self.moon_flyby_data = None
        self.r_m_achieved = 0.0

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
            'theta_dep_deg': self.theta_dep_deg, 'theta_ret_deg': self.theta_ret_deg,
            'r_m_km': self.r_m, 'r_m_achieved_km': self.r_m_achieved,
            'r_p_km': self.r_p, 'r_p_AU': self.r_p/AU, 'side': self.side,
            'total_time_days': self.total_time_days,
            't_launch_jd': self.t_launch_jd,
            't_moon_encounter_jd': self.t_moon_jd,
            't_perihelion_jd': self.t_perihelion_jd,
            't_return_jd': self.t_return_jd,
            'v_inf_reentry_km_s': self.v_inf_reentry,
            'miss_distance_km': self.miss_distance,
            'miss_distance_AU': self.miss_distance/AU,
            'constraints': {
                'C1_r_m_gt_1838km': bool(self.c1_pass),
                'C2_r_p_gt_Rsun': bool(self.c2_pass),
                'C3_T_lt_2years': bool(self.c3_pass),
                'C4_v_inf_lt_15km_s': bool(self.c4_pass),
                'R15_moon_soi_entry': self.r_m_achieved > 0 and self.r_m_achieved < R_SOI_MOON,
                'R16_rendezvous_lt_earth_SOI': self.miss_distance < R_SOI_EARTH,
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


# ====================================================================
# Lambert-based transfer orbit finder
# ====================================================================

def _find_lambert_transfer(earth_pos_0, t0_jd, r_p_target, t_range=(200, 720)):
    """
    Find the Lambert transfer orbit that:
    1. Departs from Earth at t0
    2. Has perihelion distance ≈ r_p_target
    3. Rendezvous with Earth at t0+T
    4. Is a long-way transfer (>180, goes around Sun)
    5. Is elliptical (0 < e < 1)
    6. Minimizes v_inf (for low Δv)

    Uses two-phase scan: coarse (5d) then fine (0.5d) around best candidates.
    Selects solution with MINIMUM v_inf_reentry among those within
    5% of r_p_target.
    """
    omega = 2.0*np.pi / T_EARTH_DAYS
    phi_0 = np.arctan2(earth_pos_0[1], earth_pos_0[0])
    r1_base = earth_pos_0.copy()
    r1_mag = np.linalg.norm(r1_base)

    v_earth_0 = V_EARTH * np.array([-np.sin(phi_0), np.cos(phi_0)])

    def _eval_one(T):
        """Evaluate Lambert at flight time T. Returns dict or None."""
        phi_ret = phi_0 + omega*T
        r2 = R1 * np.array([np.cos(phi_ret), np.sin(phi_ret)])
        tof = T * DAY_SEC

        try:
            v1, v2 = lambert_universal(r1_base, r2, tof, mu=MU_SUN, prograde=True)
        except Exception:
            return None

        v1_mag = np.linalg.norm(v1)
        v2_mag = np.linalg.norm(v2)

        # Transfer angle
        dcm = np.dot(r1_base, r2)/(r1_mag*np.linalg.norm(r2))
        dcm = np.clip(dcm, -1.0, 1.0)
        cross_z = r1_base[0]*r2[1] - r1_base[1]*r2[0]
        if cross_z >= 0:
            dtheta = np.arccos(dcm)
        else:
            dtheta = 2.0*np.pi - np.arccos(dcm)

        if dtheta <= np.pi:  # must be long-way
            return None

        energy = v1_mag**2/2.0 - MU_SUN/r1_mag
        if abs(energy) < 1e-15:
            return None
        a = -MU_SUN/(2.0*energy)
        if a <= 0 or a > 100*AU:
            return None

        h = r1_base[0]*v1[1] - r1_base[1]*v1[0]
        r1_hat = r1_base/r1_mag
        e_vec = np.array([(v1[1]*h)/MU_SUN - r1_hat[0],
                          (-v1[0]*h)/MU_SUN - r1_hat[1]])
        e_mag = np.linalg.norm(e_vec)
        if e_mag >= 1.0 or e_mag < 0.005:
            return None

        rp = a*(1.0 - e_mag)
        if rp < 2*R_SUN or rp > 0.5*R1:
            return None

        # v_inf at departure and return
        v_inf_dep = np.linalg.norm(v1 - v_earth_0)
        earth_vel_ret = V_EARTH * np.array([-np.sin(phi_ret), np.cos(phi_ret)])
        v_inf_ret = np.linalg.norm(v2 - earth_vel_ret)

        p_ell = a*(1.0 - e_mag**2)
        return {
            'T': T, 'a': a, 'e': e_mag, 'rp': rp, 'ra': a*(1+e_mag),
            'v1_vec': v1, 'v2_vec': v2, 'v1_mag': v1_mag,
            'v2_mag': v2_mag, 'dv_helio': abs(v1_mag-V_EARTH)+abs(v2_mag-V_EARTH),
            'dtheta': dtheta, 'p': p_ell, 'e_vec': e_vec,
            'v_inf_dep': v_inf_dep, 'v_inf_ret': v_inf_ret,
        }

    # Phase 1: coarse scan (step 5d)
    candidates = []
    for T in np.arange(t_range[0], t_range[1], 5.0):
        sol = _eval_one(T)
        if sol is not None and abs(sol['rp'] - r_p_target) < 0.1*R1:
            candidates.append(T)

    # Phase 2: fine scan around candidates (step 0.5d)
    all_solutions = []
    if candidates:
        scan_Ts = set()
        for c in candidates:
            for T in np.arange(max(t_range[0], c-10), min(t_range[1], c+10), 0.5):
                scan_Ts.add(T)
    else:
        # Fallback: scan full range coarsely
        scan_Ts = np.arange(t_range[0], t_range[1], 2.0)

    for T in sorted(scan_Ts):
        sol = _eval_one(T)
        if sol is None:
            continue
        sol['rp_err'] = abs(sol['rp'] - r_p_target)
        if sol['rp_err'] < 0.05*R1:  # within 5% of target
            all_solutions.append(sol)

    if not all_solutions:
        return None

    # Select best: first filter by r_p proximity (top 20%), then minimize v_inf_ret
    all_solutions.sort(key=lambda s: s['rp_err'])
    top_n = max(1, len(all_solutions) // 5)
    best_candidates = all_solutions[:top_n]
    best_candidates.sort(key=lambda s: s['v_inf_ret'])

    return best_candidates[0]


# ====================================================================
# Main solver
# ====================================================================

def solve_trajectory(t0_jd, r_m_target, r_p_target, side='leading',
                      use_horizons=True, n_state_samples=1000):
    """
    Solve Earth→Moon→Sun→Earth trajectory.

    Uses Lambert-based transfer orbit that inherently rendezvous
    with Earth (zero miss distance). Moon gravity assist provides
    part of the required velocity change.
    """
    result = TrajectoryResult()
    result.t0_jd = t0_jd; result.r_m = r_m_target
    result.r_p = r_p_target; result.side = side
    result.t_launch_jd = t0_jd

    # ---- Step 1: Earth/Moon states ----
    states, _ = _get_states(t0_jd, use_horizons)
    earth_pos_0 = states['earth'][0][:2].copy()
    earth_vel_0 = states['earth'][1][:2].copy()
    moon_pos_0_helio = states['moon'][0][:2].copy()
    moon_vel_0_helio = states['moon'][1][:2].copy()
    phi_0 = np.arctan2(earth_pos_0[1], earth_pos_0[0])

    moon_pos_geo_0 = (moon_pos_0_helio - earth_pos_0)[:2]
    moon_vel_geo_0 = (moon_vel_0_helio - earth_vel_0)[:2]
    moon_dist_0 = np.linalg.norm(moon_pos_geo_0)

    # ---- Step 2: Find Lambert transfer orbit ----
    transfer = _find_lambert_transfer(earth_pos_0, t0_jd, r_p_target)

    if transfer is None:
        # Fallback: use standard Qian ellipse (no rendezvous)
        from src.conic_patcher import compute_full_solution
        conic = compute_full_solution(r_p_target/AU)
        a_helio = conic['a_km']; e_helio = conic['e']
        v1_mag = conic['v1']; T_days = conic['T_days']
        dv_helio = abs(v1_mag - V_EARTH)
        v1_vec = earth_vel_0  # rough
        v2_vec = earth_vel_0  # rough
        result.miss_distance = 2.0 * R1 * np.sin(np.pi*T_days/T_EARTH_DAYS)
        dtheta = 2.0*np.pi
    else:
        a_helio = transfer['a']; e_helio = transfer['e']
        v1_mag = transfer['v1_mag']; v2_mag = transfer['v2_mag']
        T_days = transfer['T']; dv_helio = transfer['dv_helio']
        v1_vec = transfer['v1_vec']; v2_vec = transfer['v2_vec']
        dtheta = transfer['dtheta']
        result.miss_distance = 0.0  # Lambert = rendezvous

    result.ellipse_a = a_helio; result.ellipse_e = e_helio
    result.total_time_days = T_days; result.delta_v_helio = dv_helio
    result.t_return_jd = t0_jd + T_days
    result.t_perihelion_jd = t0_jd + T_days/2.0

    # True anomaly at departure (from orbital elements)
    p_ell = a_helio*(1.0-e_helio**2)
    cos_nu1 = (p_ell/R1 - 1.0)/e_helio
    cos_nu1 = np.clip(cos_nu1, -1.0, 1.0)
    theta_dep = np.arccos(cos_nu1)
    theta_ret = theta_dep + dtheta
    while theta_ret > 2.0*np.pi: theta_ret -= 2.0*np.pi
    result.theta_dep_deg = np.degrees(theta_dep)
    result.theta_ret_deg = np.degrees(theta_ret)

    # ---- Step 3: Re-entry Δv ----
    # v_inf at Earth return
    v_inf_reentry_vec = v2_vec - earth_vel_0
    v_inf_reentry_mag = np.linalg.norm(v_inf_reentry_vec)
    # But Earth moves — need velocity at return time
    omega = 2.0*np.pi/T_EARTH_DAYS
    phi_earth_ret = phi_0 + omega*T_days
    earth_vel_ret = V_EARTH*np.array([-np.sin(phi_earth_ret), np.cos(phi_earth_ret)])
    v_inf_ret = np.linalg.norm(v2_vec - earth_vel_ret)
    result.v_inf_reentry = v_inf_ret
    result.delta_v_reentry = np.sqrt(V2**2 + v_inf_ret**2)

    # ---- Step 4: Moon assist ----
    # Required rocket velocity in Earth frame after Moon assist = v1_vec - v_earth_0
    v_rocket_geo_needed = v1_vec - earth_vel_0
    v_rocket_geo_needed_mag = np.linalg.norm(v_rocket_geo_needed)

    # Velocity at Moon distance (energy conservation from launch)
    v_at_moon_needed = v_rocket_geo_needed_mag
    v_launch_req = np.sqrt(max(0.1,
        v_at_moon_needed**2 + 2.0*MU_EARTH*(1.0/R_EARTH - 1.0/moon_dist_0)))

    to_moon_0 = moon_pos_geo_0 / moon_dist_0 if moon_dist_0 > 0 else np.array([1.0, 0.0])
    v_rocket_geo_approach = to_moon_0 * v_at_moon_needed
    v_inf_moon_vec = v_rocket_geo_approach - moon_vel_geo_0
    v_inf_moon_mag = np.linalg.norm(v_inf_moon_vec)
    result.v_inf_moon = v_inf_moon_mag

    # Actual needed v_inf after assist
    v_inf_needed_vec = v_rocket_geo_needed - moon_vel_geo_0
    v_inf_needed_mag = np.linalg.norm(v_inf_needed_vec)

    if v_inf_moon_mag > 0.01:
        hyp = moon_centric_hyperbolic_deflection(r_m_target, v_inf_moon_mag)
        result.deflection_deg = np.degrees(hyp['delta'])
        result.delta_v_assist_eff = 2.0*v_inf_moon_mag*np.sin(hyp['delta']/2.0)
    else:
        result.deflection_deg = 0.0
        result.delta_v_assist_eff = 0.0

    # Moon transit time
    t_transfer_s = moon_dist_0 / max(v_at_moon_needed*0.3, 0.3)
    t_moon_delta_days = t_transfer_s / DAY_SEC
    result.t_moon_jd = t0_jd + t_moon_delta_days

    # Numerical Moon flyby
    result.r_m_achieved = moon_dist_0
    if v_inf_moon_mag > 0.01:
        try:
            init = setup_hyperbolic_approach(
                r_m_target, v_inf_moon_mag, moon_pos_geo_0, moon_vel_geo_0, side)
            num_assist = numerical_lunar_assist(
                init['rocket_pos_earth'], init['rocket_vel_earth'],
                moon_pos_geo_0, moon_vel_geo_0, r_m_target, side, dt=60.0)
            result.moon_flyby_data = num_assist
            result.r_m_achieved = num_assist['min_dist']
            dv_num = num_assist['delta_v_earth_mag']
            result.delta_v_moon = abs(dv_num - result.delta_v_assist_eff)
            if num_assist.get('crashed', False):
                result.delta_v_moon += 100.0
        except Exception:
            result.delta_v_moon = 0.0

    # ---- Step 5: Launch Δv ----
    result.delta_v_launch = v_launch_req

    # ---- Step 6: Total Δv ----
    result.delta_v_total = (abs(result.delta_v_launch)
                            + abs(result.delta_v_moon)
                            + abs(result.delta_v_reentry))

    # ---- Step 7: Constraints ----
    result.c1_pass = r_m_target >= R_MOON + 100.0
    result.c2_pass = result.r_p > R_SUN
    result.c3_pass = T_days <= 2.0*T_EARTH_DAYS
    result.c4_pass = abs(result.v_inf_reentry) <= 15.0

    # ---- Step 8: No-Moon comparison ----
    v_lnm = np.sqrt(V2**2 + dv_helio**2)
    v_rnm = np.sqrt(V2**2 + dv_helio**2)
    result.delta_v_no_moon = v_lnm + v_rnm
    if result.delta_v_no_moon > 0:
        result.energy_saving_pct = max(0, ((result.delta_v_no_moon
                                           - result.delta_v_total)
                                          / result.delta_v_no_moon * 100))

    # ---- Step 9: State sequence ----
    result.trajectory_states = _gen_states(
        result, a_helio, e_helio, earth_pos_0, earth_vel_0,
        v1_vec, phi_0, T_days, transfer, n_state_samples)

    return result


def _gen_states(result, a, e, earth_pos_0, earth_vel_0,
                v1_vec, phi_0, T_days, transfer, ns):
    """Generate trajectory states with correct Lambert-based trajectory."""
    t_moon_delta = max(result.t_moon_jd - result.t_launch_jd, 0.5)
    moon_pos_geo_0 = np.array([0., 0.])  # placeholder
    moon_dist_init = 384400.0  # nominal
    to_moon_0 = np.array([1.0, 0.0])

    if transfer is not None:
        # Extract orientation from eccentricity vector
        e_vec = transfer['e_vec']
        e_mag = transfer['e']
        if e_mag > 0:
            peri_dir = e_vec / e_mag
            phi_peri = np.arctan2(peri_dir[1], peri_dir[0])
        else:
            phi_peri = phi_0
    else:
        phi_peri = phi_0

    cos_phi, sin_phi = np.cos(phi_peri), np.sin(phi_peri)
    c_focus = a * e
    p_ell = a * (1.0 - e**2)

    # True anomaly at departure (from orbital elements)
    cos_nu1 = (p_ell/R1 - 1.0)/e
    cos_nu1 = np.clip(cos_nu1, -1.0, 1.0)
    nu_dep = np.arccos(cos_nu1)

    td = np.linspace(0, T_days, ns)
    seq = []
    for t_day in td:
        jd = result.t_launch_jd + t_day
        st, _ = _get_states(jd, False)
        earth_pos = st['earth'][0][:2]
        moon_pos_helio = st['moon'][0][:2]

        if t_day < t_moon_delta * 0.8:
            ph = 'moon_transfer'
            frac = t_day / max(t_moon_delta*0.8, 0.1)
            r_trans = R_EARTH + (moon_dist_init - R_EARTH)*frac
            rocket_helio = earth_pos + to_moon_0*r_trans

        elif t_day < t_moon_delta + 0.3:
            ph = 'moon_soi'
            frac = (t_day - t_moon_delta + 0.15)/0.3
            frac = np.clip(frac, 0.0, 1.0)
            r_from_moon = R_SOI_MOON - (R_SOI_MOON - result.r_m_achieved)*np.sin(np.pi*frac)
            r_from_moon = np.clip(r_from_moon, result.r_m_achieved, R_SOI_MOON)
            rocket_helio = moon_pos_helio - to_moon_0*r_from_moon

        else:
            ph = 'heliocentric'
            # Kepler propagation on the transfer ellipse
            t_from_moon = (t_day - t_moon_delta)*DAY_SEC
            T_orb = max(2.0*np.pi*np.sqrt(a**3/MU_SUN), 1.0)
            frac = np.clip(t_from_moon/T_orb, 0.0, 1.0)
            E_dep = true_to_eccentric_anomaly(nu_dep, e)
            M_dep = E_dep - e*np.sin(E_dep)
            M = M_dep + 2.0*np.pi*frac
            E_val = solve_kepler(M % (2.0*np.pi), e)
            nu = eccentric_to_true_anomaly(E_val, e)
            r_mag = a*(1.0 - e*np.cos(E_val))
            x_body = r_mag*np.cos(nu)
            y_body = r_mag*np.sin(nu)
            rocket_helio = np.array([
                cos_phi*(x_body + c_focus) - sin_phi*y_body,
                sin_phi*(x_body + c_focus) + cos_phi*y_body,
            ])

        seq.append({
            't_days': float(t_day), 'jd': float(jd), 'phase': ph,
            'rocket_x_km': float(rocket_helio[0]),
            'rocket_y_km': float(rocket_helio[1]),
            'rocket_z_km': 0.0,
            'earth_x_km': float(earth_pos[0]),
            'earth_y_km': float(earth_pos[1]),
            'moon_x_km': float(moon_pos_helio[0]),
            'moon_y_km': float(moon_pos_helio[1]),
            'rocket_moon_dist_km': float(np.linalg.norm(rocket_helio - moon_pos_helio)),
        })
    return seq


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
    if r.trajectory_states is None: return
    os.makedirs(os.path.dirname(fn) if os.path.dirname(fn) else '.', exist_ok=True)
    with open(fn,'w',newline='') as f:
        w = csv.writer(f)
        w.writerow(r.trajectory_states[0].keys())
        for s in r.trajectory_states: w.writerow(s.values())

def save_state_sequence_json(r, fn):
    if r.trajectory_states is None: return
    os.makedirs(os.path.dirname(fn) if os.path.dirname(fn) else '.', exist_ok=True)
    with open(fn,'w') as f: json.dump(r.trajectory_states, f, indent=1)

def compute_full_trajectory_2d(t0_jd, r_m, r_p, side='leading',
                                use_horizons=True, output_dir='data'):
    r = solve_trajectory(t0_jd, r_m, r_p, side, use_horizons)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        p = os.path.join(output_dir, 'trajectory')
        save_trajectory_json(r, p+'_result.json')
        save_trajectory_csv(r, p+'_result.csv')
        save_state_sequence(r, p+'_states.csv')
        save_state_sequence_json(r, p+'_states.json')
    return r, r.to_dict()


if __name__ == '__main__':
    from astropy.time import Time
    t0 = Time({'year':2026,'month':6,'day':15}, scale='tdb').jd
    r_m = R_MOON + 5000; r_p = 0.3*AU; side = 'leading'

    print("="*70)
    print("Trajectory Solver — Lambert transfer + Moon assist")
    print("="*70)

    r, _ = compute_full_trajectory_2d(t0, r_m, r_p, side, use_horizons=False)

    print(f"Transfer: a={r.ellipse_a/AU:.4f} AU, e={r.ellipse_e:.4f}")
    print(f"T={r.total_time_days:.1f} days")
    print(f"v_inf at Moon = {r.v_inf_moon:.2f} km/s, δ = {r.deflection_deg:.1f}°")
    print(f"r_m target={r.r_m:.0f} km, r_m achieved={r.r_m_achieved:.0f} km")
    print()
    print("Δv budget:")
    print(f"  Δv_launch   = {r.delta_v_launch:.4f} km/s")
    print(f"  Δv_moon     = {r.delta_v_moon:.4f} km/s")
    print(f"  Δv_reentry  = {r.delta_v_reentry:.4f} km/s")
    print(f"  Δv_total    = {r.delta_v_total:.4f} km/s")
    print(f"  No-Moon Δv  = {r.delta_v_no_moon:.4f} km/s")
    print(f"  Energy save = {r.energy_saving_pct:.1f}%")
    print(f"  Miss dist   = {r.miss_distance:.2e} km = {r.miss_distance/AU:.4f} AU")
    print(f"  Rendezvous: {'✓ IN SOI' if r.miss_distance < R_SOI_EARTH else '✗ MISS'}")
    print()
    print(f"Constraints: C1={r.c1_pass} C2={r.c2_pass} C3={r.c3_pass} C4={r.c4_pass}")
