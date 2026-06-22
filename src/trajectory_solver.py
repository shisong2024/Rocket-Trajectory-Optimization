#!/usr/bin/env python3
"""
Complete Trajectory Solver — Earth → Moon (Gravity Assist) → Sun → Earth.

Physics:
  Phase 1: Rocket launches from Earth surface, travels to Moon SOI
  Phase 2: Moon gravity assist — hyperbolic deflection in Moon frame
  Phase 3: Heliocentric transfer — Lambert arc from Earth(t0) to Earth(t0+T)
  Phase 4: Reentry — capture at Earth return

The Moon assist effectiveness DEPENDS ON MOON PHASE (orbital position).
This is the source of date-dependent variation in the annual scan.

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
        self.theta_dep_deg = 0.0; self.moon_phase_deg = 0.0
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
            'moon_phase_deg': self.moon_phase_deg,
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
    """Get Sun/Earth/Moon states at JD. Returns dict + bool(used_Horizons)."""
    if use_horizons:
        gs, _ = _get_horizons_fns()
        if gs is not None:
            try: return gs(jd), True
            except: pass
    # Fallback: analytical circular orbits (J2000 ecliptic, 2D)
    dj = jd - 2451545.0
    earth_angle = 2.0*np.pi*dj/365.25
    ep = np.array([R1*np.cos(earth_angle), R1*np.sin(earth_angle)])
    ev = np.array([-V_EARTH*np.sin(earth_angle), V_EARTH*np.cos(earth_angle)])
    # Moon: circular orbit around Earth, period 27.322 days
    moon_dist = 384400.0; moon_period_days = 27.322
    moon_angle = 2.0*np.pi*dj/moon_period_days
    moon_speed = 2.0*np.pi*moon_dist/(moon_period_days*86400.0)
    mp = ep + np.array([moon_dist*np.cos(moon_angle), moon_dist*np.sin(moon_angle)])
    mv = ev + np.array([-moon_speed*np.sin(moon_angle), moon_speed*np.cos(moon_angle)])
    return {'sun': (np.zeros(2), np.zeros(2)),
            'earth': (ep, ev), 'moon': (mp, mv)}, False


# ====================================================================
# Lambert transfer orbit finder
# ====================================================================

def _find_lambert_transfer(earth_pos_0, t0_jd, r_p_target):
    """
    Find the best Lambert transfer (Earth→Sun→Earth) with perihelion ≈ r_p_target.

    Searches T in [200, 720] days for long-way (>180°) elliptical solutions.
    Returns dict with transfer parameters, or None.

    Key selection criterion: minimizes v_inf at return (for low reentry Δv).
    """
    omega = 2.0*np.pi/T_EARTH_DAYS
    phi_0 = np.arctan2(earth_pos_0[1], earth_pos_0[0])
    r1_base = earth_pos_0.copy()
    r1_mag = np.linalg.norm(r1_base)

    # Phase 1: coarse scan (step 2d) to find candidate T ranges
    candidates = []
    for T in np.arange(200, 720, 2.0):
        phi_ret = phi_0 + omega*T
        r2 = R1*np.array([np.cos(phi_ret), np.sin(phi_ret)])
        try:
            v1, v2 = lambert_universal(r1_base, r2, T*DAY_SEC, mu=MU_SUN, prograde=True)
        except Exception:
            continue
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
        if dtheta <= np.pi: continue  # must go around Sun
        candidates.append(T)

    if not candidates:
        return None

    # Phase 2: fine scan around candidates (step 0.5d)
    best = None
    best_score = float('inf')
    seen = set()
    for c in candidates:
        for T in np.arange(max(200, c-8), min(720, c+8), 0.5):
            T = round(T, 1)
            if T in seen: continue
            seen.add(T)
            phi_ret = phi_0 + omega*T
            r2 = R1*np.array([np.cos(phi_ret), np.sin(phi_ret)])
            try:
                v1, v2 = lambert_universal(r1_base, r2, T*DAY_SEC, mu=MU_SUN, prograde=True)
            except Exception:
                continue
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

            # Score: combine r_p match + v_inf at return
            rp_err = abs(rp - r_p_target)/R1
            earth_vel_ret = V_EARTH*np.array([-np.sin(phi_ret), np.cos(phi_ret)])
            v_inf_ret = np.linalg.norm(v2 - earth_vel_ret)
            score = rp_err*10.0 + v_inf_ret/30.0  # normalize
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


# ====================================================================
# Main solver — with Moon-phase-dependent assist
# ====================================================================

def solve_trajectory(t0_jd, r_m_target, r_p_target, side='leading',
                      use_horizons=True, n_state_samples=1000):
    """
    Solve Earth→Moon→Sun→Earth trajectory.

    Moon assist effectiveness depends on the Moon's orbital phase
    (position relative to Earth). This creates date-dependent variation.

    Parameters
    ----------
    t0_jd : float — launch Julian date
    r_m_target : float — target closest approach to Moon (km)
    r_p_target : float — target perihelion distance (km)
    side : str — 'leading' or 'trailing'
    use_horizons : bool
    n_state_samples : int
    """
    result = TrajectoryResult()
    result.t0_jd = t0_jd; result.r_m = r_m_target
    result.r_p = r_p_target; result.side = side
    result.t_launch_jd = t0_jd

    # ---- Step 1: Ephemeris at launch date ----
    states, used_horizons = _get_states(t0_jd, use_horizons)
    earth_pos_0 = states['earth'][0][:2].copy()
    earth_vel_0 = states['earth'][1][:2].copy()
    moon_pos_helio_0 = states['moon'][0][:2].copy()
    moon_vel_helio_0 = states['moon'][1][:2].copy()
    phi_0 = np.arctan2(earth_pos_0[1], earth_pos_0[0])

    # Moon geocentric state
    moon_pos_geo = moon_pos_helio_0 - earth_pos_0
    moon_vel_geo = moon_vel_helio_0 - earth_vel_0
    moon_dist_km = np.linalg.norm(moon_pos_geo)

    # Moon phase angle (angle of Earth-Moon line in Earth frame)
    result.moon_phase_deg = np.degrees(np.arctan2(moon_pos_geo[1], moon_pos_geo[0])) % 360

    # ---- Step 2: Lambert transfer orbit ----
    transfer = _find_lambert_transfer(earth_pos_0, t0_jd, r_p_target)

    if transfer is None:
        # Fallback: standard Qian ellipse (no true rendezvous, miss will be large)
        from src.conic_patcher import compute_full_solution
        conic = compute_full_solution(r_p_target/AU)
        a_helio = conic['a_km']; e_helio = conic['e']
        v1_mag = conic['v1']; T_days = conic['T_days']
        v1_vec = earth_vel_0  # placeholder
        v2_vec = earth_vel_0  # placeholder
        dv_helio = abs(v1_mag - V_EARTH)
    else:
        a_helio = transfer['a']; e_helio = transfer['e']
        v1_mag = transfer['v1_mag']; v2_mag = transfer['v2_mag']
        T_days = transfer['T']; dv_helio = transfer['dv_helio']
        v1_vec = transfer['v1_vec']; v2_vec = transfer['v2_vec']

    result.ellipse_a = a_helio; result.ellipse_e = e_helio
    result.total_time_days = T_days; result.delta_v_helio = dv_helio
    result.t_return_jd = t0_jd + T_days
    result.t_perihelion_jd = t0_jd + T_days/2.0

    # ---- Step 3: Required Earth-relative velocity after Moon assist ----
    v_req_geo = v1_vec - earth_vel_0  # = v∞ needed after leaving Earth
    v_req_geo_mag = np.linalg.norm(v_req_geo)

    # ---- Step 4: Moon assist — DATE-DEPENDENT ----
    # Direction from Earth to Moon (changes daily!)
    em_dir = moon_pos_geo / moon_dist_km if moon_dist_km > 0 else np.array([1.0, 0.0])

    # Rocket approaches Moon along Earth-Moon line
    # Velocity at Moon distance from energy conservation:
    # v_at_moon²/2 - μ_E/moon_dist = v∞²/2
    v_at_moon = np.sqrt(v_req_geo_mag**2 + 2.0*MU_EARTH/moon_dist_km)
    v_approach_geo = em_dir * v_at_moon

    # v_inf at Moon (velocity relative to Moon)
    v_inf_vec = v_approach_geo - moon_vel_geo
    v_inf_moon_mag = np.linalg.norm(v_inf_vec)
    result.v_inf_moon = v_inf_moon_mag

    # Analytical Moon deflection
    if v_inf_moon_mag > 0.01:
        hyp = moon_centric_hyperbolic_deflection(r_m_target, v_inf_moon_mag)
        deflection = hyp['delta']
        result.deflection_deg = np.degrees(deflection)
        result.delta_v_assist_eff = 2.0*v_inf_moon_mag*np.sin(deflection/2.0)
    else:
        deflection = 0.0
        result.deflection_deg = 0.0
        result.delta_v_assist_eff = 0.0

    # Rotate v_inf by deflection angle
    if side == 'leading':
        rot_angle = -deflection
    else:
        rot_angle = +deflection
    rot = rotation_matrix_2d(rot_angle)
    v_inf_out = rot @ v_inf_vec

    # Rocket Earth-relative velocity AFTER Moon assist
    v_ach_geo = moon_vel_geo + v_inf_out

    # Moon assist residual = mismatch between achieved and required
    dv_moon_vec = v_req_geo - v_ach_geo
    dv_moon_mag = np.linalg.norm(dv_moon_vec)

    # Numerical Moon flyby verification
    result.r_m_achieved = moon_dist_km
    if v_inf_moon_mag > 0.01:
        try:
            init = setup_hyperbolic_approach(
                r_m_target, v_inf_moon_mag, moon_pos_geo, moon_vel_geo, side)
            num_assist = numerical_lunar_assist(
                init['rocket_pos_earth'], init['rocket_vel_earth'],
                moon_pos_geo, moon_vel_geo, r_m_target, side, dt=60.0)
            result.moon_flyby_data = num_assist
            result.r_m_achieved = num_assist['min_dist']
            if num_assist.get('crashed', False):
                dv_moon_mag += 100.0
        except Exception:
            pass

    result.delta_v_moon = dv_moon_mag

    # ---- Step 5: Launch Δv ----
    # From Earth surface: v_launch²/2 - μ_E/R_E = v_at_moon²/2 - μ_E/moon_dist
    # → v_launch² = v_at_moon² + 2μ_E(1/R_E - 1/moon_dist)
    result.delta_v_launch = np.sqrt(v_at_moon**2 + 2.0*MU_EARTH*(1.0/R_EARTH - 1.0/moon_dist_km))

    # ---- Step 6: Moon transit time ----
    t_transit_days = moon_dist_km / max(v_at_moon*0.3, 0.3) / DAY_SEC
    result.t_moon_jd = t0_jd + t_transit_days

    # ---- Step 7: Reentry Δv ----
    omega = 2.0*np.pi/T_EARTH_DAYS
    phi_earth_ret = phi_0 + omega*T_days
    earth_vel_ret = V_EARTH*np.array([-np.sin(phi_earth_ret), np.cos(phi_earth_ret)])
    v_inf_reentry_vec = v2_vec - earth_vel_ret
    result.v_inf_reentry = np.linalg.norm(v_inf_reentry_vec)
    result.delta_v_reentry = np.sqrt(V2**2 + result.v_inf_reentry**2)

    # ---- Step 8: Miss distance (Lambert ⇒ rendezvous) ----
    if transfer is not None:
        result.miss_distance = 0.0  # Lambert = rendezvous by construction
    else:
        # Fallback miss estimate
        omega = 2.0*np.pi/T_EARTH_DAYS
        result.miss_distance = 2.0*R1*np.sin(np.pi*T_days/T_EARTH_DAYS)

    # ---- Step 9: Total Δv ----
    result.delta_v_total = (abs(result.delta_v_launch)
                            + abs(result.delta_v_moon)
                            + abs(result.delta_v_reentry))

    # ---- Step 10: Constraints ----
    result.c1_pass = r_m_target >= R_MOON + 100.0
    result.c2_pass = result.r_p > R_SUN
    result.c3_pass = T_days <= 2.0*T_EARTH_DAYS
    result.c4_pass = abs(result.v_inf_reentry) <= 15.0

    # ---- Step 11: No-Moon comparison ----
    v_lnm = np.sqrt(V2**2 + v_req_geo_mag**2)
    v_rnm = np.sqrt(V2**2 + result.v_inf_reentry**2)
    result.delta_v_no_moon = v_lnm + v_rnm
    if result.delta_v_no_moon > 0:
        result.energy_saving_pct = max(0, ((result.delta_v_no_moon
                                           - result.delta_v_total)
                                          / result.delta_v_no_moon*100))

    # ---- Step 12: State sequence ----
    result.trajectory_states = _gen_states(
        result, a_helio, e_helio, earth_pos_0, transfer,
        phi_0, T_days, v2_vec, n_state_samples)

    return result


def _gen_states(result, a, e, earth_pos_0, transfer, phi_0, T_days, v2_vec, ns):
    """Generate trajectory states."""
    t_moon_delta = max(result.t_moon_jd - result.t_launch_jd, 0.5)
    td = np.linspace(0, T_days, ns)
    seq = []

    # Periapsis direction
    if transfer is not None and 'e_vec' in transfer:
        e_vec = transfer['e_vec']
        em = np.linalg.norm(e_vec)
        peri_dir = e_vec/em if em > 0 else np.array([np.cos(phi_0), np.sin(phi_0)])
        phi_peri = np.arctan2(peri_dir[1], peri_dir[0])
    else:
        phi_peri = phi_0

    cos_phi, sin_phi = np.cos(phi_peri), np.sin(phi_peri)
    c_focus = a*e
    p_ell = a*(1-e**2)
    cos_nu1 = (p_ell/R1 - 1.0)/e
    cos_nu1 = np.clip(cos_nu1, -1.0, 1.0)
    nu_dep = np.arccos(cos_nu1)

    for t_day in td:
        jd = result.t_launch_jd + t_day
        st, _ = _get_states(jd, False)
        earth_pos = st['earth'][0][:2]
        moon_pos_helio = st['moon'][0][:2]

        if t_day < t_moon_delta*0.8:
            ph = 'moon_transfer'
            frac = t_day/max(t_moon_delta*0.8, 0.1)
            r_trans = R_EARTH + (384400.0 - R_EARTH)*frac
            rocket_helio = earth_pos + np.array([r_trans, 0.0])
        elif t_day < t_moon_delta + 0.3:
            ph = 'moon_soi'
            rocket_helio = moon_pos_helio.copy()
        else:
            ph = 'heliocentric'
            t_from_moon = (t_day - t_moon_delta)*DAY_SEC
            T_orb = max(2.0*np.pi*np.sqrt(a**3/MU_SUN), 1.0)
            E_dep = true_to_eccentric_anomaly(nu_dep, e)
            M_dep = E_dep - e*np.sin(E_dep)
            M = M_dep + 2.0*np.pi*t_from_moon/T_orb
            E_val = solve_kepler(M % (2.0*np.pi), e)
            nu = eccentric_to_true_anomaly(E_val, e)
            r_mag = a*(1.0 - e*np.cos(E_val))
            x_body = r_mag*np.cos(nu)
            y_body = r_mag*np.sin(nu)
            rocket_helio = np.array([
                cos_phi*(x_body+c_focus) - sin_phi*y_body,
                sin_phi*(x_body+c_focus) + cos_phi*y_body,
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
    r_m = R_MOON + 5000; r_p = 0.3*AU

    print("="*70)
    print("Trajectory Solver — Moon-phase-dependent assist")
    print("="*70)
    r = solve_trajectory(t0, r_m, r_p, 'leading', use_horizons=False)
    print(f"Ellipse: a={r.ellipse_a/AU:.4f} AU, e={r.ellipse_e:.4f}")
    print(f"T={r.total_time_days:.1f} days, Moon phase={r.moon_phase_deg:.1f}°")
    print(f"v_inf at Moon={r.v_inf_moon:.2f} km/s, δ={r.deflection_deg:.1f}°")
    print()
    print("Δv budget:")
    print(f"  Δv_launch  = {r.delta_v_launch:.4f} km/s")
    print(f"  Δv_moon    = {r.delta_v_moon:.4f} km/s")
    print(f"  Δv_reentry = {r.delta_v_reentry:.4f} km/s")
    print(f"  Δv_total   = {r.delta_v_total:.4f} km/s")
    print(f"  Miss dist  = {r.miss_distance/AU:.4f} AU "
          f"({'✓' if r.miss_distance < R_SOI_EARTH else '✗'})")
    print(f"  C1={r.c1_pass} C2={r.c2_pass} C3={r.c3_pass} C4={r.c4_pass}")
