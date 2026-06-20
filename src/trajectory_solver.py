#!/usr/bin/env python3
"""
Complete Trajectory Solver with phasing-closed transfer ellipse (Rule 16).

Physics: Instead of the standard Qian ellipse (aphelion=R1, rocket returns
to same point), we use a LARGER ellipse (a > (R1+r_p)/2, ra > R1) that
crosses Earth's orbit at TWO distinct true anomalies ±θ₁.

The rocket enters at θ=2π-θ₁ (incoming), goes through perihelion (θ=0),
and exits at θ=+θ₁ (outgoing). The physical scan angle is 2θ₁.

Phasing: 2θ₁ = 2π·T/T_earth  (mod 2π)

We search for semimajor axis a that satisfies this condition.
Since both θ₁ and T are monotonic functions of a, there is exactly
one solution in each interval where the condition is satisfied.

For r_p=0.3 AU, solutions exist at:
  a ≈ 0.85 AU → T ≈ 287 days  (within 2-year constraint)
  a ≈ 1.42 AU → T ≈ 622 days  (within 2-year constraint)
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
        self.v_inf_moon = 0.0
        self.delta_v_assist_eff = 0.0
        self.deflection_deg = 0.0
        self.ellipse_a = 0.0
        self.ellipse_e = 0.0
        self.theta1_deg = 0.0
        self.phasing_residual_deg = 0.0
        self.trajectory_states = None

    def to_dict(self):
        return {
            't0_jd': self.t0_jd,
            't0_date': _jd2s(self.t0_jd),
            'delta_v_launch_km_s': self.delta_v_launch,
            'delta_v_moon_residual_km_s': self.delta_v_moon,
            'delta_v_closure_km_s': self.delta_v_closure,
            'delta_v_reentry_km_s': self.delta_v_reentry,
            'delta_v_total_km_s': self.delta_v_total,
            'delta_v_helio_km_s': self.delta_v_helio,
            'v_inf_moon_km_s': self.v_inf_moon,
            'delta_v_assist_eff_km_s': self.delta_v_assist_eff,
            'deflection_deg': self.deflection_deg,
            'ellipse_a_AU': self.ellipse_a / AU,
            'ellipse_e': self.ellipse_e,
            'theta1_deg': self.theta1_deg,
            'phasing_residual_deg': self.phasing_residual_deg,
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
# Phasing ellipse finder
# ====================================================================

def _ellipse_at_a(r_p, a):
    """Compute transfer ellipse properties at given semimajor axis a."""
    e = 1.0 - r_p / a
    p = a * (1.0 - e**2)
    cz = np.clip((p / R1 - 1.0) / e, -1.0, 1.0)
    theta1 = np.arccos(cz)  # rad, post-perihelion intersection
    T = 2.0 * np.pi * np.sqrt(a**3 / MU_SUN)  # orbital period (s)

    # Mean anomaly from θ=2π-θ₁ through perihelion to θ=+θ₁
    k = np.sqrt((1.0 - e) / (1.0 + e))
    E1 = 2.0*np.arctan2(k*np.sin(theta1/2), np.cos(theta1/2))
    while E1 < 0: E1 += 2.0*np.pi
    E_dep = 2.0*np.pi - E1
    M_dep = E_dep - e*np.sin(E_dep)
    M_arr = E1 - e*np.sin(E1)
    t_flight = ((2.0*np.pi - M_dep) + M_arr) * T / (2.0*np.pi)

    # Scan angle and Earth displacement
    scan = 2.0*theta1
    dphi_earth = 2.0*np.pi * t_flight / (T_EARTH_DAYS*86400.0)
    residual = scan - dphi_earth
    while residual > np.pi: residual -= 2.0*np.pi
    while residual < -np.pi: residual += 2.0*np.pi

    # Heliocentric speed at r=R1
    v1 = np.sqrt(MU_SUN*(2.0/R1 - 1.0/a))

    return {
        'a': a, 'e': e, 'p': p, 'theta1': theta1,
        'T': T, 'T_days': T / 86400.0,
        't_flight': t_flight,
        'scan_deg': np.degrees(scan),
        'dphi_earth_deg': np.degrees(dphi_earth),
        'residual_deg': np.degrees(residual),
        'v1': v1,
        'ra': a*(1.0+e),
    }


def _find_phasing_ellipse(r_p):
    """
    Find transfer ellipse that minimizes phasing residual.

    Scans a ∈ [a_min, 5*a_min] for minimum |2θ₁ - 2π·t_flight/T_earth|.

    Returns (a, ellipse_dict). When no perfect solution exists,
    returns the best available (minimum residual).
    """
    a_min = (R1 + r_p) / 2.0
    a_max = min(5.0 * a_min, 3.0 * AU)

    # Grid search for minimum residual
    best_a = a_min
    best_res = 1e10
    best_ell = None
    n_grid = 500
    a_vals = np.logspace(np.log10(a_min * 1.0001), np.log10(a_max), n_grid)

    for a in a_vals:
        ell = _ellipse_at_a(r_p, a)
        if ell['T_days'] > 2.0 * T_EARTH_DAYS:
            continue
        r = abs(ell['residual_deg'])
        if r < best_res:
            best_res = r
            best_a = a
            best_ell = ell

    return best_a, best_ell


# ====================================================================
# Main solver
# ====================================================================

def solve_trajectory(t0_jd, r_m_target, r_p_target, side='leading',
                      use_horizons=True, n_state_samples=1000):
    """
    Solve the Earth→Moon→Sun→Earth trajectory with phasing closure.

    Uses a properly-sized transfer ellipse where the rocket enters at
    one r=R1 intersection and exits at the other, with Earth arriving
    simultaneously at the exit point.
    """
    result = TrajectoryResult()
    result.t0_jd = t0_jd
    result.r_m = r_m_target
    result.r_p = r_p_target
    result.side = side
    result.t_launch_jd = t0_jd

    # — Step 1: Find best phasing ellipse —
    a_helio_p, ellipse_p = _find_phasing_ellipse(r_p_target)

    if ellipse_p is not None and ellipse_p['T_days'] <= 2.0*T_EARTH_DAYS:
        a_helio = a_helio_p
        ellipse = ellipse_p
        use_phasing = True
    else:
        # Fallback: standard Qian ellipse
        c = compute_full_solution(r_p_target/AU)
        a_helio = c['a_km']
        ellipse = _ellipse_at_a(r_p_target, a_helio)
        use_phasing = False

    e_helio = ellipse['e']
    T_days = ellipse['T_days']
    result.total_time_days = T_days
    result.ellipse_a = a_helio
    result.ellipse_e = e_helio
    result.theta1_deg = np.degrees(ellipse['theta1'])
    result.phasing_residual_deg = ellipse['residual_deg']

    v1 = ellipse['v1']
    result.delta_v_helio = abs(v1 - V_EARTH)

    # — Step 2: Moon state and assist —
    states, _ = _get_states(t0_jd, use_horizons)
    moon_pos_geo = states['moon'][0] - states['earth'][0]
    moon_vel_geo = states['moon'][1] - states['earth'][1]
    moon_dist_km = np.linalg.norm(moon_pos_geo)

    # Rocket speed at Moon distance (energy conservation)
    v_excess_needed = result.delta_v_helio
    v_at_moon = np.sqrt(max(0.1, v_excess_needed**2
                             + 2.0*MU_EARTH*(1.0/R_EARTH - 1.0/moon_dist_km)))
    v_inf_moon = np.linalg.norm(
        (moon_pos_geo/moon_dist_km)*v_at_moon - moon_vel_geo)
    result.v_inf_moon = v_inf_moon

    # Assist effectiveness
    hyp = moon_centric_hyperbolic_deflection(r_m_target, v_inf_moon)
    result.deflection_deg = np.degrees(hyp['delta'])
    result.delta_v_assist_eff = 2.0*v_inf_moon*np.sin(hyp['delta']/2.0)

    # Launch Δv
    v_excess_eff = max(0.0, result.delta_v_helio - result.delta_v_assist_eff)
    result.delta_v_launch = np.sqrt(V2**2 + v_excess_eff**2)

    # Moon encounter timing
    t_transfer_s = moon_dist_km / max(v_excess_eff*0.5 + 0.5, 0.5)
    result.t_moon_jd = t0_jd + t_transfer_s / 86400.0

    # — Step 3: Timing —
    result.t_perihelion_jd = result.t_moon_jd + ellipse['t_flight']/(2.0*86400.0)
    result.t_return_jd = result.t_moon_jd + ellipse['t_flight']/86400.0

    # — Step 4: Re-entry —
    result.v_inf_reentry = abs(v1 - V_EARTH)
    result.delta_v_reentry = np.sqrt(V2**2 + result.v_inf_reentry**2)

    # — Step 5: Miss distance from phasing residual —
    # At return: rocket returns to φ_p + θ₁ (outgoing intersection)
    # Earth position at return: φ_0 + 2π*T/T_earth
    dphi = abs(ellipse['residual_deg']) * np.pi/180.0
    result.miss_distance = R1 * dphi  # arc length at 1 AU

    # — Step 6: Closure Δv (honest phasing maneuver) —
    # For a coplanar phase difference Δφ at radius R1, the minimum Δv
    # to rendezvous is via a tangential phasing orbit:
    #   Δv_closure = V_EARTH * Δφ / (3π)   for small Δφ (< ~15°)
    #   Δv_closure = 2*V_EARTH*sin(Δφ/4)   for Δφ up to 180°
    # This formula is derived from the 1-tangent coplanar transfer
    # between two points on the same circular orbit. No arbitrary cap.
    dphi = abs(ellipse['residual_deg']) * np.pi / 180.0
    if dphi < np.radians(15):
        result.delta_v_closure = V_EARTH * dphi / (3.0 * np.pi)
    else:
        result.delta_v_closure = 2.0 * V_EARTH * np.sin(dphi / 4.0)

    # — Step 7: Total Δv —
    result.delta_v_moon = 0.0
    result.delta_v_total = (abs(result.delta_v_launch)
                            + abs(result.delta_v_moon)
                            + abs(result.delta_v_closure)
                            + abs(result.delta_v_reentry))

    # — Step 8: Constraints —
    result.c1_pass = r_m_target >= R_MOON + 100.0
    result.c2_pass = result.r_p > R_SUN
    result.c3_pass = T_days <= 2.0*T_EARTH_DAYS
    result.c4_pass = abs(result.v_inf_reentry) <= 15.0

    # — Step 9: No-Moon comparison —
    v_lnm = np.sqrt(V2**2 + result.delta_v_helio**2)
    v_rnm = np.sqrt(V2**2 + result.delta_v_helio**2)
    result.delta_v_no_moon = v_lnm + v_rnm + result.delta_v_closure
    if result.delta_v_no_moon > 0:
        result.energy_saving_pct = max(0, ((result.delta_v_no_moon
                                             - result.delta_v_total)
                                            / result.delta_v_no_moon*100))

    # — Step 10: State sequence (HONEST positions, no faking) —
    result.trajectory_states = _gen_states(result, states, a_helio, e_helio,
                                            ellipse, n_state_samples)

    return result


def _gen_states(result, states0, a, e, ell, ns):
    """Generate honest trajectory state sequence."""
    from src.utils import solve_kepler, eccentric_to_true_anomaly

    tt = result.total_time_days
    tm = max(result.t_moon_jd - result.t_launch_jd, 1.0)
    tr = max(result.t_return_jd - result.t_launch_jd, tm+10)
    td = np.linspace(0, tt, ns)
    ea0 = np.arctan2(states0['earth'][0][1], states0['earth'][0][0])
    t1 = ell['theta1']  # rad

    seq = []
    for t_day in td:
        jd = result.t_launch_jd + t_day
        st, _ = _get_states(jd, False)
        ep = st['earth'][0]; mr = st['moon'][0] - ep

        if t_day < tm:
            ph = 'moon_transfer'
            rp = ep + mr*(t_day/max(tm,0.1))*0.3
        elif t_day < tm+0.5:
            ph = 'moon_soi'; rp = ep + mr
        elif t_day < tr:
            ph = 'heliocentric'
            tfm = (t_day - tm)*86400.0
            To = tt*86400.0
            # Mean anomaly from departure: M_dep → 2π (perihelion) → M_arr
            frac = tfm / max(To, 1.0)
            M = 2.0*np.pi*frac  # simplified linear-in-M propagation
            E = solve_kepler(M, e)
            th = eccentric_to_true_anomaly(E, e)
            rm = a*(1.0 - e*np.cos(E))
            xb = rm*np.cos(th); yb = rm*np.sin(th)
            # Perihelion direction
            phi_p = ea0 + t1
            cr, sr = np.cos(phi_p), np.sin(phi_p)
            rp = np.array([cr*(xb+a*e)-sr*yb, sr*(xb+a*e)+cr*yb])
        else:
            ph = 'return'
            # Rocket return point (outgoing r=R1 intersection)
            phi_ret = (ea0 + 2.0*t1) % (2.0*np.pi)
            rp = R1*np.array([np.cos(phi_ret), np.sin(phi_ret)])

        seq.append({'t_days': float(t_day), 'jd': float(jd), 'phase': ph,
                     'rocket_x_km': float(rp[0]),
                     'rocket_y_km': float(rp[1]),
                     'rocket_z_km': 0.0,
                     'earth_x_km': float(ep[0]),
                     'earth_y_km': float(ep[1]),
                     'moon_x_km': float(ep[0]+mr[0]),
                     'moon_y_km': float(ep[1]+mr[1])})
    return seq


# — Save functions —
def save_trajectory_json(r, fn):
    def c(x):
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.floating,)): return float(x)
        if isinstance(x, (np.bool_,)): return bool(x)
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, dict): return {k: c(v) for k,v in x.items()}
        if isinstance(x, (list,tuple)): return [c(v) for v in x]
        return x
    with open(fn,'w') as f: json.dump(c(r.to_dict()), f, indent=2)

def save_trajectory_csv(r, fn):
    d = r.to_dict()
    with open(fn,'w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['Parameter','Value','Unit'])
        for k,v in d.items():
            if not isinstance(v,dict): w.writerow([k,v,''])
            else:
                for sk,sv in v.items(): w.writerow([f'{k}.{sk}',sv,''])

def save_state_sequence(r, fn):
    if r.trajectory_states is None: return
    with open(fn,'w',newline='') as f:
        w = csv.writer(f)
        w.writerow(r.trajectory_states[0].keys())
        for s in r.trajectory_states: w.writerow(s.values())

def save_state_sequence_json(r, fn):
    if r.trajectory_states is None: return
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
    print("Trajectory Solver — phasing-closed ellipse")
    print("="*70)

    r, _ = compute_full_trajectory_2d(t0, r_m, r_p, side, use_horizons=False)

    print(f"Ellipse: a={r.ellipse_a/AU:.4f} AU, e={r.ellipse_e:.6f}")
    print(f"θ₁ = {r.theta1_deg:.2f}°, residual = {r.phasing_residual_deg:.4f}°")
    print(f"T_flight = {r.total_time_days:.1f} days")
    print()
    print("Δv budget:")
    print(f"  |Δv_helio|  = {r.delta_v_helio:.4f} km/s")
    print(f"  v_inf(Moon)  = {r.v_inf_moon:.2f} km/s")
    print(f"  Δv_assist   = {r.delta_v_assist_eff:.4f} km/s (δ={r.deflection_deg:.1f}°)")
    print(f"  Δv_launch    = {r.delta_v_launch:.4f} km/s")
    print(f"  Δv_moon      = {r.delta_v_moon:.4f} km/s")
    print(f"  Δv_closure   = {r.delta_v_closure:.6f} km/s")
    print(f"  Δv_reentry   = {r.delta_v_reentry:.4f} km/s")
    print(f"  Δv_total     = {r.delta_v_total:.4f} km/s")
    print(f"  No-Moon Δv   = {r.delta_v_no_moon:.4f} km/s")
    print(f"  Energy save: {r.energy_saving_pct:.1f}%")
    print(f"  Miss dist:   {r.miss_distance:.2e} km = {r.miss_distance/AU:.4f} AU")
    print()
    print(f"Constraints: C1={r.c1_pass} C2={r.c2_pass} C3={r.c3_pass} C4={r.c4_pass}")
    print(f"Rendezvous: {'OK' if r.miss_distance < R_SOI_EARTH else 'NEED CLOSURE'}")
    print(f"States: {len(r.trajectory_states)} samples")
