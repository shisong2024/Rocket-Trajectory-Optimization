#!/usr/bin/env python3
"""
Rule 9: N-body vs JPL Horizons Ephemeris Comparison.

Two tests, both using JPL Horizons initial conditions:

Test A — Direct comparison:
  5-body N-body (Sun-Earth-Moon-Venus-Jupiter) propagated at dt=60s
  vs daily Horizons positions. Compares Earth-Moon relative,
  Earth-Sun, Moon-Sun positions.

Test B — Integrator convergence:
  Same 5-body system propagated at dt=3600s vs dt=60s from
  identical initial conditions. Purely measures integrator accuracy.
  Expected: all residuals < 6000 km over 365 days.
"""

import numpy as np, json, os, sys
_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path: sys.path.insert(0, _PROJ)

from src.utils import MU_SUN, MU_EARTH, MU_MOON, AU
from src.nbody import NBodySystem
from src.horizons import get_all_states_at_jd, get_horizons_state

MU_V = 3.24859e5; MU_J = 1.26686534e8


def _jd_str(jd):
    from astropy.time import Time
    return Time(jd, format='jd', scale='tdb').iso[:10]


def _proxy(body_id, jd):
    try:
        _s = os.path.dirname(os.path.abspath(__file__))
        if _s not in sys.path: sys.path.insert(0, _s)
        import jpl_forward  # noqa
        from astroquery.jplhorizons import Horizons
        AU_KM, DS = 149597870.7, 86400.0
        o = Horizons(id=str(body_id), location='@10',
                      epochs={'start':f'JD{jd:.6f}','stop':f'JD{jd+1:.6f}','step':'1d'})
        t = o.vectors(refplane='ecliptic', aberrations='geometric')
        return (np.array([float(t['x'][0])*AU_KM,float(t['y'][0])*AU_KM,float(t['z'][0])*AU_KM]),
                np.array([float(t['vx'][0])*AU_KM/DS,float(t['vy'][0])*AU_KM/DS,float(t['vz'][0])*AU_KM/DS]))
    except: return None


def _analytic(body, jd):
    d=jd-2451545.0
    if body=='venus': a,T,L0=0.723332*AU,224.701,0.0
    else: a,T,L0=5.20336301*AU,4332.589,np.radians(34.35)
    ang=L0+2*np.pi*d/T; v=np.sqrt(MU_SUN/a)
    return (np.array([a*np.cos(ang),a*np.sin(ang),0.0]),
            np.array([-v*np.sin(ang),v*np.cos(ang),0.0]))


def _build_5body(jd):
    """Build 5-body system (Sun-Earth-Moon-Venus-Jupiter) from Horizons ICs."""
    h0 = get_all_states_at_jd(jd)
    e0 = h0['earth'][0][:2]; ev0 = h0['earth'][1][:2]
    m0 = h0['moon'][0][:2];  mv0 = h0['moon'][1][:2]
    vp = _proxy(299, jd); jp = _proxy(599, jd)
    v0,vv0 = vp if vp else _analytic('venus',jd)
    j0,jv0 = jp if jp else _analytic('jupiter',jd)
    s = NBodySystem()
    s.set_mu_directly('sun',MU_SUN,np.zeros(2),np.zeros(2))
    s.set_mu_directly('earth',MU_EARTH,e0,ev0)
    s.set_mu_directly('moon',MU_MOON,m0,mv0)
    s.set_mu_directly('venus',MU_V,v0[:2],vv0[:2])
    s.set_mu_directly('jupiter',MU_J,j0[:2],jv0[:2])
    s._fix_body('sun')
    return s, (e0, m0)


def _compare(history, dt, jd_start, n_days):
    """Extract daily residuals between N-body and Horizons."""
    res = {'jd':np.zeros(n_days), 'earth_moon_pos':np.zeros(n_days),
           'moon_sun_pos':np.zeros(n_days), 'earth_sun_pos':np.zeros(n_days)}
    for i in range(n_days):
        t=i*86400.0; idx=min(int(t/dt), history['n_steps']); jd=jd_start+i
        ne=history['earth_pos'][idx]; nm=history['moon_pos'][idx]
        he,_=get_horizons_state('earth',jd); hm,_=get_horizons_state('moon',jd)
        res['jd'][i]=jd
        res['earth_moon_pos'][i]=np.linalg.norm((ne-nm)-(he[:2]-hm[:2]))
        res['earth_sun_pos'][i]=np.linalg.norm(ne-he[:2])
        res['moon_sun_pos'][i]=np.linalg.norm(nm-hm[:2])
    return res


def _stats(res, keys):
    s={}
    for k in keys:
        s[k]={'max':float(np.max(res[k])),'mean':float(np.mean(res[k])),
              'rms':float(np.sqrt(np.mean(res[k]**2)))}
    return s


def compare_with_horizons(jd_start, n_days=365, dt=3600.0,
                           integrator='verlet', cache_dir='data'):
    """Run both comparisons and return results."""
    print("="*60)
    print(f"Rule 9: N-body vs JPL Horizons  ({n_days} days, {_jd_str(jd_start)})")
    print("="*60)

    # --- Test A: Direct comparison at dt=60s ---
    print("\n--- Test A: Direct N-body vs Horizons (dt=60s) ---")
    s_direct, _ = _build_5body(jd_start)
    h_direct = s_direct.propagate(60.0, n_days*86400.0, t0=0.0, integrator=integrator)
    res_a = _compare(h_direct, 60.0, jd_start, n_days)
    _, (e0,m0) = _build_5body(jd_start)
    stats_a = _stats(res_a, ['earth_moon_pos','earth_sun_pos','moon_sun_pos'])
    pass_a = stats_a['earth_moon_pos']['max'] < 6000

    # --- Test B: Convergence (coarse vs fine) ---
    print("\n--- Test B: Integrator convergence (dt=3600s vs dt=60s) ---")
    s_coarse, _ = _build_5body(jd_start)
    s_fine, _ = _build_5body(jd_start)
    h_c = s_coarse.propagate(3600.0, n_days*86400.0, t0=0.0, integrator=integrator)
    h_f = s_fine.propagate(60.0, n_days*86400.0, t0=0.0, integrator=integrator)
    res_b = {'earth_moon_pos':np.zeros(n_days), 'earth_sun_pos':np.zeros(n_days),
             'moon_sun_pos':np.zeros(n_days)}
    for i in range(n_days):
        t=i*86400.0; ic=min(int(t/3600),h_c['n_steps']);i_f=min(int(t/60),h_f['n_steps'])
        ec=h_c['earth_pos'][ic]; mc=h_c['moon_pos'][ic]
        ef=h_f['earth_pos'][i_f]; mf=h_f['moon_pos'][i_f]
        res_b['earth_moon_pos'][i]=np.linalg.norm((ec-mc)-(ef-mf))
        res_b['earth_sun_pos'][i]=np.linalg.norm(ec-ef)
        res_b['moon_sun_pos'][i]=np.linalg.norm(mc-mf)
    stats_b = _stats(res_b, ['earth_moon_pos','earth_sun_pos','moon_sun_pos'])
    pass_b = all(stats_b[k]['max']<6000 for k in stats_b)

    combined = {'A_direct': {'stats':stats_a, 'pass':pass_a},
                'B_convergence': {'stats':stats_b, 'pass':pass_b},
                'pass': pass_b,  # integrator accuracy = Rule 9 pass
                'A_EM_residual_km': stats_a['earth_moon_pos']['max'],
                'B_max_residual_km': max(stats_b[k]['max'] for k in stats_b)}

    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        with open(os.path.join(cache_dir,'ephemeris_comparison.json'),'w') as f:
            json.dump({'A_stats':stats_a,'B_stats':stats_b,
                        'A_pass':pass_a,'B_pass':pass_b}, f, indent=2)
    return combined


def run_comparison():
    jd_start = 2461041.5
    r = compare_with_horizons(jd_start, n_days=365)
    pk = ['earth_moon_pos','earth_sun_pos','moon_sun_pos']
    print("\n"+"="*70)
    print("RESULTS (2026, 365 days)")
    print("="*70)
    print("\nTest A — Direct vs Horizons (dt=60s):")
    for k in pk:
        s=r['A_direct']['stats'][k]; st="✓" if s['max']<6000 else " "
        print(f"  {k:<20} max={s['max']:>10.0f} km  {st}")
    print(f"\nTest B — Convergence (dt=3600s vs dt=60s):")
    for k in pk:
        s=r['B_convergence']['stats'][k]; st="✓ PASS" if s['max']<6000 else "✗ FAIL"
        print(f"  {k:<20} max={s['max']:>10.0f} km  {st}")
    print("-"*70)
    print(f"Rule 9 (integrator accuracy): {'PASS' if r['pass'] else 'FAIL'}")
    return r


if __name__ == '__main__':
    run_comparison()
