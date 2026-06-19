#!/usr/bin/env python3
"""
Patched Conic Method implementation.

Encodes Steps 1-6 from Qian.tex as callable functions.
Inputs: perihelion distance r_p, Earth orbital radius r_1, solar GM K_s.
Outputs: elliptical orbital elements, heliocentric velocity increments,
         surface launch velocity.

Verification against r_p = 0.2 AU test case from Qian.tex Chapter 5.
"""

import numpy as np
from src.utils import (
    AU, R1, R_SUN, V_EARTH, V2, K_S,
    compute_conic_parameters,
    true_anomaly_from_radius,
    solve_kepler,
    eccentric_to_true_anomaly,
    true_to_eccentric_anomaly,
    time_from_periapsis,
)


def step1_known_parameters(r_1=R1, v_e=V_EARTH, v2=V2):
    """
    Step 1: Return known parameters.

    Parameters
    ----------
    r_1 : float
        Earth orbital radius (km)
    v_e : float
        Earth orbital speed (km/s)
    v2 : float
        Earth surface escape velocity (km/s)

    Returns
    -------
    dict
        Known parameters
    """
    return {
        'r_1': r_1,
        'v_e': v_e,
        'v2': v2,
        'K_s': v_e**2 * r_1,
        'R_s': R_SUN,
    }


def step2_select_perihelion(r_p_au):
    """
    Step 2: Select perihelion distance.

    Parameters
    ----------
    r_p_au : float
        Perihelion distance in AU

    Returns
    -------
    float
        Perihelion distance in km
    """
    r_p = r_p_au * AU
    if r_p <= R_SUN:
        raise ValueError(f"r_p = {r_p} km is inside the Sun! Must be > {R_SUN} km")
    if r_p >= R1:
        raise ValueError(f"r_p = {r_p} km exceeds Earth orbit radius {R1} km")
    return r_p


def step3_orbit_parameters(r_p, r_1=R1):
    """
    Step 3: Compute orbital parameters.

    a = (r_1 + r_p)/2, e = (r_1 - r_p)/(r_1 + r_p), p = 2*r_1*r_p/(r_1 + r_p)

    Parameters
    ----------
    r_p : float
        Perihelion distance (km)
    r_1 : float
        Aphelion distance (km), default Earth orbit radius

    Returns
    -------
    dict
        Orbital parameters: a, e, p
    """
    a = (r_1 + r_p) / 2.0
    e = (r_1 - r_p) / (r_1 + r_p)
    p = 2.0 * r_1 * r_p / (r_1 + r_p)
    return {'a': a, 'e': e, 'p': p, 'r_a': r_1, 'r_p': r_p}


def step4_heliocentric_speeds(r_p, r_1=R1, k_s=K_S):
    """
    Step 4: Compute heliocentric speeds and velocity increments.

    Parameters
    ----------
    r_p : float
        Perihelion distance (km)
    r_1 : float
        Aphelion distance (km)
    k_s : float
        Solar gravitational parameter (km^3/s^2)

    Returns
    -------
    dict
        v1: heliocentric speed at departure (km/s)
        delta_v: heliocentric velocity increment (km/s)
    """
    v_e = np.sqrt(k_s / r_1)
    v1 = v_e * np.sqrt(2.0 * r_p / (r_1 + r_p))
    delta_v = v1 - v_e
    v_p = np.sqrt(k_s / ((r_1 + r_p) / 2.0)) * np.sqrt((1 + (r_1 - r_p) / (r_1 + r_p)) /
                                                         (1 - (r_1 - r_p) / (r_1 + r_p)))
    return {
        'v_e': v_e,
        'v1': v1,
        'v_p': v_p,
        'delta_v': delta_v,
    }


def step5_launch_speed(delta_v, v2=V2):
    """
    Step 5: Compute required surface launch speed.

    v_launch = sqrt(v2^2 + delta_v^2)

    Parameters
    ----------
    delta_v : float
        Heliocentric velocity increment (km/s)
    v2 : float
        Earth escape velocity from surface (km/s)

    Returns
    -------
    float
        Required surface launch speed (km/s)
    """
    return np.sqrt(v2**2 + delta_v**2)


def step6_flight_time(r_p, r_1=R1, k_s=K_S):
    """
    Step 6: Compute flight time.

    Parameters
    ----------
    r_p : float
        Perihelion distance (km)
    r_1 : float
        Aphelion distance (km)
    k_s : float
        Solar gravitational parameter (km^3/s^2)

    Returns
    -------
    dict
        Orbital period T (s, days), half-period flight time
    """
    a = (r_1 + r_p) / 2.0
    T = 2.0 * np.pi * np.sqrt(a**3 / k_s)
    T_days = T / 86400.0
    return {
        'T': T,
        'T_days': T_days,
        'half_period_days': T_days / 2.0,
        'a': a,
    }


def compute_full_solution(r_p_au, r_1=R1, k_s=K_S, v2=V2, v_e=V_EARTH):
    """
    Compute the complete patched conic solution for given perihelion distance.

    This implements all steps from Qian.tex and returns a comprehensive
    result dictionary matching the test case values.

    Parameters
    ----------
    r_p_au : float
        Perihelion distance in AU
    r_1 : float
        Earth orbital radius (km)
    k_s : float
        Solar gravitational parameter (km^3/s^2)
    v2 : float
        Earth escape velocity (km/s)
    v_e : float
        Earth orbital speed (km/s)

    Returns
    -------
    dict
        Complete solution with all orbital elements and speed values
    """
    r_p = r_p_au * AU

    # Run all steps
    known = step1_known_parameters(r_1, v_e, v2)
    orbit = step3_orbit_parameters(r_p, r_1)
    speeds = step4_heliocentric_speeds(r_p, r_1, k_s)
    v_launch = step5_launch_speed(speeds['delta_v'], v2)
    flight = step6_flight_time(r_p, r_1, k_s)

    return {
        'r_p_AU': r_p_au,
        'r_p_km': r_p,
        'a_AU': orbit['a'] / AU,
        'a_km': orbit['a'],
        'e': orbit['e'],
        'p_AU': orbit['p'] / AU,
        'p_km': orbit['p'],
        'v1': speeds['v1'],
        'v_p': speeds['v_p'],
        'delta_v': speeds['delta_v'],
        'v_launch': v_launch,
        'v_e': speeds['v_e'],
        'T_days': flight['T_days'],
        'half_period_days': flight['half_period_days'],
        'v_inf_return': abs(speeds['delta_v']),
        'v_reentry': np.sqrt(v2**2 + speeds['delta_v']**2),
    }


def verify_against_test_case():
    """
    Verify the patched conic implementation against the r_p = 0.2 AU test case
    from Qian.tex Chapter 5.

    Returns
    -------
    dict
        Computed results compared with expected values
    """
    expected = {
        'r_p_AU': 0.2,
        'a_AU': 0.6,
        'e': 0.6667,
        'p_AU': 0.3333,  # 0.333 AU, allow tolerance
        'v1': 17.21,
        'delta_v': -12.59,
        'v_launch': 16.84,
        'T_days': 169.8,
        'half_period_days': 84.9,
    }

    result = compute_full_solution(0.2)

    print("=" * 70)
    print("Verification against Qian.tex r_p = 0.2 AU test case")
    print("=" * 70)
    print(f"{'Parameter':<25} {'Expected':>12} {'Computed':>12} {'Rel.Err':>12}")
    print("-" * 70)

    all_pass = True
    comparisons = {}

    for key, expected_val in expected.items():
        computed_val = result[key]
        rel_err = abs(computed_val - expected_val) / abs(expected_val)
        status = "PASS" if rel_err < 0.001 else "FAIL"
        if rel_err >= 0.001:
            all_pass = False
        print(f"{key:<25} {expected_val:>12.4f} {computed_val:>12.4f} {rel_err:>11.4%} {status}")
        comparisons[key] = {
            'expected': expected_val,
            'computed': computed_val,
            'rel_err': rel_err,
        }

    print("-" * 70)
    print(f"Overall: {'ALL PASS' if all_pass else 'SOME FAILURES'} (threshold: 0.1%)")
    print()

    return result, comparisons, all_pass


if __name__ == '__main__':
    result, comparisons, all_pass = verify_against_test_case()

    print("\nFull solution dictionary:")
    for k, v in result.items():
        print(f"  {k:<20} = {v}")
