#!/usr/bin/env python3
"""
General Relativistic Correction Module (Rule 26).

Adds GR post-Newtonian correction term to the equations of motion
near perihelion. The correction is approximately:

    a_GR = 3 * mu² / (c² * r⁴) * r_hat   (in the direction of -r)

where c is the speed of light. This accounts for the leading-order
GR precession of the orbit.

Quantitative analysis of the GR effect on the trajectory and Δv budget.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

from src.utils import MU_SUN, C_LIGHT, AU, R_SUN


def gr_acceleration(pos, mu=MU_SUN, c=C_LIGHT):
    """
    Compute GR post-Newtonian correction to acceleration.

    The correction is (in geometric units where G=c=1):
        a_GR = (3*mu/c²) * mu/r⁴ * (-r_hat)
    = 3*mu²/(c²*r⁴) * (-r_hat)

    This is the leading-order correction from the
    Schwarzschild metric.

    Parameters
    ----------
    pos : numpy.ndarray
        Position vector relative to central body (km)
    mu : float
        Gravitational parameter (km³/s²)
    c : float
        Speed of light (km/s)

    Returns
    -------
    numpy.ndarray
        GR acceleration correction (km/s²)
    """
    r = np.linalg.norm(pos)
    if r < 1e-6:
        return np.zeros_like(pos)
    r_hat = pos / r
    a_gr_mag = 3.0 * mu**2 / (c**2 * r**4)
    return -a_gr_mag * r_hat


def gr_perihelion_precession(a, e, mu=MU_SUN, c=C_LIGHT):
    """
    Compute GR perihelion precession per orbit.

    Δω = 6π * mu / (a * (1-e²) * c²)

    This is the famous Einstein formula for Mercury's
    perihelion advance.

    Parameters
    ----------
    a : float
        Semi-major axis (km)
    e : float
        Eccentricity
    mu : float
        Solar gravitational parameter (km³/s²)
    c : float
        Speed of light (km/s)

    Returns
    -------
    float
        Precession per orbit (radians)
    """
    return 6.0 * np.pi * mu / (a * (1.0 - e**2) * c**2)


def gr_energy_shift(r_p, mu=MU_SUN, c=C_LIGHT):
    """
    Compute GR correction to specific orbital energy at perihelion.

    This is the effective potential modification from the
    Schwarzschild metric:

    V_eff = -mu/r + L²/(2r²) - mu*L²/(c²*r³)

    The last term is the GR correction to the effective potential.

    Parameters
    ----------
    r_p : float
        Perihelion distance (km)
    mu : float
        Solar gravitational parameter
    c : float
        Speed of light

    Returns
    -------
    float
        GR energy correction (km²/s²)
    """
    # For a near-parabolic or highly elliptical orbit at perihelion
    # The angular momentum at perihelion for an elliptical orbit:
    # L² = mu * a * (1-e²) = mu * r_p * (1+e)
    # But for simplicity, estimate using circular orbit at r_p
    L_sq = mu * r_p  # approximate

    # GR correction term: -mu * L² / (c² * r_p³)
    delta_energy_gr = -mu * L_sq / (c**2 * r_p**3)

    return delta_energy_gr


def analyze_gr_effect(r_p_target, output_dir='data'):
    """
    Analyze the GR correction effect on the trajectory.

    Parameters
    ----------
    r_p_target : float
        Target perihelion distance (km)
    output_dir : str
        Output directory

    Returns
    -------
    dict
        GR analysis results
    """
    os.makedirs(output_dir, exist_ok=True)

    # Compute orbital elements
    a = (AU + r_p_target) / 2.0
    e = (AU - r_p_target) / (AU + r_p_target)

    # 1. GR precession per orbit
    precession_rad = gr_perihelion_precession(a, e)
    precession_arcsec = np.degrees(precession_rad) * 3600.0

    # 2. GR acceleration magnitude at perihelion
    r_p_vec = np.array([r_p_target, 0.0])
    a_gr = gr_acceleration(r_p_vec)
    a_gr_mag = np.linalg.norm(a_gr)

    # Newtonian acceleration at same point
    a_newton = MU_SUN / r_p_target**2

    # 3. GR energy shift
    delta_E_gr = gr_energy_shift(r_p_target)

    # 4. Effect on Δv budget
    # GR correction changes effective μ near perihelion
    # This affects the orbit shape slightly
    # Estimate: Δv_gr ≈ sqrt(2*delta_E_gr)
    if delta_E_gr < 0:
        delta_v_gr = np.sqrt(2.0 * abs(delta_E_gr))
    else:
        delta_v_gr = 0.0

    # 5. Perihelion shift per orbit
    perihelion_shift_km = precession_rad * r_p_target

    results = {
        'a': a,
        'e': e,
        'r_p': r_p_target,
        'r_p_AU': r_p_target / AU,
        'precession_rad': precession_rad,
        'precession_arcsec_per_orbit': precession_arcsec,
        'precession_km_per_orbit': perihelion_shift_km,
        'a_gr_at_perihelion': a_gr_mag,
        'a_newton_at_perihelion': a_newton,
        'a_gr_to_newton_ratio': a_gr_mag / a_newton,
        'delta_energy_gr': delta_E_gr,
        'delta_v_gr_estimate': delta_v_gr,
        'gr_significant': a_gr_mag / a_newton > 1e-8,
    }

    print("\n" + "="*60)
    print("General Relativistic Correction Analysis")
    print("="*60)
    print(f"Perihelion distance: {r_p_target/AU:.4f} AU = {r_p_target:.2e} km")
    print(f"Orbit: a = {a/AU:.4f} AU, e = {e:.4f}")
    print(f"\nGR Precession per orbit: {precession_arcsec:.6f} arcsec")
    print(f"  = {precession_rad:.3e} rad")
    print(f"  = {perihelion_shift_km:.3f} km (at perihelion)")
    print(f"\nGR acceleration at perihelion: {a_gr_mag:.3e} km/s²")
    print(f"Newtonian acceleration:        {a_newton:.3e} km/s²")
    print(f"Ratio (GR/Newton):             {a_gr_mag/a_newton:.3e}")
    print(f"\nGR energy correction: {delta_E_gr:.3e} km²/s²")
    print(f"Estimated Δv correction: {delta_v_gr:.6f} km/s")
    print(f"\nGR significant (>1e-8 ratio): {results['gr_significant']}")
    print(f"Note: For r_p ~ 0.05 AU (very close), GR becomes more important.")

    # Plot GR acceleration vs distance
    from src.visualization import set_style
    set_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Acceleration comparison
    r_vals = np.logspace(np.log10(2 * R_SUN), np.log10(AU), 200)
    a_newton_vals = MU_SUN / r_vals**2
    a_gr_vals = 3.0 * MU_SUN**2 / (C_LIGHT**2 * r_vals**4)
    ratio_vals = a_gr_vals / a_newton_vals

    ax = axes[0]
    ax.loglog(r_vals / AU, a_newton_vals, 'b-', label='Newtonian')
    ax.loglog(r_vals / AU, a_gr_vals, 'r--', label='GR correction')
    ax.axvline(x=r_p_target / AU, linestyle=':', color='gray',
                alpha=0.5, label=f'r_p = {r_p_target/AU:.3f} AU')
    ax.set_xlabel('Distance from Sun [AU]')
    ax.set_ylabel('Acceleration [km/s²]')
    ax.set_title('GR vs Newtonian Acceleration')
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.loglog(r_vals / AU, ratio_vals, 'g-')
    ax.axvline(x=r_p_target / AU, linestyle=':', color='gray', alpha=0.5)
    ax.set_xlabel('Distance from Sun [AU]')
    ax.set_ylabel('GR / Newtonian Ratio')
    ax.set_title('Relative GR Effect vs Distance')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'gr_correction_analysis.pdf'))
    plt.savefig(os.path.join(output_dir, 'gr_correction_analysis.png'))
    plt.close()

    return results


if __name__ == '__main__':
    from src.visualization import set_style
    analyze_gr_effect(0.3 * AU, 'data')
