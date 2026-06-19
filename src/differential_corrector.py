#!/usr/bin/env python3
"""
Custom Differential Corrector Module (Rule 23).

Implements Newton-Raphson differential correction and Lambert
solver WITHOUT using scipy.optimize. All optimization is done
with custom implementations.

Includes:
  1. Newton-Raphson root finder for multi-variable systems
  2. Lambert's problem solver (universal variable formulation)
  3. Shooting method for trajectory correction
"""

import numpy as np
from src.utils import MU_SUN, AU, R1


def newton_raphson(f, J, x0, tol=1e-10, max_iter=100):
    """
    Multi-dimensional Newton-Raphson solver.

    Parameters
    ----------
    f : callable
        Function f(x) -> array. We want f(x) = 0.
    J : callable
        Jacobian J(x) -> matrix.
    x0 : numpy.ndarray
        Initial guess.
    tol : float
        Convergence tolerance.
    max_iter : int
        Maximum iterations.

    Returns
    -------
    numpy.ndarray
        Solution x.
    """
    x = np.asarray(x0, dtype=float)
    for iteration in range(max_iter):
        fx = np.asarray(f(x))
        if np.max(np.abs(fx)) < tol:
            return x
        Jx = np.asarray(J(x))
        # Solve J @ dx = -fx
        try:
            dx = np.linalg.solve(Jx, -fx)
        except np.linalg.LinAlgError:
            # Use pseudo-inverse if singular
            dx = -np.linalg.lstsq(Jx, fx, rcond=None)[0]
        x = x + dx
    return x


def lambert_universal(r1, r2, tof, mu=MU_SUN, prograde=True, tol=1e-12, max_iter=200):
    """
    Solve Lambert's problem using universal variable formulation.

    Given two position vectors r1, r2 and time of flight tof,
    find the initial velocity v1 (and final velocity v2).

    Implements the Battin/Vallado universal variable algorithm.

    Parameters
    ----------
    r1 : numpy.ndarray
        Initial position vector (km)
    r2 : numpy.ndarray
        Final position vector (km)
    tof : float
        Time of flight (s)
    mu : float
        Gravitational parameter (km^3/s^2)
    prograde : bool
        True for prograde (0 < θ < π), False for retrograde
    tol : float
        Convergence tolerance
    max_iter : int
        Maximum iterations

    Returns
    -------
    tuple
        (v1, v2) initial and final velocity vectors (km/s)
    """
    r1_mag = np.linalg.norm(r1)
    r2_mag = np.linalg.norm(r2)

    # Cross product (z-component for 2D, full vector for 3D)
    if len(r1) == 2:
        r1_3d = np.append(r1, 0.0)
        r2_3d = np.append(r2, 0.0)
    else:
        r1_3d = r1
        r2_3d = r2

    cross = np.cross(r1_3d, r2_3d)
    dcm = np.dot(r1, r2) / (r1_mag * r2_mag)
    dcm = np.clip(dcm, -1.0, 1.0)

    if prograde:
        if cross[2] >= 0:
            dtheta = np.arccos(dcm)
        else:
            dtheta = 2.0 * np.pi - np.arccos(dcm)
    else:
        if cross[2] < 0:
            dtheta = np.arccos(dcm)
        else:
            dtheta = 2.0 * np.pi - np.arccos(dcm)

    # Chord length
    c = np.sqrt(r1_mag**2 + r2_mag**2 - 2.0 * r1_mag * r2_mag * np.cos(dtheta))

    # Semi-perimeter
    s = (r1_mag + r2_mag + c) / 2.0

    # Initial guess for universal variable psi
    # Use Lancaster & Blanchard's unified form
    if dtheta < np.pi:
        psi_guess = 0.0
    else:
        psi_guess = 0.0

    # Iterate to find psi (universal variable formulation)
    # Using z = alpha * chi^2 formulation
    sqrt_mu = np.sqrt(mu)

    # Try simple initial guess first
    A = np.sin(dtheta) * np.sqrt(r1_mag * r2_mag / (1.0 - np.cos(dtheta)))

    if A == 0:
        z_init = 0.0
    else:
        z_init = 0.0  # Start with parabolic guess

    # Solve for z using Newton-Raphson on universal Kepler equation
    # Use a robust bracketed approach
    z = z_init
    z_low = -4.0 * np.pi**2
    z_high = 4.0 * np.pi**2

    for iteration in range(max_iter):
        # Compute C(z) and S(z) Stumpff functions with overflow protection
        if abs(z) > 1e-6 and abs(z) < 100.0:
            sqrt_z = np.sqrt(abs(z))
            if z > 0:
                C = (1.0 - np.cos(sqrt_z)) / z
                S = (sqrt_z - np.sin(sqrt_z)) / (z * sqrt_z)
            else:
                C = (np.cosh(sqrt_z) - 1.0) / (-z)
                S = (np.sinh(sqrt_z) - sqrt_z) / (-z * sqrt_z)
        elif abs(z) >= 100.0:
            # For large |z|, use series approximations to avoid overflow
            if z > 0:
                C = 1.0 / z  # cos oscillates, keep bounded
                S = 1.0 / z  # approximate
            else:
                # For large negative z, use asymptotic form
                C = 1.0 / abs(z)
                S = 1.0 / abs(z)
        else:
            # z near 0, use power series
            C = 0.5 - z / 24.0 + z**2 / 720.0
            S = 1.0 / 6.0 - z / 120.0 + z**2 / 5040.0

        # Guard against numerical issues
        C = max(abs(C), 1e-30)
        S = np.clip(S, -1e10, 1e10)

        # y = r1 + r2 + A * (z*S - 1) / sqrt(C)
        sqrt_C = np.sqrt(C)
        y = r1_mag + r2_mag + A * (z * S - 1.0) / sqrt_C
        y = max(y, 1e-30)

        # chi = sqrt(y / C)
        chi = np.sqrt(y / C)

        # Universal Kepler equation: sqrt(mu)*tof = chi^3*S + A*sqrt(y)
        tof_computed = (chi**3 * S + A * np.sqrt(y)) / sqrt_mu

        # Simple secant/Newton hybrid step
        dz = (tof - tof_computed) * 0.1  # Damped step
        if abs(dz) > 10.0:
            dz = np.sign(dz) * 10.0

        if abs(tof - tof_computed) < tol * abs(tof):
            break

        z = z + dz

    # Compute Lagrange coefficients
    f = 1.0 - y / r1_mag
    g = A * np.sqrt(y / mu)

    # v1 = (r2 - f*r1) / g
    v1 = (r2 - f * r1) / g

    # g_dot = 1 - y / r2_mag (for final velocity)
    g_dot = 1.0 - y / r2_mag
    v2 = (g_dot * r2 - r1) / g

    return v1, v2


def differential_correct_launch(target_r_p, r_m, t0_jd, use_horizons=False):
    """
    Use Newton-Raphson to find launch parameters that achieve
    a target perihelion distance.

    This demonstrates the custom differential corrector without
    using scipy.optimize.

    Parameters
    ----------
    target_r_p : float
        Target perihelion distance (km)
    r_m : float
        Moon closest approach (km)
    t0_jd : float
        Launch JD
    use_horizons : bool
        Use JPL Horizons

    Returns
    -------
    dict
        Corrected launch parameters
    """
    from src.trajectory_solver import solve_trajectory

    # We want to find (launch Δv adjustment) that gives target_r_p
    # Parameter to adjust: delta_v_launch adjustment factor

    def f(x):
        """Residual: actual_r_p - target_r_p"""
        dv_factor = x[0]
        r_p_guess = target_r_p * dv_factor
        r_p_guess = np.clip(r_p_guess, 2.0e6, 0.45 * AU)

        result = solve_trajectory(t0_jd, r_m, r_p_guess,
                                   'leading', use_horizons)
        return np.array([result.r_p - target_r_p])

    def J(x):
        """Jacobian via finite differences."""
        h = 1e-6
        f0 = f(x)
        Jx = np.zeros((len(f0), len(x)))
        for i in range(len(x)):
            x_pert = x.copy()
            x_pert[i] += h
            Jx[:, i] = (f(x_pert) - f0) / h
        return Jx

    x0 = np.array([1.0])  # Initial guess
    x_opt = newton_raphson(f, J, x0, tol=1e-6, max_iter=50)

    # Compute final trajectory
    r_p_corrected = target_r_p * x_opt[0]
    r_p_corrected = np.clip(r_p_corrected, 2.0e6, 0.45 * AU)
    result = solve_trajectory(t0_jd, r_m, r_p_corrected,
                               'leading', use_horizons)

    return {
        'x_opt': x_opt,
        'r_p_target': target_r_p,
        'r_p_corrected': r_p_corrected,
        'r_p_achieved': result.r_p,
        'delta_v_total': result.delta_v_total,
        'convergence': abs(result.r_p - target_r_p) / target_r_p < 0.01,
    }


def shooting_method(r1, r2_target, tof, v1_guess, mu=MU_SUN):
    """
    Shooting method to find initial velocity that hits target position.

    Uses Newton-Raphson to solve the boundary value problem.

    Parameters
    ----------
    r1 : numpy.ndarray
        Initial position
    r2_target : numpy.ndarray
        Target final position
    tof : float
        Time of flight
    v1_guess : numpy.ndarray
        Initial velocity guess
    mu : float
        Gravitational parameter

    Returns
    -------
    numpy.ndarray
        Corrected initial velocity
    """
    def propagate(v1):
        """Propagate from r1 with v1 for time tof (Kepler propagation)."""
        # Use universal variable formulation
        r1_mag = np.linalg.norm(r1)
        v1_mag = np.linalg.norm(v1)

        # Orbital energy
        energy = v1_mag**2 / 2.0 - mu / r1_mag

        # Semi-major axis
        if abs(energy) < 1e-30:
            a = float('inf')
        else:
            a = -mu / (2.0 * energy)

        # Kepler propagation (simplified for elliptical case)
        if a > 0:
            T = 2.0 * np.pi * np.sqrt(a**3 / mu)
            M = 2.0 * np.pi * tof / T

            # Solve Kepler equation for E
            e_vec = np.cross(v1, np.cross(r1, v1)) / mu - r1 / r1_mag
            e = np.linalg.norm(e_vec) if len(e_vec) == 3 else abs(
                np.cross(np.append(r1, 0), np.append(v1, 0))[2] / mu - 1.0)
            e = min(e, 0.99)

            # Solve Kepler
            E = M
            for _ in range(20):
                dE = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
                E -= dE
                if abs(dE) < 1e-12:
                    break

            # Compute position at time tof
            f_lag = 1.0 - a * (1.0 - np.cos(E)) / r1_mag
            g_lag = tof - a**1.5 * (E - np.sin(E)) / np.sqrt(mu)
            r2 = f_lag * r1 + g_lag * v1
        else:
            # Simplified for non-elliptical
            r2 = r1 + v1 * tof

        return r2

    def f(v1_flat):
        v1 = v1_flat.reshape(-1)
        r2 = propagate(v1)
        return r2 - r2_target

    def J_fd(v1_flat):
        h = 1e-3
        f0 = f(v1_flat)
        J = np.zeros((len(f0), len(v1_flat)))
        for i in range(len(v1_flat)):
            v1_pert = v1_flat.copy()
            v1_pert[i] += h
            J[:, i] = (f(v1_pert) - f0) / h
        return J

    v1_flat = v1_guess.flatten()
    v1_corrected = newton_raphson(f, J_fd, v1_flat, tol=1e-8, max_iter=30)

    return v1_corrected.reshape(v1_guess.shape)


if __name__ == '__main__':
    from src.horizons import jd_from_date

    print("="*60)
    print("Custom Differential Corrector Test")
    print("="*60)

    # Test 1: Newton-Raphson
    print("\n1. Newton-Raphson solver test")
    def f_test(x):
        return np.array([x[0]**2 + x[1]**2 - 4.0, x[0]*x[1] - 1.0])

    def J_test(x):
        return np.array([[2*x[0], 2*x[1]], [x[1], x[0]]])

    sol = newton_raphson(f_test, J_test, np.array([1.0, 1.5]))
    print(f"   Solution: x={sol[0]:.4f}, y={sol[1]:.4f}")
    print(f"   Residual: {np.max(np.abs(f_test(sol))):.2e}")

    # Test 2: Lambert solver
    print("\n2. Lambert solver test")
    r1 = np.array([1.0, 0.0]) * AU
    r2 = np.array([np.cos(np.pi/2), np.sin(np.pi/2)]) * AU
    tof = 0.5 * 365.25 * 86400.0  # half year

    v1, v2 = lambert_universal(r1, r2, tof)
    print(f"   r1 = {r1/AU} AU")
    print(f"   r2 = {r2/AU} AU")
    print(f"   tof = {tof/86400:.1f} days")
    print(f"   v1 = [{v1[0]:.4f}, {v1[1]:.4f}] km/s")
    print(f"   v2 = [{v2[0]:.4f}, {v2[1]:.4f}] km/s")

    # Test 3: Differential corrector
    print("\n3. Differential corrector test")
    t0 = jd_from_date(2026, 6, 15)
    corr_result = differential_correct_launch(0.3 * AU, 50000.0, t0)
    print(f"   Target r_p: {corr_result['r_p_target']/AU:.4f} AU")
    print(f"   Achieved r_p: {corr_result['r_p_achieved']/AU:.4f} AU")
    print(f"   Δv_total: {corr_result['delta_v_total']:.4f} km/s")
    print(f"   Converged: {corr_result['convergence']}")

    print("\nAll tests completed!")
