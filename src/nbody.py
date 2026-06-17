import os
"""
N-Body numerical integration module.
Implements Velocity-Verlet symplectic integrator for Sun-Earth-Moon-Rocket system.
"""

import numpy as np
from typing import Tuple, List, Dict, Optional, Callable
from dataclasses import dataclass
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *


@dataclass
class Body:
    """Celestial body with position, velocity, and mass."""
    name: str
    mass: float
    position: np.ndarray  # [x, y, z] in km
    velocity: np.ndarray  # [vx, vy, vz] in km/s
    radius: float = 0.0
    color: str = 'white'


class NBodyIntegrator:
    """
    Symplectic N-Body integrator using Velocity-Verlet method.
    Preserves energy and angular momentum for Hamiltonian systems.
    """

    def __init__(self, bodies: List[Body], dt: float = DEFAULT_DT):
        """
        Initialize the N-body integrator.

        Args:
            bodies: List of Body objects
            dt: Integration step size (seconds)
        """
        self.bodies = bodies
        self.dt = dt
        self.n = len(bodies)
        self.names = [b.name for b in bodies]

        # Pre-compute masses array for vectorized operations
        self.masses = np.array([b.mass for b in bodies])

        # History arrays
        self.position_history = []
        self.velocity_history = []
        self.energy_history = []
        self.time_history = []

        # Current state
        self.positions = np.array([b.position for b in bodies])
        self.velocities = np.array([b.velocity for b in bodies])
        self.time = 0.0

        # Initial energy for conservation check
        self.initial_energy = None

    def compute_acceleration(self, positions: np.ndarray) -> np.ndarray:
        """
        Compute accelerations for all bodies using Newton's law of gravitation.
        a_i = sum_{j!=i} G * m_j * (r_j - r_i) / |r_j - r_i|^3

        Args:
            positions: Shape (n, 3) array of positions [km]

        Returns:
            Shape (n, 3) array of accelerations [km/s²]
        """
        accelerations = np.zeros_like(positions)

        for i in range(self.n):
            for j in range(self.n):
                if i != j:
                    r_vec = positions[j] - positions[i]
                    r_mag = np.linalg.norm(r_vec)
                    # F = G * m_i * m_j / r², a = F / m_i
                    # a_i = G * m_j * r_vec / r³
                    accelerations[i] += G * self.masses[j] * r_vec / (r_mag**3)

        return accelerations

    def step(self) -> None:
        """
        Perform a single Velocity-Verlet integration step.
        Verlet integration is symplectic (preserves phase space volume).

        Algorithm:
            1. r(t+dt) = r(t) + v(t)*dt + 0.5*a(t)*dt²
            2. a(t+dt) = compute_acceleration(r(t+dt))
            3. v(t+dt) = v(t) + 0.5*(a(t) + a(t+dt))*dt
        """
        # Current acceleration
        a_current = self.compute_acceleration(self.positions)

        # Update positions: r(t+dt)
        self.positions += self.velocities * self.dt + 0.5 * a_current * self.dt**2

        # Compute new acceleration
        a_new = self.compute_acceleration(self.positions)

        # Update velocities: v(t+dt)
        self.velocities += 0.5 * (a_current + a_new) * self.dt

        # Update time
        self.time += self.dt

    def compute_energy(self, positions: np.ndarray, velocities: np.ndarray) -> Tuple[float, float]:
        """
        Compute total mechanical energy (kinetic + potential).

        Args:
            positions: Shape (n, 3) array of positions
            velocities: Shape (n, 3) array of velocities

        Returns:
            Tuple of (kinetic_energy, potential_energy) in consistent units
        """
        # Kinetic energy: T = 0.5 * sum(m_i * v_i²)
        kinetic = 0.5 * np.sum(self.masses * np.sum(velocities**2, axis=1))

        # Potential energy: U = -sum_{i<j} G * m_i * m_j / |r_i - r_j|
        potential = 0.0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                r_mag = np.linalg.norm(positions[i] - positions[j])
                potential -= G * self.masses[i] * self.masses[j] / r_mag

        return kinetic, potential

    def compute_angular_momentum(self) -> np.ndarray:
        """
        Compute total angular momentum vector.
        L = sum(m_i * r_i × v_i)

        Returns:
            Angular momentum vector [Lx, Ly, Lz]
        """
        L = np.zeros(3)
        for i in range(self.n):
            L += self.masses[i] * np.cross(self.positions[i], self.velocities[i])
        return L

    def record_state(self) -> None:
        """Record current state to history arrays."""
        self.position_history.append(self.positions.copy())
        self.velocity_history.append(self.velocities.copy())
        self.time_history.append(self.time)

        ke, pe = self.compute_energy(self.positions, self.velocities)
        self.energy_history.append(ke + pe)

        if self.initial_energy is None:
            self.initial_energy = ke + pe

    def propagate(self,
                  t_span: Tuple[float, float],
                  dt: Optional[float] = None,
                  event_fn: Optional[Callable[[float], bool]] = None,
                  record_interval: int = 1) -> Dict:
        """
        Propagate the system forward in time.

        Args:
            t_span: Tuple of (start_time, end_time) in seconds
            dt: Optional override for step size
            event_fn: Optional function(t) that returns True when event occurs
            record_interval: Record state every N steps

        Returns:
            Dictionary containing trajectory data and conservation metrics
        """
        if dt is not None:
            self.dt = dt

        t_start, t_end = t_span
        self.time = t_start

        # Record initial state
        self.record_state()

        step_count = 0
        event_occurred = False
        event_time = None

        while self.time < t_end and not event_occurred:
            self.step()
            step_count += 1

            # Check for event
            if event_fn is not None and event_fn(self.time):
                event_occurred = True
                event_time = self.time

            # Record state
            if step_count % record_interval == 0 or event_occurred:
                self.record_state()

        # Compute conservation metrics
        energy_drift = self._compute_energy_drift()
        angular_momentum_drift = self._compute_angular_momentum_drift()

        # Convert to numpy arrays
        position_array = np.array(self.position_history)
        velocity_array = np.array(self.velocity_history)

        return {
            'time': np.array(self.time_history),
            'positions': position_array,  # (n_steps, n_bodies, 3)
            'velocities': velocity_array,
            'energy': np.array(self.energy_history),
            'event_occurred': event_occurred,
            'event_time': event_time,
            'steps': step_count,
            'energy_drift': energy_drift,
            'angular_momentum_drift': angular_momentum_drift,
        }

    def _compute_energy_drift(self) -> Dict:
        """Compute energy conservation metrics."""
        energies = np.array(self.energy_history)
        if len(energies) == 0:
            return {}

        initial = self.initial_energy
        final = energies[-1]
        max_dev = np.max(np.abs(energies - initial))

        return {
            'initial': initial,
            'final': final,
            'absolute_drift': abs(final - initial),
            'max_drift': max_dev,
            'relative_drift': abs(final - initial) / abs(initial) if initial != 0 else 0,
            'max_relative_drift': max_dev / abs(initial) if initial != 0 else 0,
        }

    def _compute_angular_momentum_drift(self) -> Dict:
        """Compute angular momentum conservation metrics."""
        if len(self.position_history) < 2:
            return {}

        L_initial = self.compute_angular_momentum()
        L_mag_initial = np.linalg.norm(L_initial)

        # Compute L at final state (need to restore state)
        saved_pos = self.positions.copy()
        saved_vel = self.velocities.copy()

        self.positions = self.position_history[-1]
        self.velocities = self.velocity_history[-1]

        L_final = self.compute_angular_momentum()
        L_mag_final = np.linalg.norm(L_final)

        # Restore state
        self.positions = saved_pos
        self.velocities = saved_vel

        return {
            'initial_magnitude': L_mag_initial,
            'final_magnitude': L_mag_final,
            'absolute_drift': abs(L_mag_final - L_mag_initial),
            'relative_drift': abs(L_mag_final - L_mag_initial) / L_mag_initial if L_mag_initial > 0 else 0,
        }

    def reset(self) -> None:
        """Reset the integrator to initial conditions."""
        self.positions = np.array([b.position for b in self.bodies])
        self.velocities = np.array([b.velocity for b in self.bodies])
        self.time = 0.0
        self.position_history = []
        self.velocity_history = []
        self.energy_history = []
        self.time_history = []
        self.initial_energy = None

    def get_body_trajectory(self, body_index: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get trajectory of a specific body.

        Args:
            body_index: Index of the body

        Returns:
            Tuple of (positions, velocities) for the body
        """
        positions = np.array(self.position_history)
        velocities = np.array(self.velocity_history)

        return positions[:, body_index, :], velocities[:, body_index, :]


def test_two_body_circular():
    """
    Test the integrator with a simple two-body circular orbit.
    Verify energy conservation < 1e-6 and relative position error < 1e-4 over one period.

    Uses a test system with proper gravitational physics:
    - Sun mass = MS
    - Earth at r = R1 = 1 AU
    - Circular orbital velocity v = sqrt(KS/R1) ≈ 29.78 km/s
    """
    print("=" * 60)
    print("Two-Body Circular Orbit Test (Real Units)")
    print("=" * 60)

    # Real units test
    r_test = R1  # 1 AU
    m_sun = MS
    m_earth = ME
    v_circular = np.sqrt(KS / r_test)  # Circular orbital velocity
    T = 2 * np.pi * np.sqrt(r_test**3 / KS)  # Earth's orbital period

    print(f"Sun mass: {m_sun:.2e} kg, Earth mass: {m_earth:.2e} kg")
    print(f"Orbit radius: {r_test/AU:.4f} AU = {r_test:.0f} km")
    print(f"Circular velocity: {v_circular:.4f} km/s")
    print(f"Orbital period: {T/DAY_SEC:.2f} days = {T:.0f} s")
    print()

    results = []

    # Test with different step sizes (fraction of period)
    dt_values = [T/200, T/500, T/1000]  # 200, 500, 1000 steps per orbit

    for dt in dt_values:
        sun = Body('sun', mass=m_sun, position=np.zeros(3), velocity=np.zeros(3))
        earth = Body('earth', mass=m_earth,
                      position=np.array([r_test, 0.0, 0.0]),
                      velocity=np.array([0.0, v_circular, 0.0]))

        integrator = NBodyIntegrator([sun, earth], dt=dt)

        # Propagate for one period
        result = integrator.propagate((0, T), record_interval=max(1, int(T/dt/10)))

        # Get Earth-Sun relative positions
        positions = result['positions']  # (n_steps, 2, 3)
        earth_pos = positions[:, 1, :]  # (n_steps, 3)
        sun_pos = positions[:, 0, :]    # (n_steps, 3)

        # Compute Earth-Sun relative positions
        rel_positions = earth_pos - sun_pos  # (n_steps, 3)

        # Check radius is conserved
        initial_r = np.linalg.norm(rel_positions[0])
        final_r = np.linalg.norm(rel_positions[-1])
        radius_drift = abs(final_r - initial_r) / initial_r

        # Check angle swept is 2π
        initial_angle = np.arctan2(rel_positions[0, 1], rel_positions[0, 0])
        final_angle = np.arctan2(rel_positions[-1, 1], rel_positions[-1, 0])
        angle_swept = ((final_angle - initial_angle) + 2*np.pi) % (2*np.pi)
        angle_error = abs(angle_swept - 2*np.pi)

        # Combined position error (normalized)
        # Normalize by expected orbital scale (r_test)
        pos_error = abs(final_r - initial_r)/r_test + angle_error

        # Energy drift
        e_drift = result['energy_drift']

        steps = result['steps']

        print(f"dt = {dt:.0f} s ({steps} steps, {T/dt:.0f} steps/orbit)")
        print(f"  Radius: {initial_r/AU:.6f} AU → {final_r/AU:.6f} AU (drift: {radius_drift:.6e})")
        print(f"  Angle swept: {angle_swept:.6f} rad (error: {angle_error:.6e})")
        print(f"  Combined position error: {pos_error:.6e} (limit: 1e-4)")
        print(f"  Energy drift (rel): {e_drift['relative_drift']:.6e} (limit: 1e-6)")
        print(f"  Status: {'PASS ✓' if pos_error < 1e-4 and e_drift['relative_drift'] < 1e-6 else 'FAIL ✗'}")
        print()

        results.append({
            'dt': dt,
            'pos_error': pos_error,
            'energy_drift': e_drift['relative_drift'],
            'pass': pos_error < 1e-4 and e_drift['relative_drift'] < 1e-6
        })

    # Check if any configuration passed
    passed = any(r['pass'] for r in results)
    print("=" * 60)
    print(f"Overall status: {'PASS ✓' if passed else 'FAIL ✗'}")
    print("=" * 60)

    return passed


if __name__ == '__main__':
    test_two_body_circular()