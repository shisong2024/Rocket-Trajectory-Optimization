#!/usr/bin/env python3
"""
N-Body Numerical Integrator for Sun-Earth-Moon-Rocket system.

Implements:
  - Velocity-Verlet (2nd order symplectic) integrator
  - RK4 (4th order Runge-Kutta) as alternative
  - Acceleration computation for N-body gravitational system
  - Single-step and full propagation interfaces

All units: km, s, J2000 ecliptic reference frame (2D projection).
"""

import numpy as np
from src.utils import MU_SUN, MU_EARTH, MU_MOON, R1, AU


class NBodySystem:
    """
    N-body gravitational system.

    The system tracks massive bodies (Sun, Earth, Moon) and optionally
    a test particle (rocket, massless).
    """

    def __init__(self):
        self.bodies = {}        # name -> mass
        self.positions = {}     # name -> numpy array [x, y] or [x, y, z]
        self.velocities = {}    # name -> numpy array [vx, vy] or [vx, vy, vz]
        self.mu = {}            # name -> gravitational parameter (G * mass)
        self._fixed_bodies = set()  # bodies whose positions are frozen

    def _fix_body(self, name):
        """Mark a body as fixed (not updated during integration)."""
        self._fixed_bodies.add(name)

    def add_body(self, name, mass, position, velocity):
        """Add a massive body to the system."""
        self.bodies[name] = mass
        self.positions[name] = np.asarray(position, dtype=float)
        self.velocities[name] = np.asarray(velocity, dtype=float)
        self.mu[name] = mass * 6.67430e-20  # G * mass

    def set_mu_directly(self, name, mu, position, velocity):
        """Set a body using gravitational parameter directly."""
        self.mu[name] = mu
        self.positions[name] = np.asarray(position, dtype=float)
        self.velocities[name] = np.asarray(velocity, dtype=float)
        self.bodies[name] = 0.0  # placeholder

    def add_test_particle(self, name, position, velocity):
        """Add a massless test particle."""
        self.bodies[name] = 0.0
        self.positions[name] = np.asarray(position, dtype=float)
        self.velocities[name] = np.asarray(velocity, dtype=float)
        self.mu[name] = 0.0

    def compute_acceleration(self, target_name, t=0.0):
        """
        Compute gravitational acceleration on a body.

        Parameters
        ----------
        target_name : str
            Name of the body to compute acceleration for
        t : float
            Time (s), for potential future time-dependent forces

        Returns
        -------
        numpy.ndarray
            Acceleration vector [ax, ay] or [ax, ay, az]
        """
        pos = self.positions[target_name]
        acc = np.zeros_like(pos)

        for name, mu in self.mu.items():
            if name == target_name or mu == 0.0:
                continue
            r_vec = self.positions[name] - pos
            r = np.linalg.norm(r_vec)
            if r < 1e-6:  # avoid division by zero
                continue
            acc += mu * r_vec / r**3

        return acc

    def compute_all_accelerations(self, t=0.0):
        """
        Compute accelerations for all bodies.

        Returns
        -------
        dict
            name -> acceleration vector
        """
        accelerations = {}
        for name in self.bodies:
            accelerations[name] = self.compute_acceleration(name, t)
        return accelerations

    def velocity_verlet_step(self, dt, t=0.0):
        """
        Single Velocity-Verlet step for all bodies.

        Algorithm:
        1. a(t) = compute_acceleration(t)
        2. x(t+dt) = x(t) + v(t)*dt + 0.5*a(t)*dt^2
        3. a(t+dt) = compute_acceleration(t+dt)
        4. v(t+dt) = v(t) + 0.5*(a(t) + a(t+dt))*dt

        Parameters
        ----------
        dt : float
            Time step (s)
        t : float
            Current time (s)

        Returns
        -------
        float
            New time t + dt
        """
        # Step 1: Compute current accelerations
        a_old = self.compute_all_accelerations(t)

        # Step 2: Update positions (skip fixed bodies)
        for name in self.bodies:
            if name not in self._fixed_bodies:
                self.positions[name] = (self.positions[name]
                                        + self.velocities[name] * dt
                                        + 0.5 * a_old[name] * dt**2)

        # Step 3: Compute new accelerations
        a_new = self.compute_all_accelerations(t + dt)

        # Step 4: Update velocities (skip fixed bodies)
        for name in self.bodies:
            if name not in self._fixed_bodies:
                self.velocities[name] = (self.velocities[name]
                                         + 0.5 * (a_old[name] + a_new[name]) * dt)

        return t + dt

    def rk4_step(self, dt, t=0.0):
        """
        Single RK4 step for all bodies.

        Standard 4th order Runge-Kutta for N-body.
        """
        n_bodies = len(self.bodies)
        names = list(self.bodies.keys())
        dim = len(next(iter(self.positions.values())))

        # State vector: [pos_1, ..., pos_N, vel_1, ..., vel_N]
        n_state = 2 * n_bodies * dim

        def pack_state():
            y = np.zeros(n_state)
            for i, name in enumerate(names):
                y[i*dim:(i+1)*dim] = self.positions[name]
                y[(n_bodies + i)*dim:(n_bodies + i + 1)*dim] = self.velocities[name]
            return y

        def unpack_state(y):
            for i, name in enumerate(names):
                if name not in self._fixed_bodies:
                    self.positions[name] = y[i*dim:(i+1)*dim].copy()
                    self.velocities[name] = y[(n_bodies + i)*dim:(n_bodies + i + 1)*dim].copy()

        def derivs(y, t_eval):
            old_pos = {n: self.positions[n].copy() for n in names}
            old_vel = {n: self.velocities[n].copy() for n in names}
            unpack_state(y)
            accs = self.compute_all_accelerations(t_eval)
            dy = np.zeros_like(y)
            for i, name in enumerate(names):
                dy[i*dim:(i+1)*dim] = old_vel[name] if name not in self._fixed_bodies else 0.0
                dy[(n_bodies + i)*dim:(n_bodies + i + 1)*dim] = accs[name] if name not in self._fixed_bodies else 0.0
            for n in names:
                self.positions[n] = old_pos[n]
                self.velocities[n] = old_vel[n]
            return dy

        y0 = pack_state()
        k1 = derivs(y0, t)
        k2 = derivs(y0 + 0.5*dt*k1, t + 0.5*dt)
        k3 = derivs(y0 + 0.5*dt*k2, t + 0.5*dt)
        k4 = derivs(y0 + dt*k3, t + dt)
        y_new = y0 + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)

        unpack_state(y_new)
        return t + dt

    def propagate(self, dt, t_max, t0=0.0, integrator='verlet',
                  callback=None, callback_interval=3600):
        """
        Propagate the system from t0 to t_max.

        Parameters
        ----------
        dt : float
            Time step (s)
        t_max : float
            Final time (s)
        t0 : float
            Initial time (s)
        integrator : str
            'verlet' or 'rk4'
        callback : callable or None
            Called as callback(t, system) at callback_interval
        callback_interval : float
            Interval between callbacks (s)

        Returns
        -------
        dict
            History of positions and velocities for all bodies,
            keyed by body name, with arrays of shape (n_steps, dim)
        """
        step_func = self.velocity_verlet_step if integrator == 'verlet' else self.rk4_step

        # Estimate number of steps
        n_steps = int(np.ceil((t_max - t0) / dt)) + 1
        names = list(self.bodies.keys())
        dim = len(next(iter(self.positions.values())))

        # Initialize history
        history = {}
        for name in names:
            history[f'{name}_pos'] = np.zeros((n_steps, dim))
            history[f'{name}_vel'] = np.zeros((n_steps, dim))
            history[name] = np.zeros(n_steps)  # time array

        # Record initial state
        step = 0
        for name in names:
            history[f'{name}_pos'][step] = self.positions[name]
            history[f'{name}_vel'][step] = self.velocities[name]
            history[name][step] = t0

        # Energy tracking
        energy_history = []
        energy_0 = self.total_energy()
        energy_history.append((t0, energy_0))

        t = t0
        next_callback = t0 + callback_interval

        while t < t_max:
            t = step_func(dt, t)
            step += 1

            # Resize history if needed
            if step >= n_steps:
                n_steps *= 2
                for name in names:
                    for key in [f'{name}_pos', f'{name}_vel']:
                        history[key] = np.resize(history[key], (n_steps, dim))
                    history[name] = np.resize(history[name], n_steps)

            # Record state
            for name in names:
                history[f'{name}_pos'][step] = self.positions[name]
                history[f'{name}_vel'][step] = self.velocities[name]
                history[name][step] = t

            # Energy tracking every 1000 steps
            if step % 1000 == 0:
                e = self.total_energy()
                energy_history.append((t, e))

            # Callback
            if callback is not None and t >= next_callback:
                callback(t, self)
                next_callback += callback_interval

        # Trim histories to actual steps used
        for name in names:
            for key in [f'{name}_pos', f'{name}_vel']:
                history[key] = history[key][:step+1]
            history[name] = history[name][:step+1]

        history['energy'] = np.array(energy_history)
        history['n_steps'] = step

        return history

    def total_energy(self):
        """
        Compute total mechanical energy of the system:
        E = sum(0.5 * m_i * v_i^2) - sum(G * m_i * m_j / r_ij)
        """
        kinetic = 0.0
        potential = 0.0
        names = list(self.bodies.keys())

        for name in names:
            mass = self.bodies.get(name, 0.0)
            if mass <= 0:
                continue
            v_sq = np.dot(self.velocities[name], self.velocities[name])
            kinetic += 0.5 * mass * v_sq

        for i, n1 in enumerate(names):
            m1 = self.bodies.get(n1, 0.0)
            if m1 <= 0:
                continue
            for n2 in names[i+1:]:
                m2 = self.bodies.get(n2, 0.0)
                if m2 <= 0:
                    continue
                r = np.linalg.norm(self.positions[n1] - self.positions[n2])
                if r < 1e-6:
                    continue
                potential -= 6.67430e-20 * m1 * m2 / r

        return kinetic + potential

    def total_angular_momentum(self):
        """Compute total angular momentum vector."""
        L = np.zeros(3) if len(next(iter(self.positions.values()))) == 3 else 0.0
        names = list(self.bodies.keys())
        dim = len(next(iter(self.positions.values())))

        for name in names:
            mass = self.bodies.get(name, 0.0)
            if mass <= 0:
                continue
            pos = self.positions[name]
            vel = self.velocities[name]
            if dim == 2:
                # Scalar angular momentum in 2D: L_z = m*(x*vy - y*vx)
                L += mass * (pos[0] * vel[1] - pos[1] * vel[0])
            else:
                L += mass * np.cross(pos, vel)

        return L

    def copy(self):
        """Create a deep copy of the system."""
        new_sys = NBodySystem()
        for name in self.bodies:
            if self.bodies[name] > 0:
                new_sys.add_body(name, self.bodies[name],
                                 self.positions[name].copy(),
                                 self.velocities[name].copy())
            else:
                new_sys.add_test_particle(name,
                                          self.positions[name].copy(),
                                          self.velocities[name].copy())
            new_sys.mu[name] = self.mu[name]
        return new_sys


def circular_orbit_initial_conditions(mu, r, phase=0.0):
    """
    Compute initial conditions for a circular orbit.

    Parameters
    ----------
    mu : float
        Gravitational parameter of the central body
    r : float
        Orbital radius
    phase : float
        Initial phase angle (radians)

    Returns
    -------
    tuple
        (position, velocity) as numpy arrays
    """
    pos = np.array([r * np.cos(phase), r * np.sin(phase)])
    v_circ = np.sqrt(mu / r)
    vel = np.array([-v_circ * np.sin(phase), v_circ * np.cos(phase)])
    return pos, vel


# --- Unit test: Two-body circular orbit ---

def test_two_body_circular():
    """
    Test the N-body integrator with a two-body circular orbit.

    Uses dimensionless units: mu = 4*pi^2, r = 1, T = 1.
    Position relative error should be < 1e-4 after one period.
    """
    mu = 4.0 * np.pi**2
    r = 1.0
    T = 1.0

    # Central body at origin (fixed - using _fix_body to ensure it stays put)
    sys = NBodySystem()
    sys.set_mu_directly('central', mu, np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    sys._fix_body('central')

    v_circ = np.sqrt(mu / r)
    pos, vel = circular_orbit_initial_conditions(mu, r)

    sys.add_test_particle('particle', pos, vel)

    dt = T / 1000.0  # 1000 steps per orbit
    history = sys.propagate(dt, t_max=T, t0=0.0, integrator='verlet')

    # Check final position error
    final_pos = history['particle_pos'][-1]
    init_pos = history['particle_pos'][0]
    pos_err = np.linalg.norm(final_pos - init_pos) / r

    print(f"Two-body circular orbit test:")
    print(f"  Initial position: {init_pos}")
    print(f"  Final position:   {final_pos}")
    print(f"  Relative error:   {pos_err:.6e}")
    print(f"  Threshold (1e-4): {'PASS' if pos_err < 1e-4 else 'FAIL'}")

    return pos_err < 1e-4


# Backward compatibility aliases for old module imports
Body = NBodySystem  # alias for code expecting a Body class
NBodyIntegrator = NBodySystem  # alias for code expecting NBodyIntegrator

if __name__ == '__main__':
    test_two_body_circular()
