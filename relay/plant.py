from math import cos, sin, sqrt

import numpy as np


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rotation(rpy):
    phi, theta, psi = rpy
    p, q, y = cos(phi), cos(theta), cos(psi)
    sp, sq, sy = sin(phi), sin(theta), sin(psi)
    return np.array([[y*q, y*sq*sp - sy*p, y*sq*p + sy*sp],
                     [sy*q, sy*sq*sp + y*p, sy*sq*p - y*sp],
                     [-sq, q*sp, q*p]])


def euler_matrix(rpy):
    phi, theta, _ = rpy
    cp, sp, ct = cos(phi), sin(phi), cos(theta)
    tt = sin(theta) / ct
    return np.array([[1, sp*tt, cp*tt], [0, cp, -sp], [0, sp/ct, cp/ct]])


def euler_matrix_inverse(rpy):
    phi, theta, _ = rpy
    cp, sp, ct = cos(phi), sin(phi), cos(theta)
    return np.array([[1, 0, -sin(theta)], [0, cp, sp*ct], [0, -sp, cp*ct]])


def euler_matrix_dot_times_omega(rpy, omega, rpy_rate):
    phi, theta, _ = rpy
    phi_rate, theta_rate, _ = rpy_rate
    cp, sp, ct = cos(phi), sin(phi), cos(theta)
    tt = sin(theta) / ct
    h = sp * omega[1] + cp * omega[2]
    h_dot_from_angles = phi_rate * (cp * omega[1] - sp * omega[2])
    return np.array([theta_rate * h / ct**2 + tt * h_dot_from_angles,
                     -phi_rate * h,
                     (tt * theta_rate * h + h_dot_from_angles) / ct])


def gyro_coupling(omega, inertia):
    p, q, r = omega
    jx, jy, jz = inertia
    return np.array([(jz - jy)*q*r, (jx - jz)*p*r, (jy - jx)*p*q])


class Motors:
    def __init__(self, vehicle, dt):
        self.vehicle = vehicle
        a = vehicle.arm_radius / sqrt(2)
        self.positions = np.array([[a, a, 0], [-a, a, 0], [-a, -a, 0], [a, -a, 0]])
        self.reaction_signs = np.array([1, -1, 1, -1])

        self.allocation = np.vstack((np.ones(4), self.positions[:, 1], -self.positions[:, 0],
                                     vehicle.reaction_coefficient * self.reaction_signs))
        self.inverse = np.linalg.inv(self.allocation)
        self.max_nominal_force = vehicle.thrust_coefficient * vehicle.max_speed**2
        self.half_decay = np.exp(-dt / (2 * vehicle.motor_time)) if vehicle.motor_time > 0 else 0.0

    def allocate(self, commanded_wrench):
        desired_forces = self.inverse @ commanded_wrench
        forces = np.clip(desired_forces, 0.0, self.max_nominal_force)
        limited = (desired_forces < 0) | (desired_forces > self.max_nominal_force)
        return np.sqrt(forces / self.vehicle.thrust_coefficient), limited

    def wrench(self, speed):
        return self.allocation @ (self.vehicle.thrust_coefficient * self.vehicle.thrust_scale * speed**2)

    def evolve(self, speed, command):
        difference = speed - command
        return (command + self.half_decay * difference,
                command + self.half_decay**2 * difference)

    def hover_speed(self, mass):
        return np.full(4, sqrt(mass * self.vehicle.gravity / (4 * self.vehicle.thrust_coefficient)))


class RigidBody:
    def __init__(self, vehicle):
        self.vehicle = vehicle
        self.inertia = np.asarray(vehicle.inertia)
        self.inv_inertia = 1 / self.inertia
        self.gravity = np.array([0., 0., vehicle.gravity])

    def derivative(self, state, wrench, flow):
        rpy, omega = state[6:9], state[9:12]
        dx = np.empty(13)
        dx[:3] = state[3:6]
        dx[3:6] = -self.gravity + (wrench[0] / state[12]) * rotation(rpy)[:, 2]
        dx[6:9] = euler_matrix(rpy) @ omega
        dx[9:12] = self.inv_inertia * (wrench[1:] - gyro_coupling(omega, self.inertia))
        dx[12] = flow
        return dx

    def step(self, state, w0, wh, w1, q0, qh, q1, dt):
        k1 = self.derivative(state, w0, q0)
        k2 = self.derivative(state + dt/2 * k1, wh, qh)
        k3 = self.derivative(state + dt/2 * k2, wh, qh)
        k4 = self.derivative(state + dt * k3, w1, q1)
        result = state + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        result[6:9] = wrap(result[6:9])
        return result
