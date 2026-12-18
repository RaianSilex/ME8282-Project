from math import asin, atan2, cos, exp, sin, tan

import numpy as np

from .plant import euler_matrix, euler_matrix_dot_times_omega, euler_matrix_inverse, gyro_coupling, wrap


class MotionFeedback:

    def __init__(self, sensors, dt, initial_velocity):
        self.dt = dt
        self.decay = exp(-dt / sensors.velocity_filter_time)
        self.previous = None
        self.velocity = initial_velocity.copy()

    def update(self, position):
        if self.previous is not None:
            difference = (position - self.previous) / self.dt
            self.velocity = self.decay * self.velocity + (1 - self.decay) * difference
        self.previous = position.copy()
        return self.velocity


class SlidingController:
    def __init__(self, gains, vehicle, motors, dt):
        self.dt = dt
        self.inertia = np.asarray(vehicle.inertia)
        self.gravity = np.array([0., 0., vehicle.gravity])
        self.position_lambda, self.position_k, self.position_gamma, self.position_eps = map(
            np.asarray, (gains.position_lambda, gains.position_k, gains.position_gamma, gains.position_epsilon))
        self.attitude_lambda, self.attitude_k, self.attitude_gamma, self.attitude_eps = map(
            np.asarray, (gains.attitude_lambda, gains.attitude_k, gains.attitude_gamma, gains.attitude_epsilon))
        self.frequency = gains.attitude_filter_frequency
        self.filter_decay = exp(-self.frequency * dt)
        self.tilt_slope = tan(np.deg2rad(gains.tilt_max_deg))
        self.thrust_min = gains.collective_min
        self.thrust_max = gains.collective_fraction * 4 * motors.max_nominal_force
        self.filtered_rpy = None
        self.filtered_rate = np.zeros(3)

    def _force(self, position, velocity, reference, mass):
        r_d, v_d, a_d = reference
        e_v = velocity - v_d
        sliding = e_v + self.position_lambda * (position - r_d)
        acceleration = (a_d - self.position_lambda * e_v - self.position_k * sliding
                        - self.position_gamma * np.clip(sliding / self.position_eps, -1, 1))
        raw = mass * (acceleration + self.gravity)
        feasible = raw.copy()
        feasible[2] = max(self.thrust_min, raw[2])
        lateral = np.hypot(*feasible[:2])
        horizontal_max = feasible[2] * self.tilt_slope
        if lateral > horizontal_max:
            feasible[:2] *= horizontal_max / lateral
        thrust = np.linalg.norm(feasible)
        if thrust > self.thrust_max:
            feasible *= self.thrust_max / thrust
        return raw, feasible

    @staticmethod
    def _angles(direction, yaw):

        x, y, z = direction
        yaw_x = cos(yaw) * x + sin(yaw) * y
        yaw_y = -sin(yaw) * x + cos(yaw) * y
        return np.array([asin(np.clip(-yaw_y, -1, 1)), atan2(yaw_x, z), wrap(yaw)])

    def _attitude_reference(self, target):
        if self.filtered_rpy is None:
            self.filtered_rpy = target.copy()
        eta = self.filtered_rpy
        rate = self.filtered_rate
        error = wrap(target - eta)
        w = self.frequency
        acceleration = w**2 * error - 2*w * rate

        offset = -error
        slope = rate + w * offset
        self.filtered_rpy = wrap(eta + error + (offset + self.dt * slope) * self.filter_decay)
        self.filtered_rate = (rate - w * self.dt * slope) * self.filter_decay
        return eta, rate, acceleration

    def command(self, position, velocity, rpy, omega, reference, yaw, mass):
        raw, force = self._force(position, velocity, reference, mass)
        thrust = np.linalg.norm(force)
        target = self._angles(force / thrust, yaw)
        eta_d, rate_d, accel_d = self._attitude_reference(target)
        rpy_rate = euler_matrix(rpy) @ omega
        rate_error = rpy_rate - rate_d
        sliding = rate_error + self.attitude_lambda * wrap(rpy - eta_d)
        accel = (accel_d - self.attitude_lambda * rate_error - self.attitude_k * sliding
                 - self.attitude_gamma * np.clip(sliding / self.attitude_eps, -1, 1))
        angular_acceleration = euler_matrix_inverse(rpy) @ (
            accel - euler_matrix_dot_times_omega(rpy, omega, rpy_rate))
        torque = self.inertia * angular_acceleration + gyro_coupling(omega, self.inertia)
        return np.r_[thrust, torque], raw, force, target, eta_d
