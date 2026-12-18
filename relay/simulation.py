from dataclasses import asdict

import numpy as np

from .config import MODE_LABELS
from .controller import MotionFeedback, SlidingController
from .observer import MassObserver
from .plant import Motors, RigidBody, rotation, wrap
from .reference import schedule, trajectory, validate_transfer


def simulate(scenario, route, gains, design, run, gain, mode):
    if mode not in MODE_LABELS:
        raise ValueError(f"Mass mode must be one of {tuple(MODE_LABELS)}.")
    vehicle, transfer, sensors = scenario.vehicle, scenario.transfer, scenario.sensors
    validate_transfer(route, transfer)
    m_loaded = vehicle.empty_mass * (1 + transfer.payload_fraction)
    if not design.mass_bounds[0] <= vehicle.empty_mass <= m_loaded <= design.mass_bounds[1]:
        raise ValueError("Scenario mass range must fit the observer's certified physical mass range.")
    dt = run.dt
    steps_per_cycle = round(route.period / dt)
    if run.cycles < 1 or not np.isclose(steps_per_cycle * dt, route.period, atol=1e-10, rtol=0):
        raise ValueError("Use at least one cycle and a sample interval that divides the period.")
    t = np.arange(steps_per_cycle * run.cycles + 1) * dt
    count = len(t)
    r_d, v_d, a_d = trajectory(t, route)
    m_reference, q_in, q_out, load, unload = schedule(t, route, transfer, vehicle.empty_mass)
    _, q_mid_in, q_mid_out, _, _ = schedule(t[:-1] + dt/2, route, transfer, vehicle.empty_mass)
    flow, mid_flow = q_in - q_out, q_mid_in - q_mid_out
    noise = np.random.default_rng(run.seed).standard_normal((count, 14))

    body = RigidBody(vehicle)
    motors = Motors(vehicle, dt)
    observer = MassObserver(design, gain, dt)
    controller = SlidingController(gains, vehicle, motors, dt)
    motion = MotionFeedback(sensors, dt, v_d[0])
    state = np.r_[r_d[0] + run.initial_position_error, v_d[0] + run.initial_velocity_error,
                  wrap(np.asarray(run.initial_rpy) + [0, 0, route.yaw]), run.initial_omega, vehicle.empty_mass]
    speed = motors.hover_speed(vehicle.empty_mass)
    achieved = motors.wrench(speed)

    log = dict(time=t, desired_position=r_d, desired_velocity=v_d, desired_acceleration=a_d,
               schedule_mass=m_reference,
               q_in=q_in, q_out=q_out, flow=flow, gates=np.column_stack((load, unload)),
               state=np.empty((count, 13)), body_z=np.empty((count, 3)),
               rotor_speed=np.empty((count, 4)), rotor_command=np.empty((count, 4)),
               commanded_wrench=np.empty((count, 4)), allocated_wrench=np.empty((count, 4)),
               achieved_wrench=np.empty((count, 4)), rotor_limited=np.empty((count, 4), dtype=bool),
               force_limited=np.empty(count, dtype=bool), desired_rpy=np.empty((count, 3)),
               filtered_rpy=np.empty((count, 3)), zhat=np.empty((count, 2)), mass_used=np.empty(count),
               measured_position=np.empty((count, 3)), estimated_velocity=np.empty((count, 3)),
               measured_rpy=np.empty((count, 3)), measured_omega=np.empty((count, 3)),
               measured_speed=np.empty((count, 4)), measured_thrust=np.empty(count),
               measured_acceleration=np.empty(count), correction_active=np.empty(count, dtype=bool),
               innovation=np.empty(count))
    for k in range(count):
        r, v, eta, omega = state[:3], state[3:6], state[6:9], state[9:12]

        if not np.all(np.isfinite(state)) or abs(eta[1]) >= np.deg2rad(75) or state[12] <= 0:
            raise FloatingPointError(f"{scenario.name}/{mode}: invalid plant state at t={t[k]:g} s: {state}")
        pose = r + sensors.position_std * noise[k, :3]
        angles = wrap(eta + sensors.angle_std * noise[k, 3:6])
        gyro = omega + sensors.gyro_std * noise[k, 6:9]
        y_a = achieved[0] / state[12] + sensors.acceleration_bias + sensors.acceleration_std * noise[k, 9]
        speed_read = np.maximum(0, speed + sensors.rotor_speed_std * noise[k, 10:14])
        thrust_read = vehicle.thrust_coefficient * (speed_read @ speed_read)
        velocity = motion.update(pose)
        feedback = (r, v, eta, omega) if run.perfect_motion else (pose, velocity, angles, gyro)


        control_mass = gains.fixed_mass
        if mode == "lmi":
            control_mass = observer.controller_mass
        elif mode == "true":
            control_mass = state[12]
        requested, raw_force, feasible_force, target, filtered = controller.command(
            *feedback, (r_d[k], v_d[k], a_d[k]), route.yaw, control_mass)
        command, limited = motors.allocate(requested)
        log["zhat"][k] = observer.state
        active, innovation = observer.update(y_a, thrust_read)

        log["state"][k], log["body_z"][k] = state, rotation(eta)[:, 2]
        log["rotor_speed"][k], log["rotor_command"][k] = speed, command
        log["commanded_wrench"][k], log["achieved_wrench"][k] = requested, achieved
        log["allocated_wrench"][k] = motors.allocation @ (vehicle.thrust_coefficient * command**2)
        log["rotor_limited"][k] = limited
        log["force_limited"][k] = np.linalg.norm(raw_force - feasible_force) > 1e-9
        log["desired_rpy"][k], log["filtered_rpy"][k] = target, filtered
        log["mass_used"][k] = control_mass
        log["measured_position"][k], log["estimated_velocity"][k] = pose, velocity
        log["measured_rpy"][k], log["measured_omega"][k] = angles, gyro
        log["measured_speed"][k], log["measured_thrust"][k] = speed_read, thrust_read
        log["measured_acceleration"][k] = y_a
        log["correction_active"][k], log["innovation"][k] = active, innovation
        if k < count - 1:
            speed_half, speed = motors.evolve(speed, command)
            next_achieved = motors.wrench(speed)
            state = body.step(state, achieved, motors.wrench(speed_half), next_achieved,
                              flow[k], mid_flow[k], flow[k+1], dt)
            achieved = next_achieved
    info = dict(mode=mode, scenario=asdict(scenario), route=asdict(route), run=asdict(run),
                controller=asdict(gains), observer=asdict(design), L=list(gain))
    return log, info
