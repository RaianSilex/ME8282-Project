from dataclasses import replace

import numpy as np
from scipy.integrate import trapezoid

from .config import NOMINAL, SCENARIOS
from .controller import SlidingController
from .evaluation import evaluate, rms, save_log, write_csv
from .observer import MassObserver, reciprocal
from .plant import Motors, RigidBody, euler_matrix, euler_matrix_dot_times_omega, euler_matrix_inverse, rotation
from .reference import schedule, trajectory, validate_transfer
from .simulation import simulate


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_observer(out, route, design, dt, gain):
    initial = replace(design, initial_mass=design.mass_bounds[0] - 0.15)
    test = MassObserver(initial, gain, dt)
    saturated = MassObserver(initial, gain, dt)
    active, residual = test.update(2.3 * 3.71 / 2.3, 2.3 * 3.71)
    _require(active and residual < 0 and test.state[0] > initial.initial_mass, "Incorrect observer correction sign.")
    above = replace(design, initial_mass=design.mass_bounds[1] + 0.15)
    test = MassObserver(above, gain, dt)
    active, residual = test.update(3.71, 2.3 * 3.71)
    _require(active and residual > 0 and test.state[0] < above.initial_mass, "Incorrect above-range correction.")
    saturated.state[1] = 0.12
    old = saturated.state.copy()
    active, innovation = saturated.update(9.0, design.thrust_bounds[0] - 1.0)
    _require(not active and np.isnan(innovation) and np.allclose(saturated.state, old + [dt*old[1], 0]),
             "Thrust gate did not apply prediction only.")
    x = np.linspace(design.mass_bounds[0] - 1, design.mass_bounds[1] + 1, 1000)
    derivative = np.diff([reciprocal(m, design.mass_bounds) for m in x]) / np.diff(x)
    _require(np.all(derivative <= -1 / design.mass_bounds[1]**2 + 1e-10) and
             np.all(derivative >= -1 / design.mass_bounds[0]**2 - 1e-10), "Reciprocal extension slope violation.")

    t = np.arange(round(12 / dt) + 1) * dt
    s = np.arange(round(route.period / dt) + 1) * dt
    scheduled_mass, q_in, q_out, _, _ = schedule(s, route, NOMINAL.transfer, NOMINAL.vehicle.empty_mass)
    scenarios = (
        ("constant_mass", t, np.full_like(t, 2.35), np.zeros_like(t), 0.007, 0.005),
        ("constant_positive_flow", t, 2.0 + 0.065*t, np.full_like(t, 0.065), 0.007, 0.005),
        ("constant_negative_flow", t, 2.8 - 0.065*t, np.full_like(t, -0.065), 0.007, 0.005),
        ("smooth_cycle", s, scheduled_mass, q_in - q_out, 0.015, 0.015),
    )
    rows, metrics = [], []
    for name, time, m, q, m_limit, q_limit in scenarios:
        thrust = m * (3.71 + 0.20 * np.sin(1.2*time))
        acceleration = thrust / m
        observer = MassObserver(initial, gain, dt)
        estimate = np.zeros((len(time), 2))
        for i in range(len(time)):
            estimate[i] = observer.state
            correction, _ = observer.update(acceleration[i], thrust[i])
            _require(correction, "Standalone test fell outside the certified thrust range.")
        errors = estimate - np.c_[m, q]
        tail = time >= (2.0 if name == "smooth_cycle" else 8.0)
        m_rmse, q_rmse = rms(errors[tail, 0]), rms(errors[tail, 1])
        _require(m_rmse < m_limit and q_rmse < q_limit, f"{name} failed observer tolerances: {m_rmse}, {q_rmse}.")
        metrics.append(dict(case=name, scoring_start_s=float(time[tail][0]), start_mass_error_kg=float(errors[0, 0]),
                            mass_rmse_kg=m_rmse, flow_rmse_kg_s=q_rmse,
                            final_mass_error_kg=float(errors[-1, 0]), final_flow_error_kg_s=float(errors[-1, 1])))
        rows.extend(dict(case=name, time_s=ts, mass_kg=mass, flow_kg_s=flow,
                         estimated_mass_kg=mh, estimated_flow_kg_s=qh, measured_thrust_n=thrust_sample,
                         measured_acceleration_m_s2=accel)
                    for ts, mass, flow, (mh, qh), thrust_sample, accel in
                    zip(time, m, q, estimate, thrust, acceleration))
    write_csv(out / "observer_cases.csv", rows)
    write_csv(out / "observer_checks.csv", metrics)
    return metrics


def verify_plant(route, run, gains):
    vehicle = NOMINAL.vehicle
    motors = Motors(vehicle, run.dt)
    body = RigidBody(vehicle)
    signs_expected = np.array([[1, 1, 1, 1], [1, 1, -1, -1],
                               [-1, 1, 1, -1], [1, -1, 1, -1]])
    _require(np.array_equal(np.sign(motors.allocation), signs_expected), "Rotor wrench sign mismatch.")
    for i in range(4):
        speeds = np.zeros(4)
        speeds[i] = 230
        _require(np.array_equal(np.sign(motors.wrench(speeds)), signs_expected[:, i]), "Rotor impulse sign.")
    test_wrench = np.array([8., 0.12, -0.18, 0.02])
    speeds, limits = motors.allocate(test_wrench)
    _require(not limits.any() and np.allclose(motors.wrench(speeds), test_wrench), "Allocation round trip.")
    extreme, limits = motors.allocate(np.array([2., 20., 20., 5.]))
    _require(limits.any() and extreme.min() >= 0 and extreme.max() <= vehicle.max_speed, "Rotor limits.")
    m_loaded = vehicle.empty_mass * (1 + NOMINAL.transfer.payload_fraction)
    for m in (vehicle.empty_mass, m_loaded):
        state = np.r_[np.zeros(12), m]
        wrench = motors.wrench(motors.hover_speed(m))
        _require(np.linalg.norm(body.derivative(state, wrench, 0.)) < 1e-12, "Hover derivative.")
    rpy, omega = np.array([0.22, -0.31, 0.48]), np.array([0.4, -0.7, 0.31])
    e = euler_matrix(rpy)
    rate = e @ omega
    delta = 1e-6
    r_dot = (rotation(rpy+delta*rate) - rotation(rpy-delta*rate)) / (2*delta)
    p, q, r = omega
    skew = np.array([[0., -r, q], [r, 0., -p], [-q, p, 0.]])
    _require(np.allclose(r_dot, rotation(rpy) @ skew, atol=1e-9), "Euler body-rate map.")
    _require(np.allclose(e @ euler_matrix_inverse(rpy), np.eye(3)), "Euler inverse.")
    de = (euler_matrix(rpy+delta*rate) - euler_matrix(rpy-delta*rate)) / (2*delta)
    _require(np.allclose(de @ omega, euler_matrix_dot_times_omega(rpy, omega, rate), atol=1e-9),
             "Euler map derivative.")
    body_z = np.array([0.15, -0.35, 1.])
    body_z /= np.linalg.norm(body_z)
    for yaw in (0., 1.5, -3.3):
        target = SlidingController._angles(body_z, yaw)
        _require(np.allclose(rotation(target)[:, 2], body_z) and np.isclose(np.sin(target[2]), np.sin(yaw)),
                 "Desired tilt mapping with nonzero yaw.")
    t = np.linspace(0, 3*route.period, 36001)
    rd, vd, ad = trajectory(t, route)
    for values in (rd, vd, ad):
        _require(np.allclose(values[::12000], values[0], atol=1e-10), "Periodic reference seam.")
    check_t = np.array([0., 13., 63., 89., route.period, 2*route.period])
    before, after = trajectory(check_t-delta, route), trajectory(check_t+delta, route)
    for a, b, derivative in zip(before, after, trajectory(check_t, route)[1:]):
        _require(np.allclose((b-a)/(2*delta), derivative, atol=2e-8), "Analytic reference derivative.")
    balances = []
    for case in SCENARIOS:
        transfer = case.transfer
        validate_transfer(route, transfer)
        mass, q_in, q_out, load, unload = schedule(t, route, transfer, vehicle.empty_mass)
        payload = vehicle.empty_mass * transfer.payload_fraction
        _require(not np.any(load & unload) and np.all(q_in[~load] == 0) and np.all(q_out[~unload] == 0)
                 and np.all(q_in >= 0) and np.all(q_out >= 0), "Flow outside its transfer window.")
        change = np.diff(mass)
        _require(np.all(change[load[:-1] & load[1:]] >= -1e-12) and
                 np.all(change[unload[:-1] & unload[1:]] <= 1e-12), "Incorrect mass change direction.")
        landmarks = np.array([0, *transfer.load, *transfer.unload, route.period])
        expected_mass = vehicle.empty_mass + payload * np.array([0, 0, 1, 1, 0, 0])
        for i in range(3):
            a, b = i*12000, (i+1)*12000 + 1
            landmark_mass, *_ = schedule(i*route.period + landmarks, route, transfer, vehicle.empty_mass)
            _require(np.allclose(landmark_mass, expected_mass, atol=1e-12, rtol=0), "Mass at transfer boundaries.")
            loaded, unloaded = [float(trapezoid(q[a:b], t[a:b])) for q in (q_in, q_out)]
            _require(np.allclose([loaded, unloaded], payload, atol=1e-8), "Gate mass balance.")
            balances.append(dict(scenario=case.name, cycle=i+1, loaded_kg=loaded, unloaded_kg=unloaded,
                                 start_mass_kg=float(mass[a]), end_mass_kg=float(mass[b-1])))
    force = ad + [0, 0, vehicle.gravity]
    tilt = np.rad2deg(np.arctan2(np.linalg.norm(force[:, :2], axis=1), force[:, 2]))
    ref_thrust = m_loaded * np.max(np.linalg.norm(force, axis=1))
    max_thrust = 4 * motors.max_nominal_force
    _require(ref_thrust < gains.collective_fraction * max_thrust and tilt.max() < gains.tilt_max_deg,
             "Insufficient loaded thrust or tilt for the reference.")
    return dict(loaded_mass_kg=m_loaded, loaded_hover_thrust_n=m_loaded * vehicle.gravity,
                static_thrust_limit_n=max_thrust, collective_command_limit_n=gains.collective_fraction*max_thrust,
                loaded_reference_max_thrust_n=float(ref_thrust), reference_max_tilt_deg=float(tilt.max()),
                tilt_command_limit_deg=gains.tilt_max_deg), balances


def quick_verify(out, route, gains, design, run, gain):
    out.mkdir(parents=True, exist_ok=True)
    observer_checks = verify_observer(out, route, design, run.dt, gain)
    plant_checks, balances = verify_plant(route, run, gains)
    write_csv(out / "mass_balance.csv", balances)
    constant = replace(NOMINAL, name="constant_mass", description="One cycle with an empty vehicle",
                       transfer=replace(NOMINAL.transfer, payload_fraction=0))
    log, info = simulate(constant, route, gains, design, replace(run, cycles=1), gain, "lmi")
    summaries, _ = evaluate(log, info)
    tracking = summaries[0]["position_3d_rms_m"]
    _require(tracking < 0.10, f"Constant-mass tracking RMS too large: {tracking:.3f} m.")
    _require(np.max(np.abs(log["state"][:, 12] - constant.vehicle.empty_mass)) < 1e-12,
             "Constant-mass simulation drift.")
    save_log(out / "constant_mass.npz", log, info)
    return dict(observer_cases=observer_checks, plant_and_capacity=plant_checks,
                constant_mass_tracking=summaries[0])
