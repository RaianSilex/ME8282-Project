import csv

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigvalsh

from .config import NOMINAL
from .evaluation import load_log, rms
from .plant import Motors, RigidBody
from .reference import schedule
from .config import Route


def integration_check(log, dt):
    v = NOMINAL.vehicle
    plant, motors = RigidBody(v), Motors(v, dt)
    route = Route()
    differences = []
    for i in [0, 7, 21, 124, 401, 2600, 3117]:
        start = log["time"][i]
        initial, command = log["rotor_speed"][i], log["rotor_command"][i]

        def derivative(t, x):
            speed = command+(initial-command)*np.exp(-t/v.motor_time)
            _, qi, qo, _, _ = schedule(start+t, route, NOMINAL.transfer, v.empty_mass)
            return plant.derivative(x, motors.wrench(speed), qi-qo)

        solution = solve_ivp(derivative, (0, dt), log["state"][i], method="DOP853",
                             rtol=1e-12, atol=1e-13)
        if not solution.success:
            raise RuntimeError(solution.message)
        differences.append(np.abs(solution.y[:, -1]-log["state"][i+1]))
    errors = np.max(differences, axis=0)
    if errors.max() > 2e-5:
        raise AssertionError("Integration check failed")
    return dict(samples=len(differences), max_abs_error_by_state=errors.tolist())


def audit(folder, certificate):
    with (folder / "summary.csv").open() as handle:
        results = list(csv.DictReader(handle))
    rows = [r for r in results if r["phase"] == "all"]
    if len(rows) != 18:
        raise AssertionError("Expected 18 comparisons")
    report = {}
    for row in rows:
        case, mode = row["scenario"], row["mode"]
        log, info = load_log(folder / "logs" / case / f"{mode}.npz")
        x = log["state"][:-1]
        m = x[:, 12]
        s = log["measured_thrust"][:-1]
        dt = info["run"]["dt"]
        e = x[:, :3] - log["desired_position"][:-1]
        obs = log["zhat"][:-1]
        kf = info["scenario"]["vehicle"]["thrust_coefficient"]
        if not np.allclose(kf*np.sum(log["measured_speed"][:-1]**2, axis=1), s, rtol=1e-12, atol=1e-12):
            raise AssertionError("Rotor feedback mismatch")
        actual = np.array([np.sqrt(np.sum(e*e)/len(e)), rms(obs[:, 0]-m), rms(obs[:, 1]-log["flow"][:-1])])
        expected = [float(row[k]) for k in ["position_3d_rms_m", "observer_mass_rmse_kg", "observer_flow_rmse_kg_s"]]
        if not np.allclose(actual, expected, rtol=0, atol=1e-12):
            raise AssertionError("Metric mismatch")
        entry = dict(max_mass_drift_kg=float(np.max(np.abs(log["state"][:, 12]-log["schedule_mass"]))),
                     thrust_range_n=[float(s.min()), float(s.max())],
                     max_abs_pitch_deg=float(np.rad2deg(np.max(np.abs(x[:, 7])))),
                     axis_rms_m=np.sqrt(np.mean(e**2, axis=0)).tolist(),
                     clipped_times_s=log["time"][:-1][log["rotor_limited"][:-1].any(axis=1)].tolist(),
                     prediction_steps=int(np.count_nonzero(~log["correction_active"][:-1])))
        if case == "thrust_scale" and mode == "lmi":
            c = info["scenario"]["vehicle"]["thrust_scale"]
            entry["predicted_bias_kg"] = float(np.mean(m/c-m))
            entry["effective_mass_rmse_kg"] = rms(obs[:, 0]-m/c)
        if case == "nominal":
            t = log["time"][:-1]
            entry["plateau_means_m"] = [float(e[(t>=a) & (t<b), 2].mean()) for a, b in [(150,160), (210,230)]]
            if mode == "lmi":
                entry["one_step_DOP853"] = integration_check(log, dt)
        report[f"{case}/{mode}"] = entry
    p = np.array(certificate["P_scaled"])
    gain = np.array(certificate["L_scaled"]).reshape(2, 1)
    a = np.array([[0., certificate["design"]["flow_scale"]], [0., 0.]])
    bounds = []
    for kappa in certificate["slope_bounds"]:
        f = np.eye(2)+dt*(a-gain@np.array([[-kappa, 0.]]))
        bounds.append(float(np.sqrt(eigvalsh(f.T@p@f, p).max())))
    if max(bounds) >= 1:
        raise AssertionError("The sampled observer does not contract")
    report["sampled_P_norm_bounds"] = bounds
    return report
