import json
from dataclasses import asdict

import numpy as np

from .config import ObserverDesign

A = np.array([[0., 1.], [0., 0.]])


def sector(design):
    m_lo, m_hi = design.mass_bounds
    t_lo, t_hi = design.thrust_bounds
    if not (0 < m_lo < m_hi and 0 < t_lo < t_hi and design.flow_scale > 0 and design.decay > 0):
        raise ValueError("Expected positive ordered bounds, flow scale and decay.")
    return t_lo / m_hi**2, t_hi / m_lo**2


def _coordinates(design):
    scale = np.diag([1., design.flow_scale])
    scaled_a = np.linalg.solve(scale, A @ scale)
    cs = [np.array([[-kappa, 0.]]) for kappa in sector(design)]
    return scale, scaled_a, cs


def _symmetric(matrix):
    return (matrix + matrix.T) / 2


def verify_certificate(data, design, dt):
    scale, scaled_a, cs = _coordinates(design)
    p = np.asarray(data["P_scaled"])
    y = np.asarray(data["Y_scaled"])
    gain = np.asarray(data["L_physical"]).reshape(2, 1)
    scaled_gain = np.linalg.solve(scale, gain)
    physical_p = np.linalg.solve(scale.T, p) @ np.linalg.inv(scale)
    continuous, sampled, physical, mismatch, spectral = [], [], [], [], []
    for c in cs:
        acl = scaled_a - scaled_gain @ (c @ scale)
        decay_lmi = acl.T @ p + p @ acl + 2 * design.decay * p
        f = np.eye(2) + dt * acl
        acl_physical = A - gain @ c
        f_physical = acl_physical.T @ physical_p + physical_p @ acl_physical + 2 * design.decay * physical_p
        symbolic = scaled_a.T @ p + p @ scaled_a - y @ (c @ scale) - (c @ scale).T @ y.T + 2*design.decay*p
        continuous.append(float(np.linalg.eigvalsh(_symmetric(decay_lmi))[-1]))
        physical.append(float(np.linalg.eigvalsh(_symmetric(f_physical))[-1]))
        sampled.append(float(np.linalg.eigvalsh(_symmetric(f.T @ p @ f - p))[-1]))
        mismatch.append(float(np.linalg.norm(decay_lmi - symbolic)))
        spectral.append(float(np.max(np.abs(np.linalg.eigvals(f)))))
    checks = {
        "P_scaled_min_eigenvalue": float(np.linalg.eigvalsh(_symmetric(p))[0]),
        "P_physical_min_eigenvalue": float(np.linalg.eigvalsh(_symmetric(physical_p))[0]),
        "continuous_vertex_max_eigenvalues_scaled": continuous,
        "continuous_vertex_max_eigenvalues_physical": physical,
        "sampled_vertex_max_eigenvalues_scaled": sampled,
        "sampled_vertex_spectral_radii": spectral,
        "reconstruction_residuals": mismatch,
        "gain_recovery_residual": float(np.linalg.norm(p @ scaled_gain - y)),
        "P_symmetry_residual": float(np.linalg.norm(p - p.T)),
        "P_trace_residual": abs(float(np.trace(p)) - 1),
        "dt_s": dt,
    }
    tol = 1e-7
    valid = (
        np.allclose(data["slope_bounds"], sector(design), rtol=0, atol=tol)
        and checks["P_scaled_min_eigenvalue"] >= design.matrix_floor - tol
        and checks["P_physical_min_eigenvalue"] > tol
        and max(continuous) <= -design.decay_margin + tol
        and max(physical + sampled) < -tol
        and max(mismatch + [checks["gain_recovery_residual"], checks["P_symmetry_residual"],
                            checks["P_trace_residual"]]) < tol
    )
    if not valid:
        raise ValueError(f"Observer certificate is marginal or inconsistent: {checks}")
    return checks


def synthesize(design, dt, solver="CLARABEL"):
    import cvxpy as cp

    scale, scaled_a, cs = _coordinates(design)
    p = cp.Variable((2, 2), symmetric=True)
    y = cp.Variable((2, 1))
    identity = np.eye(2)
    constraints = [cp.trace(p) == 1, p >> design.matrix_floor * identity]
    for c in cs:
        injection = y @ (c @ scale)
        f = scaled_a.T @ p + p @ scaled_a - injection.T - injection + 2 * design.decay * p
        constraints.append(f << -design.decay_margin * identity)
    objective = cp.sum_squares(y) + 0.1 * cp.sum_squares(p - identity / 2)
    problem = cp.Problem(cp.Minimize(objective), constraints)
    if solver not in cp.installed_solvers():
        raise RuntimeError(f"{solver} unavailable. Detected solvers: {cp.installed_solvers()}")
    options = ({"tol_gap_abs": 1e-10, "tol_feas": 1e-10, "tol_gap_rel": 1e-10}
               if solver == "CLARABEL" else {"eps": 1e-9} if solver == "SCS" else {})
    problem.solve(solver=solver, **options)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or p.value is None or y.value is None:
        raise RuntimeError(f"LMI {problem.status} for slopes {sector(design)}, decay {design.decay:g}/s "
                           f"and flow scaling {design.flow_scale:g}/s. Check these and the P/decay margins.")
    p_value = _symmetric(p.value)
    l_scaled = np.linalg.solve(p_value, y.value)
    p_physical = np.linalg.solve(scale.T, p_value) @ np.linalg.inv(scale)
    data = {
        "solver": problem.solver_stats.solver_name,
        "cvxpy_version": cp.__version__,
        "status": problem.status,
        "objective": float(problem.value),
        "design": asdict(design),
        "slope_bounds": sector(design),
        "P_scaled": p_value.tolist(),
        "P_physical": p_physical.tolist(),
        "Y_scaled": y.value.tolist(),
        "L_scaled": l_scaled.ravel().tolist(),
        "L_physical": (scale @ l_scaled).ravel().tolist(),
    }
    data["checks"] = verify_certificate(data, design, dt)
    return data


def read_certificate(path, design, dt):
    data = json.loads(path.read_text())
    if data["design"] != json.loads(json.dumps(asdict(design))):
        raise ValueError(f"{path} was synthesized for a different observer configuration. Rerun synthesize.")
    data["checks"] = verify_certificate(data, design, dt)
    return data


def reciprocal(mass, bounds):
    endpoint = min(max(mass, bounds[0]), bounds[1])
    return 1 / endpoint - (mass - endpoint) / endpoint**2


class MassObserver:
    def __init__(self, design: ObserverDesign, gain, dt):
        self.design = design
        self.gain = np.asarray(gain)
        self.dt = dt
        self.state = np.array([design.initial_mass, design.initial_flow], dtype=float)

    def update(self, measured_acceleration, measured_thrust):
        lo, hi = self.design.thrust_bounds
        active = lo <= measured_thrust <= hi
        derivative = np.array([self.state[1], 0.])
        innovation = np.nan
        if active:
            innovation = measured_acceleration - measured_thrust * reciprocal(self.state[0], self.design.mass_bounds)
            derivative += self.gain * innovation
        self.state += self.dt * derivative
        return active, innovation

    @property
    def controller_mass(self):
        return float(np.clip(self.state[0], *self.design.mass_bounds))
