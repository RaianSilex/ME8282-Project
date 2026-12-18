import csv
import json
import numpy as np


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_log(path, log, info):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **log, metadata=json.dumps(info))


def load_log(path):
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(data["metadata"].item())
        return {key: data[key] for key in data.files if key != "metadata"}, info


def _flow_delay(truth, estimate, first, last, dt, duration):
    if not np.any(truth[first:last+1]):
        return None, None
    max_shift = round(min(5., duration/2) / dt)
    padding = round(1.5 / dt)
    lo, hi = first - padding, last + padding + 1
    if lo - max_shift < 0 or hi + max_shift > len(estimate):
        return None, None
    center = truth[lo:hi] - np.mean(truth[lo:hi])
    norm = np.linalg.norm(center)
    scores = []
    for shift in range(-max_shift, max_shift+1):
        trace = estimate[lo+shift:hi+shift]
        trace = trace - np.mean(trace)
        denominator = norm * np.linalg.norm(trace)
        scores.append(float(center @ trace / denominator) if denominator > 0 else -1.)
    best = int(np.argmax(scores))
    if best in (0, len(scores) - 1) or scores[best] < 0.80:
        return None, scores[best]
    return (best - max_shift) * dt, scores[best]


def evaluate(log, info):
    state, gates = log["state"], log["gates"]
    dt = info["run"]["dt"]
    period = info["route"]["period"]
    cycles = info["run"]["cycles"]
    samples_per_cycle = round(period / dt)
    mode = info["mode"]
    name = info["scenario"]["name"]
    position_error = state[:, :3] - log["desired_position"]
    pos = np.linalg.norm(position_error, axis=1)
    velocity_error = np.linalg.norm(state[:, 3:6] - log["desired_velocity"], axis=1)
    est_mass_error = log["zhat"][:, 0] - state[:, 12]
    est_flow_error = log["zhat"][:, 1] - log["flow"]
    mass_used_error = log["mass_used"] - state[:, 12]
    limited = np.any(log["rotor_limited"], axis=1)

    effort = np.mean((log["rotor_speed"] / info["scenario"]["vehicle"]["max_speed"])**3, axis=1)

    def stats(selection):
        return dict(position_3d_rms_m=rms(pos[selection]), position_3d_peak_m=float(pos[selection].max()),
                    observer_mass_rmse_kg=rms(est_mass_error[selection]),
                    observer_mass_bias_kg=float(est_mass_error[selection].mean()),
                    observer_flow_rmse_kg_s=rms(est_flow_error[selection]),
                    controller_mass_rmse_kg=rms(mass_used_error[selection]),
                    rotor_saturation_fraction=float(limited[selection].mean()),
                    force_limit_fraction=float(log["force_limited"][selection].mean()),
                    prediction_only_fraction=float((~log["correction_active"][selection]).mean()),
                    mean_power_proxy=float(effort[selection].mean()),
                    max_tilt_deg=float(np.rad2deg(np.arccos(
                        np.clip(log["body_z"][selection, 2].min(), -1, 1)))))

    ranges = {"all": slice(0, -1), "cycle_1": slice(0, samples_per_cycle)}
    if cycles > 1:
        ranges["repeated"] = slice(samples_per_cycle, -1)
    summaries = [dict(scenario=name, mode=mode, phase=phase, **stats(selection))
                 for phase, selection in ranges.items()]

    handoffs = []
    for i in range(cycles):
        start, stop = i * samples_per_cycle, (i+1) * samples_per_cycle
        for j, kind in enumerate(("load", "unload")):
            active = np.flatnonzero(gates[start:stop, j]) + start
            if not active.size:
                continue
            position = position_error[active]
            velocity = velocity_error[active]
            a, b = info["scenario"]["transfer"][kind]
            delay, correlation = _flow_delay(log["flow"], log["zhat"][:, 1],
                                             active[0], active[-1], dt, b - a)
            handoffs.append(dict(
                scenario=name, mode=mode, cycle=i+1, transfer=kind, start_s=i*period+a,
                stop_s=i*period+b, vertical_peak_m=float(np.max(np.abs(position[:, 2]))),
                horizontal_peak_m=float(np.max(np.linalg.norm(position[:, :2], axis=1))),
                velocity_error_rms_m_s=rms(velocity), velocity_error_peak_m_s=float(velocity.max()),
                flow_delay_s=delay, flow_alignment_correlation=correlation, **stats(active)))
    return summaries, handoffs


def prediction_intervals(log, info):
    inactive = ~log["correction_active"][:-1]
    edges = np.flatnonzero(np.diff(inactive.astype(int), prepend=0, append=0))
    return [dict(scenario=info["scenario"]["name"], mode=info["mode"], start_s=float(log["time"][a]),
                 stop_s=float(log["time"][b]), samples=int(b-a),
                 min_measured_thrust_n=float(log["measured_thrust"][a:b].min()),
                 max_measured_thrust_n=float(log["measured_thrust"][a:b].max()))
            for a, b in zip(edges[::2], edges[1::2])]
