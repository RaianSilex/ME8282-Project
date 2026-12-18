from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .config import NOMINAL, MODE_LABELS, Route, Run, Gains, ObserverDesign
from .evaluation import evaluate, load_log, write_csv
from .simulation import simulate


def summarize(log, info):
    values = evaluate(log, info)[0][0]
    return dict(seed=info["run"]["seed"], mode=info["mode"],
                position_rms_m=values["position_3d_rms_m"],
                mass_rmse_kg=values["observer_mass_rmse_kg"],
                flow_rmse_kg_s=values["observer_flow_rmse_kg_s"])


def repeat(task):
    seed, mode, gain = task
    log, info = simulate(NOMINAL, Route(), Gains(), ObserverDesign(),
                         replace(Run(), seed=seed), gain, mode)
    return summarize(log, info)


def seed_study(out, gain, jobs):
    nominal = out / "logs" / "nominal"
    rows = [summarize(*load_log(nominal / f"{mode}.npz")) for mode in MODE_LABELS]
    first = Run().seed
    tasks = [(seed, mode, gain) for seed in range(first + 1, first + 5) for mode in MODE_LABELS]
    if jobs == 1:
        rows.extend(map(repeat, tasks))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows.extend(pool.map(repeat, tasks))
    write_csv(out / "seeds.csv", rows)
    rms = {mode: np.array([r["position_rms_m"] for r in rows if r["mode"] == mode])
           for mode in MODE_LABELS}
    reduction = 100 * (1 - rms["lmi"] / rms["fixed"])
    print(f"Five paired seeds, RMS reduction {reduction.min():.3f}% to {reduction.max():.3f}%")
    return rows
