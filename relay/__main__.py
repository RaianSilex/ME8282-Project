import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .config import Gains, MODE_LABELS, ObserverDesign, Route, Run, SCENARIOS, Transfer
from .evaluation import evaluate, load_log, prediction_intervals, save_log, write_csv
from .observer import read_certificate, synthesize
from .simulation import simulate
from .verification import quick_verify


DEFAULT_GAIN = Path("outputs/gain.json")


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _comparison_run(task):
    scenario, route, gains, design, run, gain, mode, out = task
    log, info = simulate(scenario, route, gains, design, run, gain, mode)
    if np.max(np.abs(log["state"][:, 12] - log["schedule_mass"])) > 1e-7:
        raise AssertionError(f"{scenario.name}/{mode}: integrated mass differs from analytic schedule.")
    save_log(out / "logs" / scenario.name / f"{mode}.npz", log, info)
    summary, handoffs = evaluate(log, info)
    return summary, handoffs, prediction_intervals(log, info)


def _plot_comparison(out, summaries):
    from .plotting import comparison_plots, sensitivity_plot

    if any(row["scenario"] == "nominal" for row in summaries):
        data = {mode: load_log(out / "logs" / "nominal" / f"{mode}.npz") for mode in MODE_LABELS}
        comparison_plots({mode: log for mode, (log, _) in data.items()}, data["lmi"][1], out)
    sensitivity_plot(summaries, out)


def compare(args, route, gains, design, run, gain):
    cases = [case for case in SCENARIOS if not args.case or case.name in args.case]
    run = replace(run, cycles=args.cycles, perfect_motion=args.perfect_motion)
    tasks = [(case, route, gains, design, run, gain, mode, args.out)
             for case in cases for mode in MODE_LABELS]
    summaries, handoffs, intervals = [], [], []

    def collect(results):
        for summary, handoff, interval in results:
            print(f"{summary[0]['scenario']:>15} / {summary[0]['mode']:5}  "
                  f"position RMS {summary[0]['position_3d_rms_m']:.4f} m", flush=True)
            summaries.extend(summary)
            handoffs.extend(handoff)
            intervals.extend(interval)

    if args.jobs == 1:
        collect(map(_comparison_run, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            collect(executor.map(_comparison_run, tasks))
    write_csv(args.out / "summary.csv", summaries)
    write_csv(args.out / "handoffs.csv", handoffs)
    interval_path = args.out / "prediction_intervals.csv"
    if intervals:
        write_csv(interval_path, intervals)
    else:
        interval_path.write_text("scenario,mode,start_s,stop_s,samples,min_measured_thrust_n,max_measured_thrust_n\n")
    _write_json(args.out / "scenarios.json", {case.name: case.description for case in cases})

    if not args.no_plots:
        _plot_comparison(args.out, summaries)
    print(f"Comparison saved to {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    synthesis = commands.add_parser("synthesize", help="solve the observer SDP and save its certificate")
    synthesis.add_argument("--gain", type=Path, default=DEFAULT_GAIN)
    synthesis.add_argument("--solver", choices=("CLARABEL", "SCS"), default="CLARABEL")
    verify = commands.add_parser("verify", help="verify certificate, isolated observer and plant, then fly an empty cycle")
    verify.add_argument("--gain", type=Path, default=DEFAULT_GAIN)
    verify.add_argument("--out", type=Path, default=Path("outputs/quick"))
    main_run = commands.add_parser("compare", help="run the three mass modes, save logs, metrics and plots")
    main_run.add_argument("--gain", type=Path, default=DEFAULT_GAIN)
    main_run.add_argument("--out", type=Path, default=Path("outputs/main"))
    main_run.add_argument("--case", choices=[case.name for case in SCENARIOS], action="append")
    main_run.add_argument("--cycles", type=int, default=Run().cycles)
    main_run.add_argument("--jobs", type=int, default=1)
    main_run.add_argument("--perfect-motion", action="store_true", help="debug controller using exact motion state")
    main_run.add_argument("--no-plots", action="store_true")
    plot = commands.add_parser("plot", help="regenerate comparison figures from a completed run")
    plot.add_argument("--out", type=Path, default=Path("outputs/main"))
    replay = commands.add_parser("replay", help="render a GIF of the middle vehicle from a saved NPZ")
    replay.add_argument("--log", type=Path, default=Path("outputs/main/logs/nominal/lmi.npz"))
    replay.add_argument("--out", type=Path, default=Path("outputs/main/relay.gif"))
    replay.add_argument("--cycle", type=int, default=2)
    args = parser.parse_args()
    run, route, design, gains = Run(), Route(), ObserverDesign(), Gains()

    if args.action == "plot":
        with (args.out / "summary.csv").open() as file:
            _plot_comparison(args.out, list(csv.DictReader(file)))
        print(f"Figures saved to {args.out}")
        return
    if args.action == "replay":
        from .plotting import replay_gif

        log, info = load_log(args.log)
        replay_gif(log, info, args.out, args.cycle)
        print(f"Replay saved to {args.out}")
        return
    if args.action == "synthesize":
        certificate = synthesize(design, run.dt, args.solver)
        _write_json(args.gain, certificate)
        print(f"{certificate['solver']}: {certificate['status']}, L = {certificate['L_physical']}")
        print(json.dumps(certificate["checks"], indent=2))
        print(f"Certificate saved to {args.gain}")
        return
    certificate = read_certificate(args.gain, design, run.dt)
    gain = certificate["L_physical"]
    if args.action == "verify":
        from .plotting import observer_plot

        checks = quick_verify(args.out, route, gains, design, run, gain)
        checks["certificate"] = certificate["checks"]
        _write_json(args.out / "checks.json", checks)
        observer_plot(args.out / "observer_cases.csv", args.out / "observer_verification.svg", Transfer(), route.period)
        print(f"Verification passed, empty-cycle RMS {checks['constant_mass_tracking']['position_3d_rms_m']:.4f} m")
        print(f"Verification saved to {args.out}")
    else:
        if args.jobs < 1 or args.cycles < 1:
            parser.error("--jobs and --cycles must be at least 1")
        compare(args, route, gains, design, run, gain)


if __name__ == "__main__":
    main()
