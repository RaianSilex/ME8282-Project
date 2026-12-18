import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from relay.__main__ import compare, _write_json
from relay.config import Gains, ObserverDesign, Route, Run, Transfer
from relay.observer import read_certificate, synthesize
from relay.robustness import seed_study
from relay.verification import quick_verify
from relay.audit import audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument("--synthesize", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    from relay.plotting import observer_plot
    root = Path(__file__).resolve().parent
    out = args.out or root / "outputs"
    route, gains, design, run = Route(), Gains(), ObserverDesign(), Run()
    if args.synthesize:
        certificate = synthesize(design, run.dt)
    else:
        certificate = read_certificate(root / "observer_gain.json", design, run.dt)
    _write_json(out / "gain.json", certificate)
    gain = certificate["L_physical"]
    quick = out / "quick"
    checks = quick_verify(quick, route, gains, design, run, gain)
    checks["certificate"] = certificate["checks"]
    _write_json(quick / "checks.json", checks)
    observer_plot(quick / "observer_cases.csv", quick / "observer_verification.svg", Transfer(), route.period)
    print("Observer, allocation, reference, mass balance and hover checks passed.", flush=True)
    folder = out / "main"
    options = SimpleNamespace(case=None, cycles=run.cycles, perfect_motion=False,
                              out=folder, jobs=args.jobs, no_plots=False)
    compare(options, route, gains, design, run, gain)
    _write_json(folder / "audit.json", audit(folder, certificate))
    print("Repeating the nominal flights with four additional seeds.", flush=True)
    seed_study(folder, gain, args.jobs)
    print(f"Results saved in {out.resolve()}")


if __name__ == "__main__":
    main()
