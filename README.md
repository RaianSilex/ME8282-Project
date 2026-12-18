# ME 8282 — Sliding-mode control and mass flow estimation

Raian Haider Chowdhury

## Python

Extract the entire archive into a writable folder. Open a terminal there.
With Python 3.10 or later and your virtual environment active, run

```bash
python run_project.py
```

If the packages are missing, first run

```bash
python -m pip install -r requirements.txt
```

The default command validates the supplied full-precision gain, runs the
plant and observer tests, compares all 18 flights, and repeats the nominal
experiment with four more seeds. Use `--jobs 1` for sequential execution.
By default results go under `outputs/` beside the script. To change the
destination use `--out` followed by a directory path. Running again in
the same directory replaces generated outputs.

To also solve the two endpoint LMIs from scratch, run

```bash
python -m pip install -r requirements-synthesis.txt
python run_project.py --synthesize
```

The solver may differ in its last digits. Both workflows check the
continuous inequalities and discrete contraction before simulation.
The reported run used Python 3.12, NumPy 2.3.5, SciPy 1.17.0,
Matplotlib 3.10.8, CVXPY 1.9.4 and Clarabel 0.11.1.

### Outputs

| Path | Description |
| --- | --- |
| `gain.json` | Observer design, full-precision gain and checks |
| `quick/` | Plant tests, observer tests and verification plots |
| `main/summary.csv` | Overall, first-cycle and repeated-cycle scores |
| `main/handoffs.csv` | Pickup and drop-off results by cycle |
| `main/seeds.csv` | Five paired nominal trials per mass mode |
| `main/audit.json` | Integration, contraction and calibration checks |
| `main/logs/` | Simulation traces in NumPy NPZ format |
| `main/*.svg`, `main/*.pdf` | Vector figures and the control diagram |

The two spatial plots use the nominal flight logs from the second lap.
`07_route_3d` shows the observer flight in world coordinates. The dashed
gray outline on the lower plane is the projection of the flight path.
`08_vertical_error_3d` compares actual minus desired altitude in centimeters
along the reference path for the fixed mass and the observer. Each plot
uses an orthographic projection with separate horizontal and vertical
scales. Ready-to-use PDF and SVG copies are in `figures_3d/`. Running the
project regenerates both plots in `outputs/main/` along with the other figures.

The last state at 360 s is retained in the logs and excluded from scores.
Every flight runs the observer. Only the `lmi` mode uses its mass output.
In `handoffs.csv`, empty delay cells indicate insufficient padding or an
unreliable correlation peak. The first pickup starts at the first sample.
The 50% payload test keeps the same fixed setting of 2.30 kg.

Optional commands from the extracted folder after the default run

```bash
python -m relay plot
python -m relay replay
```
