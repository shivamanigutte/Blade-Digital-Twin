[![CI](https://github.com)](https://github.com)
[![License: MIT](https://shields.io)](LICENSE)

> **Interactive Web App:** [Launch the Live Streamlit Digital Twin](https://blade-digital-twin-blatwmuq4m8a28pr9aazq9.streamlit.app) (or run `streamlit run streamlit_app.py` locally) to test root stress, fillet radius, and thermal gradient scenarios in real time.

![Python 3.12+](https://shields.io)

# Blade-root digital twin: tracking a fatigue crack with physics, a neural net and a Kalman filter

Turbine blades crack at the root, where stress piles up around the fillet. This project builds a small
digital twin of that situation: it models a semi-elliptical crack growing under cyclic load, watches it
through noisy sensors, and forecasts how many cycles are left before failure.

I built it as a hands-on way to connect mechanical engineering (fracture mechanics, FEA) with machine
learning (physics-informed neural networks, state estimation). It is a learning and portfolio project,
not a certified life-prediction tool. The [limitations](#what-this-is-and-isnt) are spelled out below.

![Crack depth tracking and RUL forecast](docs/digital_twin_rul_results.png)

*Left: true crack depth, a raw strain-gauge estimate, and the filtered estimate. Right: true vs estimated
remaining life. This figure was produced with the Paris-law growth model (`python main.py --skip-pinn`);
run the full pipeline to get the PINN version.*

## Figure gallery

Every run of `python main.py` regenerates these in `docs/figures/` (the PINN training curve appears too when TensorFlow is installed).

| | |
|---|---|
| ![Geometry](docs/figures/01_geometry.png) | ![Training data](docs/figures/02_training_data.png) |
| ![Growth curves](docs/figures/03_growth_curves.png) | ![Life map](docs/figures/04_life_map.png) |
| ![Crack front](docs/figures/05_crack_shape_evolution.png) | ![Filter uncertainty](docs/figures/06_filter_uncertainty.png) |
| ![Twin dashboard](docs/figures/08_twin_dashboard.png) | |

## The digital twin

`BladeDigitalTwin` (in `src/bladetwin/digital_twin.py`) is the twin proper: a stateful object that mirrors one
blade. Feed it readings as they arrive and it updates its estimate of the hidden crack, its own uncertainty,
the remaining life, and an alert level (OK / WARNING / CRITICAL, thresholds in `config.py`). It can be saved to
JSON and reloaded, so it survives restarts.

```python
from bladetwin.digital_twin import BladeDigitalTwin
twin = BladeDigitalTwin(stress=245, fillet_r=3.5, temp_delta=500)
print(twin.ingest(cycles=12000, strain=1.31, freq=0.21))
```

Or run it on a recorded sensor file (`cycles,strain,freq`):

```bash
python scripts/run_twin_on_csv.py data/sample_sensor_stream.csv --save-state results/twin_state.json
```

Pass a PINN-based growth model (`pinn.make_growth_model(model)`) as `growth_model` to use the neural
network instead of the Paris-law integrator. For now the sensor stream is simulated; swap in real readings once
you have a calibrated sensor model.

## Calibrating with public data

The Paris constants in `config.py` are a demo value. To anchor them to real measurements:

```bash
python scripts/download_public_data.py        # FATACRACK benchmark, Zenodo, CC-BY 4.0
python scripts/calibrate_from_data.py data/public/fatacrack/<file>.csv \
    --dk-col <name> --dadn-col <name> --dk-unit "MPa.sqrt(m)" --dadn-unit "m/cycle" \
    --material "aluminium alloy" --source "doi:10.5281/zenodo.3891441"
python main.py --calibration results/calibration.json
```

The fit is a log-log regression with a bootstrap confidence interval and a hold-out check
(`src/bladetwin/calibration.py`). It also accepts crack-length-vs-cycles curves (Virkler-style a(N) data) via
`dk_dadn_from_a_n`. `--demo` runs the same code on clearly labelled synthetic stand-in data to check the pipeline.

Dataset: Langlois et al., *Multi-partner benchmark experiment of fatigue crack growth measurements from
GDR 3651 FATACRACK*, Zenodo, doi:10.5281/zenodo.3891441 (stainless steel and aluminium alloy).
**Caveat:** it is not Inconel 718. It validates the method and calibration workflow, but Inconel-specific
constants have to come from Inconel data (published tables or your own tests). Say which material
the constants came from whenever you quote a life prediction.

## What it does

| Stage | What happens | Tools |
|---|---|---|
| 1. CAD | Parametric blade root with dovetail-style grooves, root fillets and a thin semi-elliptical crack | CadQuery |
| 2. Mesh | Quadratic tetrahedra, fine around the crack front and coarse elsewhere | Gmsh |
| 3. FEA | Writes a CalculiX deck (steady thermal gradient + centrifugal load, Inconel 718) and can run it | CalculiX |
| 4. PINN | Learns crack depth `a` and surface half-length `c` vs cycles, stress, fillet radius and temperature, with the Paris law as a physics constraint | TensorFlow |
| 5. Twin | Extended Kalman filter fuses the growth model with two noisy sensors, then forecasts remaining useful life | NumPy |

Stages 1 to 4 are optional: if a library is missing the pipeline says so, skips that stage, and still runs
the physics, the filter and the plots.

## Quick start

```bash
git clone https://github.com/shivamanigutte/blade-digital-twin.git
cd blade-digital-twin
python -m venv .venv && source .venv/bin/activate

# Lightweight: physics + Kalman filter + plots + tests
pip install -r requirements-dev.txt && pip install -e .
python main.py --skip-pinn
python -m pytest -q

# Everything (TensorFlow, CadQuery, Gmsh, PyVista)
pip install -r requirements-full.txt && pip install -e .
python main.py --render          # add --fea to also run CalculiX (needs `ccx` on PATH)
```

Outputs land in `docs/` (figures), `results/metrics.json`, `cad/step_files/`, `fea/mesh_files/`,
`fea/calculix/` and `models/` (PINN weights). Useful flags: `--epochs 5000`, `--skip-cad`, `--skip-mesh`,
`--seed 1`. On a headless server the PyVista render needs OSMesa or `xvfb-run`.

## Project layout

```
main.py                    command-line entry point
src/bladetwin/
  config.py                every constant (geometry, material, Paris law, noise): edit here
  physics.py               stress intensity, Paris law, RK4 integrator, dataset, RUL (NumPy only)
  pinn.py                  TensorFlow PINN, physics loss, training loop
  ekf.py                   extended Kalman filter
  calibration.py           Paris-law fitting from public data (units, bootstrap CI, hold-out)
  digital_twin.py          the stateful BladeDigitalTwin (ingest, forecast, alert, save/load)
  twin.py                  closed-loop simulation: true crack, sensors, filter, RUL
  cad.py / mesh.py / fea.py   CadQuery geometry, Gmsh mesh, CalculiX deck + parser
  viz.py                   plots, figure gallery and 3D render
  pipeline.py              wires the stages together
scripts/calibrate_paris.py re-calibrate the Paris coefficient to a target life
tests/                     pytest suite (the PINN tests skip if TensorFlow is absent)
docs/ARCHITECTURE.md       how the pieces connect and where the model is simplified
```

## The model in one paragraph

Crack depth `a` and surface half-length `c` grow according to the coupled Paris law,
`da/dN = C(T) · ΔK_a^m` and `dc/dN = C(T) · ΔK_c^m`, with `C(T) = C · exp(β (ΔT − T_ref))`. The stress
intensity factors use a simplified Newman–Raju form with a rough fillet stress-concentration factor.
Training data comes from integrating this law at random operating points, so the data loss and the physics
loss agree with each other. The PINN gets the initial condition built into its output layer and is
trained on both labelled points and unlabelled collocation points. The Kalman filter uses the PINN for the
mean growth, the Paris-law rates for its Jacobian, and two surrogate sensors (strain and frequency shift)
for corrections. RUL comes from integrating the Paris law forward from the filtered state.

## What this is (and isn't)

- The Paris coefficient is calibrated so the nominal case fails at about 40,000 cycles
  (`scripts/calibrate_paris.py`). It is **not** a measured Inconel 718 value.
- "Sensor" readings are simulated from illustrative formulas. With real hardware you would calibrate them.
- The 3D stress picture from `--render` uses an illustrative analytic field and says so in its title; it is
  not CalculiX output. The solver results go to `fea/calculix/fea_3d_results.csv` when you pass `--fea`.
- The SIF and fillet model ignore finite-thickness effects and use room-temperature material properties.
- What has been run so far: the physics, Kalman filter, deck writer and result parser, with unit tests.
  The TensorFlow, CadQuery, Gmsh and CalculiX stages are written to match those tested pieces but still
  need a first run on your machine; if a stage misbehaves, open an issue or check `CHANGELOG.md`
  for the assumptions I made.

## Ideas for next steps

- Replace the synthetic data with real FEA sweeps (the CSV hook is already there)
- Fit Paris constants to published Inconel 718 crack-growth data
- Add a Streamlit dashboard on top of `twin.simulate_twin`
- Try an unscented Kalman filter or a particle filter for the strongly nonlinear end of life

## License

MIT, see [LICENSE](LICENSE).
