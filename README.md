# Residual-Corrected MPC for GRITSBots

AE 8803 final project (Joseph Clary, Jonathan Gutknecht, Nikola Rogers).

The baseline is an MPC on the ideal unicycle model. We learn the gap between that
model and how the robots actually move (wheel slip, motor deadband, actuation delay),
then add the learned residual to the MPC's prediction model:

```
x_{k+1} = f(x_k, u_k) + r(z_k)        z_k = (v_meas, w_meas, v_cmd, w_cmd, v_cmd_prev, w_cmd_prev)
```

`r` is learned two ways, with a Gaussian process and with a small neural network.
Both controllers use the same code. The baseline is `MPC(residual=None)`, so any
tracking difference comes from the learned model.

The repo started from the AE 8803 Project 3b scaffold: the bundled Robotarium
simulator, environment setup, and the `LOCAL_SIM` / server-compatibility pattern.

---

## Setup

```bash
conda env create -f environment.yml
conda activate amr_final
pip install -e .
pip install -e ./robotarium_python_simulator
python -c "import rmpc, rps.robotarium; print('OK')"
pytest -q tests          # 22 tests, ~40 s
```

## Workflow

```
 ┌───────────────┐   ┌──────────────┐   ┌──────────────┐   ┌───────────┐   ┌────────────┐
 │ probe_server  │   │ excitation   │──▶│ train_       │──▶│ track     │──▶│ eval_*     │
 │ (what can the │   │ (training    │   │ residual     │   │ (nominal  │   │ (tables +  │
 │  server run?) │   │  data)       │   │ (gp.npz,     │   │  vs gp vs │   │  figures)  │
 └───────────────┘   └──────────────┘   │  nn.npz)     │   │  nn)      │   └────────────┘
                                        └──────────────┘   └───────────┘
```

### 0. Dry-run everything in the simulator (no hardware needed)

```bash
python scripts/sim_pipeline.py          # ~4 min; --quick for ~1.5 min
```

The bundled simulator is a perfect unicycle, so a residual learned there would be
zero. `rmpc/perturbed_sim.py` adds delay, deadband, lag, speed-dependent slip,
lateral skid and pose noise. **Those magnitudes are guesses.** The pipeline proves
the code works end to end; it does not predict the size of the effect on real
GRITSBots. Latest result (`data/sim/pipeline/report/`):

| path, speed | nominal MPC | GP-residual MPC | NN-residual MPC |
|---|---|---|---|
| circle r=0.3 m, 0.11 m/s | 1.5 mm | 0.8 mm (−45%) | 0.9 mm (−42%) |
| circle r=0.3 m, 0.15 m/s | 2.1 mm | 0.8 mm (−61%) | 1.0 mm (−52%) |
| figure-8, 0.13 m/s | 1.6 mm | 1.1 mm (−34%) | 1.0 mm (−34%) |

RMS position error over 2 laps per controller, after a 10 s unscored warm-up.
0.5 s open-loop prediction error on a held-out run: nominal 6.8 mm, GP 1.9 mm, NN 1.9 mm.
Mean MPC solve time per robot per step on a laptop: ~3 ms nominal, ~3.5 ms NN, ~6 ms GP.

### 1. Robotarium runs

Every hardware script is built into **one self-contained file** by `experiments/bundle.py`.
It inlines the `rmpc` modules the script needs and any trained models.
Project 3b had to inline its helpers by hand for the same reason.

```bash
# always test the bundle locally first (LOCAL_SIM = True):
python experiments/bundle.py experiments/excitation.py && python dist/excitation_upload.py
# then build the upload version:
python experiments/bundle.py experiments/excitation.py --real     # -> dist/excitation_upload.py
```

Submitting works the same as in Project 3b. Go to robotarium.gatech.edu, create an
experiment, upload the `dist/*_upload.py` file as the main file, and submit. Results
take about a day. Download the `.npy` files plus `log.txt` into
`data/real/<YYYYMMDD>_<excitation|track|probe>_<id>/` and commit them so the whole
team has the data.

| script | robots | duration | purpose |
|---|---|---|---|
| `experiments/probe_server.py` (bundle with `--real`, or set `LOCAL_SIM = False` by hand) | 1 | ~25 s | Prints package versions (**is CasADi installed?**), the rps API, whether extra uploaded files are visible, QP timing on the server CPU, and the real loop period |
| `experiments/excitation.py` | 3 | 180 s | Step, sine-sweep and random commands, one robot per arena slot (x = −1, 0, +1), with a leash back toward the slot centre. Submit 2–3 times; each run gets a new random seed, printed in the log |
| `experiments/track.py` | 3 | ~4.5 min | Each robot follows its own path. The controller switches every 2 laps: nominal → GP → NN → nominal. The final nominal segment checks for drift. Needs `models/gp.npz` and `models/nn.npz`, which `bundle.py` embeds automatically |

### 2. Train and evaluate

```bash
python scripts/train_residual.py --runs "data/real/*excitation*" --out models
python scripts/eval_prediction.py --runs data/real/<held-out excitation run>
python scripts/eval_tracking.py   --runs "data/real/*track*" --out report
```

Validation always holds out **whole runs**. Neighbouring steps are nearly identical,
so a random per-step split would overstate accuracy.

---

## Repo layout

```
rmpc/                      the library
  dynamics.py              nominal model f(x,u) (exactly what rps integrates), limits, frames
  references.py            circle / figure-8 at constant speed; arena slots; feasibility checks
  kanayama.py              Kanayama tracking law [3] (warm-up lead-in + fallback); go-to-point
  mpc.py                   MPC: SQP/RTI (numpy + cvxopt, default) or CasADi/IPOPT NMPC
  features.py              z_k and residual-target definitions (shared by training + MPC)
  residual.py              GPResidual (sparse/SoR) and NNResidual; numpy inference, .npz export, CasADi exprs
  data.py                  load runs -> (Z, Y); drops barrier-modified and bad-timing steps
  metrics.py, plotting.py  tracking/prediction/compute metrics; report figures
  runners.py               excitation + tracking loops with the shared logging contract
  robotarium_compat.py     same-script-runs-everywhere shims (barrier name, debug())
  perturbed_sim.py         LOCAL ONLY: simulator with fake hardware effects
experiments/               scripts that run on the Robotarium (+ bundle.py)
scripts/                   offline: train, evaluate, sim_pipeline
tests/                     pytest
models/                    trained gp.npz / nn.npz (committed, small)
data/real/                 Robotarium downloads (committed); data/sim/ is generated (ignored)
robotarium_python_simulator/   bundled rps simulator from Project 3b (unchanged)
p3_lib/, scripts/robotarium_experiment.py   Project 3b reference code (random-walk + waypoint controllers)
```

### Logging contract (every hardware script)

All arrays are saved as `.npy` in the working directory. Only these files and
`log.txt` come back from the Robotarium.

| file | shape | meaning |
|---|---|---|
| `poses` | (T,3,N) | pose measured at step k, before the command |
| `cmd_raw` | (T,2,N) | what our controller asked for |
| `cmd` | (T,2,N) | what was actually sent: after the safety barrier and rps wheel thresholding |
| `encoders`, `mode`, `t_wall` | | wheel encoders, controller/excitation mode code, wall-clock time per step |
| `config` | () | JSON string with every setting and the seed (also printed as `CONFIG_JSON` in `log.txt`) |
| tracking only: `ref_x`, `ref_u`, `transient`, `solve_ms`, `solve_ok` | | reference, settle-period mask, MPC timing and status |

Training uses only steps where `cmd == cmd_raw` (barrier inactive) and, on hardware,
where the loop period was close to 33 ms.

## Design notes

- **Limits.** The robots can execute |v ± 0.0525·ω| ≤ 0.2 m/s (per-wheel limit) and
  |ω| ≤ π (the barrier clips here). At speed this rules out sharp turns, which is why
  the fastest paths are 0.15 m/s (circle) and 0.13 m/s (figure-8). The MPC enforces
  these limits as linear constraints.
- **Residual frame.** The residual is learned in the **body frame**, divided by dt,
  so targets are velocities that don't depend on heading.
- **MPC weights.** Defaults in `MPCConfig` were tuned in the perturbed sim: `q_pos=3000`,
  `q_th=1`, horizon 15 (0.5 s), and **no `u − u_ref` penalty**. That penalty ties the
  commands to the *nominal* feed-forward, which is exactly what's wrong when the robot
  slips, and with it the residual MPC barely helped. Re-tune on hardware (`cfg["mpc"]`
  in `experiments/track.py`).
- **Solver.** The default `sqp` backend needs only numpy and cvxopt, which the
  Robotarium already uses for its barrier certificates. It gave the same tracking as
  the full CasADi/IPOPT NMPC in tests. Switch `backend="casadi"` only if the probe shows
  CasADi on the server and it is fast enough.

## Open questions for hardware

1. Is CasADi on the server? Can extra files be uploaded? (Run `probe_server.py`.)
2. What is the real loop period, and does it change with our compute load? (`t_wall`)
3. How big is the real residual compared with Vicon noise? Is 2–3 excitation runs enough data?
4. If the barrier activates often, increase robot spacing (`SLOT_CENTERS` / leash sizes).

## Who does what (from the proposal)

| work | owner |
|---|---|
| Nominal MPC (`mpc.py`, `references.py`, `kanayama.py`), weight tuning | Clary |
| Robotarium data collection (`excitation.py`, probe) | Gutknecht |
| GP / NN residuals, prediction-error evaluation (`residual.py`, `train_residual.py`, `eval_prediction.py`) | Rogers |
| Hardware evaluation runs (`track.py`, `eval_tracking.py`) | Gutknecht, Rogers |
| Report | All |
