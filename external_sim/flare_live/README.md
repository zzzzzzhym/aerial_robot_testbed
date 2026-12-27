# external_sim/flare_live: CFD-based hybrid simulator (Flare Live 3)

This module plugs an external, CFD-based flight simulator into the repository's simulation loop. It is the hybrid simulation system of Wang et al. [1], released as Flare Live 3.0 and driven through its Workspace RPC Python client (`flarelive_client`, wrapped in `flarelive_session.py`; scenes in `cfd_sim_app_config/*.fll`).

The in-house simulator ([simulation](../../simulation/README.md)) models the rotors with BEMT and the wind with potential flow. The external simulator takes a different route:

- **Far field:** a fluid solver on an adaptive block-structured grid resolves the wind, including the flow around obstacles such as a wall and the wake the vehicle leaves behind.
- **Near field:** an empirical near-object model handles the rotors and airframe, including the dynamic development of the rotor-disk inflow.
- **Coupling:** the two are coupled, so the rotors and the flow interact.

Because it shares neither the BEMT model nor the potential-flow wind with the in-house simulator, it serves as an independent test. A controller or disturbance model that works in both is not exploiting one model's simplifications.

## How it connects (`flarelive_session.py`, `main_process.py`)

`flarelive_session.FlareLiveSession` is the only place that talks to the simulator. On first use it starts a headless Flare Live instance owned by the Python process (`flare-live-cli serve`, stopped when the process exits) and reuses it for every later trial. Each trial opens its scene, edits it inside a temporary Experiment (wind, positions, wall, export settings), initializes, steps through `exchange_simulation_io` (apply inputs, advance to `t + dt`, read outputs), and on `shutdown()` clears the simulation and ends the Experiment, so the scene and the next trial are unaffected. Object handles are re-resolved after the simulation starts.

`P600` implements the same `simulation.scenario.Dynamics` interface as the in-house dynamics, so the scenario, controller and logger are unchanged. Each step it:

1. Converts the commanded rotor speeds to motor throttles (`SimpleMotorModel`) and sends them to the simulator.
2. Reads back the rigid-body state (including $\dot v$ and $\dot\Omega$), the per-rotor forces and speeds, the flow sensors on each rotor, and the end-effector contact force.
3. Fills the same `DynamicsOutput` the controller expects. The background wind at each rotor comes from a lookup in the CFD wind-field library (`cfd_wind_field_lookup/vtk_reader.py`), or from the free stream when there is no wall.

Two more dynamics use the same interface. Each one is a backend of `simulation/scenario_factory.py`, selected by name with `Manager().set_up(dynamics=...)` (`"in_house"` is the in-house simulator):

| `dynamics=` | Dynamics | Scene | Purpose |
|---|---|---|---|
| `"cfd_wall_contact"` | `P600` (`main_process.py`) | `p600_wall_contact.fll` | P600 flights near the wall |
| `"cfd_propeller_test_stand"` | `PropellerTestStand` (`propeller_test_stand.py`) | `p600_test_stand.fll` | single-rotor throttle sweep; produces the data for the BEMT parameter fit ([bemt_traditional_fit](../../learning/bemt_traditional_fit/README.md)) |
| `"cfd_wind_field_collector"` | `WindFieldCollector` (`wind_field_collector.py`) | `p600_wall_contact.fll`, drone disabled, wall moved with `floor.position.x` (as in flights) | records the background wind field (no vehicle) as VTK exports into the wind-field library, batch-run by `simulation/wind_field_batch_generation.ipynb` |

## Estimator evaluation scenarios (`cfd_scenarios.py`)

`python -m external_sim.flare_live.cfd_scenarios --scenario S --estimator daiml|wiba --model CHECKPOINT --tag NAME` flies one closed-loop P600 Neural-Fly figure-8 (12 s by default). It uses the applied-wrench measurement, with torque compensation on. The log goes to `data/runs/<timestamp>_<tag>.csv`, and the realized adaptive gain per step to `..._gain.npy`.

| `--scenario` | Free stream [m/s] | Scene | What it tests |
|---|---|---|---|
| `free` | (−3, 0, 0) | free space | reference |
| `fan_gust` | (−3, 0, 0) | three fans at x = 3.3 m, z = −0.5 / 0 / 0.5, blowing along −x; on 4–6.5 s and 8.5–11 s (throttle 0.9) | time-varying gusts |
| `wall` | (−7, 0, −1) | wall plane at x = −0.5 m; figure-8 moved +0.5 m in x | wall flow |

- **Why fans:** Flare Live rejects free-stream edits while the simulation runs, so the gusts come from fans. Each fan is a clone of the drone's rotor assembly, driven with the rotor inputs. The fluid solver resolves the jets, so the rotors' flow sensors and the measured disturbance see them. The background-wind lookup does not: its library holds steady free-stream fields.
- **Observer:** it runs in output space (`--output_prior`, default 300; [drone README](../../drone/README.md)), so DAIML and WIBA run with the same adaptive gain. This needs `learning/model/<checkpoint>_whitening.npz` from `python -m learning.basis_whitening`. `--output_prior 0` keeps $P_0 = Q = I$.
- **Wind-field library:** `--vtk_dir`, default `~/apps/cfd_sim/wind_field_vtk_fl3`, the library collected with Flare Live 3.

## Quick start: run a simulation
After the one-time [setup](#setup-linux--wsl), from the repository root (`.venv` active or prefix `.venv/bin/`):

```bash
# 1. licence check (activation once per OS user; the key is typed at the prompt, never stored in a file)
~/apps/cfd_sim/flare-live-3.0.0-beta.1-x86_64.AppImage --cli --json account

# 2. one closed-loop flight, P600 figure-8 for 12 s in the CFD (starts and stops its own headless instance; ~2-3 min
#    in free space, ~15 min next to the wall); log -> data/runs/<timestamp>_<tag>.csv
python -m external_sim.flare_live.cfd_scenarios --scenario free --estimator daiml \
    --model wind_free_space_training_cfd_fl3_daiml_bemt_s0 --tag my_first_flight
#    other free stream / wall:  --wind=-9,0,-1 --wall -0.5   (or --wall none)
#    other estimators:          --estimator wiba --model wind_free_space_fl3_wiba_shared_s0
#                               --estimator baseline --model <DAIML checkpoint whose label normalization it uses>

# 3. plot the log (and compare several logs): simulation/simulation_user_guide (config.yaml + .py + notebook)
```

From Python, any scenario of the in-house loop runs in the CFD by choosing the backend:
```python
import sys; sys.path.append("simulation")   # the simulation modules import each other by bare name
import manager
sim = manager.Manager()
sim.set_up(trajectory=..., disturbance_model=..., dynamics="cfd_wall_contact")
sim.run(12.0)
```

**Watching a flight in the GUI.** Start the app with its window (`~/apps/cfd_sim/flare-live-3.0.0-beta.1-x86_64.AppImage`),
note the instance id (`<AppImage> --cli --json instances`), set `ATTACH_INSTANCE_ID` at the top of `flarelive_session.py`
to it, and run the flight: the session then drives that instance instead of a headless one (put it back to `None`
afterwards).

**When a flight stops.** Above about 8 m/s free stream, and next to the wall, the fluid solver sometimes stops
("Could not meet block needs", "Fluid coupling region is invalid"); the flight then ends early with its log kept, and a
re-run usually completes. The free-space operating envelope measured in this repository is in
`claude/cfd_sim_env_setup/step9/fig_cfd_envelope.png` (every try up to |w| = 7.2 m/s completed; about half at (-9, 0, -1)).

## Results

The tracking comparison in the [root README](../../README.md), the estimator replay in [drone](../../drone/README.md), and the training sets `data/training/*cfd*` all come from this simulator.

## Setup (Linux / WSL)
1. Place the Flare Live AppImage at `~/apps/cfd_sim/flare-live-3.0.0-beta.1-x86_64.AppImage` (`chmod +x`). On Ubuntu it needs `sudo apt install libopengl0`.
2. Activate the licence once per OS user: `<AppImage> --cli activate --key-prompt` (or `--cli login` for browser sign-in). Check with `<AppImage> --cli --json account`.
3. Install the Python client shipped inside the AppImage (it is not on PyPI): mount the image with `<AppImage> --appimage-mount` and `pip install <mount>/usr/bin/python/flarelive_client-*.whl`.
4. Put the wind-field library at `~/apps/cfd_sim/wind_field_vtk/<case>/<timestamp>/fluid_blocks/fluid_<n>.vtk`.

Machine-specific locations are constants at the top of `flarelive_session.py` (no environment variables): `APPIMAGE` (the executable), `WORK_DIR` (simulator working directory, `~/apps/cfd_sim/workdir`), `WIND_FIELD_VTK_DIR` (wind-field library, `~/apps/cfd_sim/wind_field_vtk`) and `ATTACH_INSTANCE_ID` (use an already running instance, for example a GUI you are watching, instead of starting a headless one).

The unit tests mock the simulator. A live test flies the P600 for a few ticks in the real simulator (run it on its own, it starts a headless instance):
```bash
FLARELIVE_LIVE_TEST=1 python -m unittest external_sim.flare_live.test.flarelive_session_test.TestLiveP600
```

`aerocae_box_fall.py` is a standalone legacy example that still uses the old Message-control API (`arcpy`, needs `--simulation-io`).

## User guides
- `cfd_wind_field_lookup/vtk_reader_user_guide.ipynb`: load and plot an exported wind field.
- The MuJoCo rigid-body example moved to [../mujoco](../mujoco/README.md).

## References
[1] J. Wang, W. Song, Y. Fan, Y. Wang, X. Liu, "A highly-efficient hybrid simulation system for flight controller design and evaluation of unmanned aerial vehicles," ACM Transactions on Graphics 44(6), article 198 (SIGGRAPH Asia), 2025. https://doi.org/10.1145/3763283
