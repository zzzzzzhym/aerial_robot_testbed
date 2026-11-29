# external_sim: CFD-based hybrid simulator

This module plugs an external, CFD-based flight simulator into the repository's simulation loop. It is the hybrid simulation system of Wang et al. [1], driven through its Python API (`arcpy`, scenes in `cfd_sim_app_config/*.art`).

The in-house simulator ([simulation](../simulation/README.md)) models the rotors with BEMT and the wind with potential flow. The external simulator takes a different route:

- **Far field:** a fluid solver on an adaptive block-structured grid resolves the wind, including the flow around obstacles such as a wall and the wake the vehicle leaves behind.
- **Near field:** an empirical near-object model handles the rotors and airframe, including the dynamic development of the rotor-disk inflow.
- **Coupling:** the two are coupled, so the rotors and the flow interact.

Because it shares neither the BEMT model nor the potential-flow wind with the in-house simulator, it serves as an independent test. A controller or disturbance model that works in both is not exploiting one model's simplifications.

## How it connects (`main_process.py`)

`P600` implements the same `simulation.scenario.Dynamics` interface as the in-house dynamics, so the scenario, controller and logger are unchanged. Each step it:

1. Converts the commanded rotor speeds to motor throttles (`SimpleMotorModel`) and sends them to the simulator.
2. Reads back the rigid-body state (including $\dot v$ and $\dot\Omega$), the per-rotor forces and speeds, the flow sensors on each rotor, and the end-effector contact force.
3. Fills the same `DynamicsOutput` the controller expects. The background wind at each rotor comes from a lookup in the CFD wind-field library (`cfd_wind_field_lookup/vtk_reader.py`), or from the free stream when there is no wall.

Two more dynamics use the same interface:

| Dynamics | Purpose |
|---|---|
| `PropellerTestStand` (`propeller_test_stand.py`) | single-rotor throttle sweep; produces the data for the BEMT parameter fit ([bemt_traditional_fit](../learning/bemt_traditional_fit/README.md)) |
| `WindFieldCollector` (`wind_field_collector.py`) | records the background wind field (no vehicle) as VTK exports, batch-run by `simulation/wind_field_batch_generation.ipynb` |

## Results

The tracking comparison in the [root README](../README.md), the estimator replay in [drone](../drone/README.md), and the training sets `data/training/*cfd*` all come from this simulator.

## Requirements and user guides
- The simulator application must be installed and running with the matching `.art` scene. The wind-field library path in `main_process.py` is machine-specific.
- `cfd_wind_field_lookup/vtk_reader_user_guide.ipynb`: load and plot an exported wind field.
- `mujoco_user_guideline.ipynb`: a separate MuJoCo rigid-body example (`mujoco_world.py`).

## References
[1] J. Wang, W. Song, Y. Fan, Y. Wang, X. Liu, "A highly-efficient hybrid simulation system for flight controller design and evaluation of unmanned aerial vehicles," ACM Transactions on Graphics 44(6), article 198 (SIGGRAPH Asia), 2025. https://doi.org/10.1145/3763283
