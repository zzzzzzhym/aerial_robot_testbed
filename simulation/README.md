# simulation: the in-house simulator

The in-house simulator is a lightweight Python loop for designing controllers and generating training data quickly. Its strength is control over the physics. Rotor aerodynamics come from the fitted BEMT model, the wind field around a wall from potential flow, and sensors from datasheet noise models. Each effect can be switched, scaled or replaced independently. For a CFD-based ground truth, the same controller runs in the external simulator (see [external_sim/flare_live](../external_sim/flare_live/README.md)).

![3D wind flow field](../readme_assets/images/flow_field_3d.png)

## Structure

| File | Role |
|---|---|
| `manager.py` | entry point: `Manager().set_up(disturbance_model=..., trajectory=..., dynamics=...)`, then `run(t_end)` |
| `scenario.py`, `scenario_factory.py` | wire the trajectory, controller, dynamics, sensor and disturbance into a scenario. `dynamics` selects the simulator backend from `scenario_factory.DYNAMICS_BACKENDS`: `"in_house"`, or one of the CFD-based backends `"cfd_wall_contact"` (default), `"cfd_propeller_test_stand"`, `"cfd_wind_field_collector"` (see [external_sim/flare_live](../external_sim/flare_live/README.md)); a backend's module is imported only when it is selected |
| `engine.py` | steps the scenario at a fixed `dt` |
| `interface.py` | data contracts between the blocks: sensor data, dynamics output, controller output |
| `sim_logger.py`, `logger_config.yaml` | log every block's signals. `logger_config.yaml` selects the training CSV columns; `dump_full_log` writes a full log to `data/runs/` |
| `plotter.py` | standard plots, `plot_tracking_comparison` / `position_rmse` to compare saved flights side by side, and animation |

The vehicle side comes from [drone](../drone/README.md):

| Component | Source |
|---|---|
| Rigid-body dynamics | `dynamics.py`, `dynamics_state.py` |
| Rotors | `rotor.py`, `propeller.py` |
| Vehicles | `parameters.py`: P600, and `MockNeuralFlyByP600`, re-massed to Neural-Fly's thrust-to-weight ratio of 2.2 |
| Trajectories | `trajectory.py`: figure-8s, including Neural-Fly's `NeuralFlyFigure8`, circles and random minimum-snap waypoints from [trajectory_generation](../trajectory_generation) |

## Physics modelled

- **Rotor aerodynamics in wind:** each rotor's force comes from the BEMT lookup table ([inflow_model](../inflow_model/README.md)), evaluated at that rotor's local wind, its own velocity, the disk pose and the rotor speed. The difference from the commanded thrust and torque is the aerodynamic disturbance. Rotor speeds follow the command through a first-order lag.
- **Wind field near a vertical wall** (`drone.disturbance_model.WindEffectNearWall`, `flow_pass_object/`): the horizontal wind around a wall of finite width comes from inviscid potential flow past a flat plate, solved by conformal mapping (derived in `flow_pass_object/flow_ellipse_and_flat_plate_derivation.ipynb`). The vertical wind component is taken from the free stream. Each rotor sees its own local wind, so the field's gradient across the vehicle produces moments.
- **Body drag:** a drag force on the airframe from the relative airspeed (`AirDrag` / the body term of `WindEffectNearWall`).
- **Other disturbances:** wall (proximity) effect (`WallEffect`, after the pressure-chamber study of de Pierrepont Franzetti et al., 2024), end-effector contact with the wall (`WallContact`), sinusoidal gusts, and an `AggregatedDisturbance` that combines them.
- **Sensor model** (`drone/imu_model.py`, `drone/sensor.py`): IMU turn-on bias, noise density and axis misalignment from the Epson M-G365 datasheet, plus vibration-induced banded harmonics. The controller sees the noisy body rate (`sensed_omega`).

## User guides
- [`simulation_user_guide/`](simulation_user_guide/) (`config.yaml` + `simulation_user_guide.py` + a launcher notebook): run a flight, inspect it, and compare saved flights: position error and disturbance-force / torque estimate error over time (left) with their RMSE per time window (right), several logs per group (repeats, seeds). The comparisons `readme_daiml_vs_wiba` and `readme_torque_compensation` make the tracking figures and RMSE tables of the [root README](../README.md) and `drone/lessons_learned.md`.
- `training_data_user_guide/`: batch generation of training logs (`data/training/<subfolder>`).
- `wind_field_batch_generation.ipynb`: batch export of CFD wind fields from the external simulator (see [external_sim/flare_live](../external_sim/flare_live/README.md)).
- `simulation_paper_result_generator.ipynb`: paper figures.
