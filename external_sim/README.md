# external_sim: external simulators

Simulators outside the in-house loop ([simulation](../simulation/README.md)), each in its own folder:

| Folder | Simulator | Used for |
|---|---|---|
| [flare_live](flare_live/README.md) | Flare Live 3, the CFD-based hybrid simulator (Workspace RPC, `flarelive_client`) | P600 closed-loop flights in resolved wind and wall flow, training-data generation, wind-field library collection, propeller test stand |
| [mujoco](mujoco/README.md) | MuJoCo rigid-body physics | a standalone falling-box example |

The CFD flights plug into the in-house loop as a dynamics backend (`simulation/scenario_factory.py`,
`Manager().set_up(dynamics="cfd_wall_contact" | "cfd_propeller_test_stand" | "cfd_wind_field_collector")`), so the
scenario, controller and logger are the same as in the in-house simulator.

Quick start for a CFD flight (after the [one-time setup](flare_live/README.md#setup-linux--wsl)):
```bash
.venv/bin/python -m external_sim.flare_live.cfd_scenarios --scenario free --estimator daiml \
    --model wind_free_space_training_cfd_fl3_daiml_bemt_s0 --tag my_first_flight
```
More commands (other winds, the wall, watching in the GUI) are in [flare_live/README.md](flare_live/README.md#quick-start-run-a-simulation).
