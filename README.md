# Aerial Robot Testbed
This repository provides a experimental platform to explore novel control and planning methods for aerial robots.

## Introduction

This repository is the original development testbed for [5]. It flies multirotors through strong wind, including the wind around a vertical wall. It combines:
- a geometric controller that cancels the aerodynamic disturbance force **and torque**;
- learned disturbance models that adapt online;
- a blade element momentum (BEMT) rotor model fitted to data;
- two independent simulators, one in-house and one CFD-based.

**Highlights**
- **WIBA (Wind-magnitude-Invariant Bilinear Adaptation) matches DAIML (Domain Adversarially Invariant Meta-Learning) in a CFD-based simulator.** The Neural-Fly figure-8 [4] was flown in the CFD-based simulator [7] at wind (−9, 0, −1) m/s, with both the disturbance force and torque compensated. Our WIBA estimator settles to the same **0.15 m** position RMSE as DAIML [4]; its extra whole-run error comes from the start-up transient, while its online fit converges.

<img src="readme_assets/images/figure8_cfd_daiml_vs_wiba.png" alt="Figure-8 tracking: DAIML vs WIBA, force + torque compensation" width="700"/>

| Estimator, compensation | Position RMSE, whole run [m] | Position RMSE, second half [m] |
|---|---|---|
| DAIML, force + torque | 0.28 | 0.15 |
| WIBA, force + torque | 0.34 | 0.15 |

The WIBA flight used the force-trained basis with its torque coefficients fitted online on the same basis; the WIBA model trained on force and torque together has not been flown yet. These flights used an extra 0.3 s low-pass on the torque compensation, which has since been removed (see [drone/lessons_learned.md](drone/lessons_learned.md)); they are to be re-flown without it.

- **Force and torque from one learned basis.** Every estimator estimates the 6-D disturbance: the adaptive baseline, DAIML [4], our windowed GRU, and our WIBA. The learned ones can be trained on force and torque labels together.
- **WIBA**, our basis-function model built on a pure MLP (no GRU): the deployed network never sees the wind speed, and a bilinear coefficient fitted online carries the whole wind dependence. It therefore does not need to extrapolate to winds stronger than its training data.
- **A rotor model that stays physical yet flexible.** The BEMT [6] airfoil profile is fitted to data with a bounded, knot-based correction. The result is lookup tables that give rotor force in winds up to 15 m/s fast enough for the control loop.

## System overview

Each module has its own README with the full formulation. The sections below summarize them.

### 1) Controller and disturbance estimators: [drone](drone/README.md)

The controller is the geometric tracking controller on SE(3) [2], implemented following [5]. The position loop is a PD on position and velocity error with gravity and acceleration feed-forward, and it subtracts the estimated disturbance force. The attitude loop subtracts the estimated disturbance torque, saturated. Rotor speeds are found by inverting the BEMT lookup table at each rotor's local wind. Why the torque compensation is necessary is shown in [drone/lessons_learned.md](drone/lessons_learned.md).

Each estimator models the disturbance as a set of basis functions times coefficients. The coefficients are adapted online by the composite adaptation law of Neural-Fly [4], run as a Kalman filter. They are driven by the tracking error and by the measured disturbance: the force and torque that the rigid-body equations need, minus the thrust and torque the rotors apply (rotor table at the sensed rotor speeds, so rotor lag and saturation are not mistaken for disturbance). The formulation is in the [drone README](drone/README.md).

<table>
  <tr>
    <td><img src="readme_assets/images/control_flow_diagram.png" alt="Control flow diagram" width="520"/></td>
    <td><img src="readme_assets/images/drone_tracking_a_trajectory.png" alt="Trajectory tracking" width="520"/></td>
  </tr>
</table>

### 2) Rotor aerodynamics with BEMT: [inflow_model](inflow_model/README.md)

The hybrid blade element / momentum model of Gill and D'Andrea [6] gives the thrust and in-plane drag of a propeller in arbitrary wind. Per blade element, it solves the induced velocity so that the blade-element thrust equals the momentum-theory thrust. The solutions are precomputed into lookup tables over wind speed, wind angle and rotor speed.

<img src="inflow_model/readme_assets/images/p600_rotor_force_vs_wind.png" alt="P600 rotor force vs wind" width="760"/>

### 3) Aerodynamic parameter fitting: [learning/bemt_traditional_fit](learning/bemt_traditional_fit/README.md)

The airfoil coefficients are fitted to single-rotor test data in three stages:
1. A global search with the measured inflow, which needs no inner root-finding.
2. A BEMT refinement with the inflow solved by momentum theory.
3. A fit of a **correction band**.

The closed-form lift and drag coefficient curves over the angle of attack are rigid. The correction relaxes it with bounded offsets at adjustment knots across the angle of attack, linearly interpolated, so the curve can bend where the data asks while staying within a band around the physical profile.

<img src="learning/bemt_traditional_fit/readme_assets/images/p600_cl_cd_band_correction.png" alt="CL/CD band correction" width="760"/>

### 4) Learning-based disturbance models: [learning](learning/README.md)

| Model | Formulation |
|---|---|
| **DAIML** (replication of [4]) | a φ-net basis shared across wind conditions, with per-condition coefficients and an adversarial discriminator during training |
| **Windowed GRU predictor + adaptive residual** (ours, first proposal) | a GRU over the last 0.1 s of state, rotor speeds and local rotor wind predicts the disturbance directly; an online adaptive term with a constant basis absorbs the residual. Best in-domain fit, but it does not generalize to out-of-domain wind |
| **WIBA** (ours, final proposal) | a **pure MLP** (residual feed-forward blocks, no GRU or other recurrent layer) maps the flattened last 0.1 s window of wind-magnitude-free features to a basis; the disturbance is the basis times bilinear coefficients, which a hypernetwork of the relative wind speed produces in training and Neural-Fly's adaptation law (the same observer as DAIML) fits in flight |

All three can be trained on force and torque labels together. How we arrived at WIBA (why a plain MLP fails, why a time window helps, why the GRU does not generalize) is summarized in **[learning/lessons_learned.md](learning/lessons_learned.md)**; the controller-side lessons are in **[drone/lessons_learned.md](drone/lessons_learned.md)**. `drone/estimator_replay.py` compares the deployed estimators on logged flights. The adaptive estimators update on the current measurement before reporting, while WIBA predicts before it updates; see the [drone README](drone/README.md) for how to read the chart:

<img src="drone/readme_assets/images/estimator_rmse_cfd_wind9.png" alt="Estimator RMSE on a CFD-simulator flight" width="760"/>

### 5) Simulators: [simulation](simulation/README.md) and [external_sim](external_sim/README.md)

- **In-house simulator:**
  - rigid-body dynamics with BEMT rotors at each rotor's local wind;
  - the wind field around a vertical wall, from potential flow past a flat plate;
  - an IMU noise model (bias, noise density, misalignment, vibration harmonics), rotor lag, body drag, wall effect and wall contact.

  Every effect can be switched on and off, which makes it the place to design controllers and generate training data.
- **External simulator:** the CFD-based hybrid simulation system of Wang et al. [7]. It resolves the far-field flow with a fluid solver and couples it to a near-object rotor model with dynamic inflow. It shares neither the BEMT model nor the potential-flow wind with the in-house simulator, so it serves as the independent test.

<img src="readme_assets/images/flow_field_3d.png" alt="3D wind flow field" width="520"/>

### 6) Trajectory generation (based on [3])
<img src="readme_assets/images/randomly_sampled_trajectory_10seeds.png" alt="Randomly sampled trajectories" width="520"/>

### 7) Replication and extensions of [4]
Neural-Fly's DAIML and its figure-8 test are reproduced on a P600 re-massed to Neural-Fly's thrust-to-weight ratio (`drone.parameters.MockNeuralFlyByP600`, `drone.trajectory.NeuralFlyFigure8`). They are extended with torque compensation and the GRU and WIBA models above.

## How-to
In each module directory, there is at least one user manual .ipynb, which is ready to run. 

To run a specific module, use the following command to ensure the dependencies are properly called:

```bash
python -m <module_name>
```

To run all unit tests, in the repo root folder, run 

```bash
python -m unittest discover -s . -p "*_test.py"
```

The figures in this README and the module READMEs are produced by the last cell of the user guide named in each module README:

| Figures | Notebook |
|---|---|
| figure-8 tracking and RMSE tables (root README, `drone/lessons_learned.md`) | `simulation/simulation_user_guide/` (`config.yaml` comparisons `readme_daiml_vs_wiba`, `readme_torque_compensation`) |
| estimator comparison | `drone/disturbance_estimator_user_guide.ipynb` |
| rotor force in wind | `inflow_model/propeller_lookup_table_users_guide.ipynb` |
| CL/CD correction | `learning/bemt_traditional_fit/single_propeller_param_fitter_users_guide.ipynb` |

The flight logs and training data they read (`data/runs/`, `data/training/`) are not checked in.

## AI-Assisted Development

Parts of this repository (implementation, refactoring, documentation and tests)
were developed with AI coding assistants (Claude Code). All AI-assisted changes
were reviewed, tested and validated by the author, who takes full responsibility
for the code, its correctness and its licensing. AI tools are not credited as
authors. AI-assisted commits are marked with an `Assisted-by:` (or
`Co-Authored-By:`) trailer naming the tool and model.

## Reference  
[1]: Link to Neural-fly repo: https://github.com/aerorobotics/neural-fly  
[2]: Lee, Taeyoung, Melvin Leok, and N. Harris McClamroch. "Geometric tracking control of a quadrotor UAV on SE (3)." 49th IEEE conference on decision and control (CDC). IEEE, 2010.  
[3]: Mellinger, Daniel, and Vijay Kumar. "Minimum snap trajectory generation and control for quadrotors." 2011 IEEE international conference on robotics and automation. IEEE, 2011.  
[4]: O’Connell, Michael, et al. "Neural-fly enables rapid learning for agile flight in strong winds." Science Robotics 7.66 (2022): eabm6597.  
[5]: Zhang, Yiming, and Junyi Geng. "Physics-infused Learning for Aerial Manipulator in Winds and Near-Wall Environments." AIAA SCITECH 2026 Forum. 2026.  
[6]: Gill, Rajan, and Raffaello D'Andrea. "Propeller thrust and drag in forward flight." 2017 IEEE Conference on Control Technology and Applications (CCTA). IEEE, 2017.  
[7]: Wang, Jiwei, Wenbin Song, Yicheng Fan, Yang Wang, and Xiaopei Liu. "A highly-efficient hybrid simulation system for flight controller design and evaluation of unmanned aerial vehicles." ACM Transactions on Graphics 44.6 (2025): 198.
