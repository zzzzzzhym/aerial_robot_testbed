## Introduction
![system diagram](readme_assets/images/learning_module_system_diagram.svg)

The learning module turns logged flights into disturbance models that the controller's estimators deploy (see [drone](../drone/README.md)). Its other part, the BEMT parameter fitting, is described in [bemt_traditional_fit](bemt_traditional_fit/README.md).

## Data and labels

Flights are logged by the simulators (`simulation/`, `external_sim/`) into `data/training/<subfolder>/*.csv`. `signal_post_processing.py` adds the derived columns. All quantities are in the body frame, matching what the controller measures online:

| Label | Definition |
|---|---|
| disturbance force | `f_disturb_sensed_raw`, $y_f = R^\top m(\dot v + g e_3) - f$ |
| disturbance torque | `torque_disturb_sensed_raw`, $y_\tau = J\dot\Omega + \Omega\times J\Omega - \tau$ (body-frame $\dot\Omega$; $\tau$, like $f$ in the force label, is the command applied during the step, i.e. the previous tick's command) |

The torque columns are written by `python -m learning.signal_post_processing --torque-only <subfolders>`. The same command also writes `omega_dot_body` and `torque_ctrl_input_prev`, the extra inputs of the v2 torque models.

Each model's inputs and labels are listed in `config/<model>/input_label_map.yaml`. The pipeline is `data_factory.py` → `normalization.py` → `trainer.py` / `validator.py`, assembled per architecture by `training_manager.PipelineFactory(ModelArchitecture.X)`.

## Models

### DAIML: Neural-Fly baseline (`model.py`, `config/pure_diaml_net*`)

DAIML (Domain Adversarially Invariant Meta-Learning) is Neural-Fly's method [1]. A φ-net learns a basis shared by all wind conditions, $d = \phi(x)^\top a$, with one coefficient vector $a$ per condition.

- **Training:** the per-condition $a$ is solved by least squares inside each batch, and an adversarial h-net discourages φ from encoding the condition itself.
- **Deployment:** $a$ is adapted online by the composite adaptation law (see [drone](../drone/README.md)).
- **Torque variants:**
  - v1 (`DAIML_FORCE_TORQUE`): one φ-net trained on force + torque labels.
  - v2 (`DAIML_TORQUE`): a separate torque φ-net with $\dot\Omega$ as an extra input.

### Windowed GRU predictor + adaptive residual (`sequence_model.py`, `config/sequence_net*`)

This model has no learned basis: the GRU predicts the disturbance directly, and the online part uses a constant basis ($\phi = 1$). It was our first proposal; it fits in-domain data best but does not generalize to out-of-domain wind, which led to WIBA, Wind-magnitude-Invariant Bilinear Adaptation (see [lessons learned](lessons_learned.md)).

The disturbance at time $k$ depends on the recent history of the flow around the rotors, not just the current state. A GRU (2 layers, 128 hidden units) reads a window of the last 10 frames (0.1 s). Each frame holds the attitude, the velocity, the body rate, the four rotor speeds and the local wind at each rotor. From this the GRU predicts the disturbance, $\hat d_{net} = g_\theta(x_{k-9:k})$.

At deployment, the network prediction is the feed-forward term. An adaptive estimator with a constant basis ($\phi = 1$, per axis) then fits the remaining residual online:

$$
\hat d = g_\theta(x_{k-9:k}) + \hat a_k, \qquad \hat a_k \leftarrow \text{composite adaptation on } y - g_\theta .
$$

`model_type` in `config/sequence_net/model_config.yaml` switches the architecture between `gru`, `res_gru`, `resmlp` and `tcn`. `SEQUENCE_NET_FORCE_TORQUE` trains the same network with force + torque labels.

### Our proposal, WIBA: Wind-magnitude-Invariant Bilinear Adaptation (`wiba_model.py`, `wiba_trainer.py`)

**WIBA uses a pure MLP basis network: no GRU, TCN or other recurrent/convolutional layer.** The time history enters only as a flattened window of input frames. (The windowed GRU above is a separate, earlier model.) See [lessons_learned.md](lessons_learned.md) for why we moved from the GRU to this design.

A feed-forward network that sees the wind speed must extrapolate when it meets a wind stronger than any in training. WIBA keeps the wind magnitude out of the deployed network entirely:

$$
d = [\,\phi(x_{k-9:k});\ 1\,]^\top a, \qquad a \in \mathbb{R}^{(K+1)\times n_{out}} .
$$

- **$\phi$ (WIBANet, deployed):** a pure MLP with residual feed-forward blocks (not a GRU) over the flattened 10-frame window. Each frame holds 29 magnitude-free features:
  - attitude quaternion (4), velocity (3), body rate (3) and the four rotor speeds (4);
  - each rotor's induced velocity (4 × 3);
  - the body-frame *direction* of the relative airspeed (3), without its magnitude.
- **$a$ (bilinear coefficients):** during training a hypernetwork (`CoefficientNet`) maps the wind magnitude to $a$. This forces $\phi$ to become a wind-invariant basis. The hypernetwork is then discarded.
- **Online:** $a$ is recovered by recursive least squares with a forgetting factor (0.98) on the measured disturbance. Each tick the estimator *predicts* with the current $a$, then adapts on the measurement.

Torque variants:
- v1 (`python -m learning.wiba_trainer shared`): one basis for force and torque, $n_{out} = 6$.
- v2 (`... torque`): a separate torque basis with $\dot\Omega$ and the previous torque as inputs.

### BEMT-infused networks (`config/bemt_*`)

These networks predict the residual left after the BEMT rotor model (SimpleNet, per-rotor RotorNet). They are used by the `BEMT` estimator choice.

## Lessons learned

[lessons_learned.md](lessons_learned.md) collects what we found while choosing the network: why a plain MLP cannot fit the data, why a time window (GRU, TCN) fits it well, why the GRU fails at out-of-domain wind, and why the wind magnitude has to move into online-estimated coefficients.

## Results

`drone/estimator_replay.py` replays every deployed estimator on a logged flight. Its figures and the caveats on reading them are in the [drone README](../drone/README.md#offline-estimator-comparison-estimator_replaypy). Closed-loop tracking is in the [root README](../README.md).

## User guides
- `trainer_user_guide_wo_bemt_diaml.ipynb`: DAIML training.
- `trainer_user_guide_sequence.ipynb`: GRU / sequence models.
- `trainer_user_guide_fitting.ipynb`: BEMT-infused networks.
- `training_paper_result.ipynb`: paper figures.
- `bemt_model/vi_learning_users_guide.ipynb`: learning the inflow with a differentiable BEMT.
- `bemt_traditional_fit/*_users_guide.ipynb`: parameter fitting.

## References
[1] M. O'Connell et al., "Neural-Fly enables rapid learning for agile flight in strong winds," Science Robotics 7(66), eabm6597, 2022. Code: https://github.com/aerorobotics/neural-fly
