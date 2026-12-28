## Introduction

```mermaid
flowchart LR
    sim["simulation/ (in-house, BEMT)<br/>external_sim/ (CFD)"] -->|flight logs| csv["data/training/&lt;subfolder&gt;/*.csv"]
    csv --> spp["signal_post_processing.py<br/>derived + torque columns"]

    subgraph adapter_path ["Adapter pipeline (training_manager.PipelineFactory)"]
        direction TB
        df["data_factory.py<br/>(inputs/labels from config/&lt;model&gt;/input_label_map.yaml)"] --> norm["normalization.py"]
        norm --> tr["trainer.py"]
        norm --> va["validator.py"]
        wt["wiba_trainer.py (WIBA, WIBA_FORCE)<br/>own features + split; φ-net + throw-away a-net"]
    end

    spp -->|"DAIML, sequence net,<br/>SimpleNet, RotorNet"| df
    spp -->|WIBA| wt
    tr --> pth["learning/model/*.pth"]
    wt -->|"φ-net + a0 only"| pth

    pth --> est["drone/disturbance_estimator.py<br/>(+ wiba_model.WIBAEstimator)"]
    est -->|"online adaptation of a"| ctrl["drone/controller.py"]
    est --> replay["drone/estimator_replay.py<br/>(offline comparison)"]
```

The learning module turns logged flights into disturbance models that the controller's estimators deploy (see [drone](../drone/README.md)). Its other part, the BEMT parameter fitting, is described in [bemt_traditional_fit](bemt_traditional_fit/README.md).

## Data and labels

Flights are logged by the simulators (`simulation/`, `external_sim/`) into `data/training/<subfolder>/*.csv`. `signal_post_processing.py` adds the derived columns. All quantities are in the body frame, matching what the controller measures online:

| Label | Definition |
|---|---|
| disturbance force | `f_disturb_sensed_raw`, $y_f = R^\top m(\dot v + g e_3) - f$ |
| disturbance torque | `torque_disturb_sensed_raw`, $y_\tau = J\dot\Omega + \Omega\times J\Omega - \tau$ (body-frame $\dot\Omega$; $\tau$, like $f$ in the force label, is the command applied during the step, i.e. the previous tick's command) |

In these definitions $f$ and $\tau$ are the commanded wrench. The Flare Live 3 sets (`..._fl3_aligned_bemt` / `_no_bemt`) use the applied rotor wrench instead. The `_bemt` / `_no_bemt` suffix says whether that wrench comes from the rotor table with or without the inflow (BEMT) model. See "Where the physics (BEMT inflow model) enters" in the [drone README](../drone/README.md#measured-disturbance).

The torque columns are written by `python -m learning.signal_post_processing --torque-only <subfolders>`. The same command also writes `omega_dot_body` and `torque_ctrl_input_prev`, the terms the torque label is built from. They are not model inputs (see below).

Each model's inputs and labels are listed in `config/<model>/input_label_map.yaml`. The pipeline is `data_factory.py` → `normalization.py` → `trainer.py` / `validator.py`, assembled per architecture by `training_manager.PipelineFactory(ModelArchitecture.X)`.

## Models

### DAIML: Neural-Fly baseline (`model.py`, `config/pure_diaml_net*`)

DAIML (Domain Adversarially Invariant Meta-Learning) is Neural-Fly's method [1]. A φ-net learns a basis shared by all wind conditions, $d = \phi(x)^\top a$, with one coefficient vector $a$ per condition.

- **Training:** the per-condition $a$ is solved by least squares inside each batch, and an adversarial h-net discourages φ from encoding the condition itself.
- **Deployment:** $a$ is adapted online by the composite adaptation law (see [drone](../drone/README.md)).
- **Torque variants:**
  - v1 (`DAIML_FORCE_TORQUE`): one φ-net trained on force + torque labels.
  - v2 (`DAIML_TORQUE`): a separate torque φ-net with the same inputs as the force φ-net.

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

#### Why WIBA: leave only the wind magnitude to online estimation

A network that sees the wind speed must extrapolate when it meets a wind stronger than any in training, and the wind magnitude is exactly the quantity most likely to be out of domain in flight. WIBA therefore keeps the wind magnitude, and only the magnitude, out of the deployed network:

- **Not the whole wind.** The wind *direction*, the vehicle state and the rotor flow stay inside the learned basis $\phi$ (as magnitude-free features). Only the magnitude-dependent part is left to the online coefficients.
- **Why only the magnitude:** every quantity estimated online adds uncertainty. It needs excitation to converge, it lags during transients, and it can drift. Leaving the whole wind to online estimation would push all of that risk onto the adaptive part. Leaving only the one degree of freedom that is likely to be out of domain keeps the online load as small as possible, while the rest is learned offline where data is plentiful.

The model is bilinear in the basis and the coefficients:

$$
d = [\phi(x_{k-9:k}); 1]^\top a, \qquad a \in \mathbb{R}^{(K+1)\times n_{out}}
$$

$K = 3$ learned functions by default, so $\phi$ has 4 entries, as many as DAIML's (3 learned + bias). Trained with $K = 16$, the 17-entry basis flew no better in CFD at the same adaptive gain, and under the per-coefficient observer it ran 2.5–3× DAIML's adaptive gain ([drone README: output-space observer](../drone/README.md)).

#### Training: a throw-away wind network instead of condition classification

```mermaid
flowchart LR
    subgraph train ["1 · Training (wiba_trainer.py)"]
        direction LR
        x["window x_{k-9:k}<br/>magnitude-free features"] --> phi["φ-net (WIBANet, pure MLP)"]
        w["wind magnitude ‖w‖<br/>(per sample)"] --> anet["a-net (CoefficientNet)"]
        phi -->|"φ(x)"| bil(("[φ; 1]ᵀ a"))
        anet -->|"a(‖w‖)"| bil
        bil --> loss["MSE vs. measured<br/>force / torque"]
    end

    subgraph drop ["2 · Drop the a-net"]
        direction LR
        ckpt["checkpoint saves φ-net,<br/>normalization, a0 prior<br/>a-net discarded ✗"]
    end

    subgraph deploy ["3 · Deployment (WIBAEstimator)"]
        direction LR
        x2["window x_{k-9:k}"] --> phi2["frozen φ-net"]
        phi2 --> bil2(("[φ; 1]ᵀ â"))
        rls["DAIML's adaptation law<br/>(per axis, a(0) = 0)"] -->|"â"| bil2
        bil2 --> d["d̂ → controller"]
        meas["measured disturbance"] --> rls
    end

    train --> drop --> deploy
```

The a-net only exists to shape φ during training. Once training ends it is dropped, and the wind magnitude it consumed is replaced by the online estimate â.

- **WIBA:** a hypernetwork (`CoefficientNet`) maps the relative wind speed $|R^\top(w - v)|$ of *each sample* to the coefficients $a$, and is trained jointly with $\phi$. Because $a$ can depend on nothing but the magnitude, $\phi$ is forced to explain everything else and becomes a wind-invariant basis. After training, the wind network is **thrown away**: only $\phi$ (plus a prior $a_0$) is deployed.
- **DAIML (for contrast):** each training dataset is one discrete wind condition with its own least-squares $a$. A discriminator $h$ is trained with a cross-entropy loss to classify the condition ID from $\phi$, and $\phi$ is trained adversarially against it. Wind enters training only as a discrete class label.
- **What this buys:**
  - WIBA treats wind as a continuous variable. The magnitude is read per sample, so it may vary within a single dataset (gusts, wall effects), and nothing needs to be binned or labelled as a condition.
  - Datasets with different or time-varying winds can be mixed freely.
  - The coefficients are a smooth function of the magnitude, rather than one independent fit per condition.
- **Caveat:** online, the adaptation fits the full coefficient matrix $a$ and does not restrict it to the one-parameter family the hypernetwork produced in training. The "magnitude only" structure is learned into $\phi$, not enforced in flight.

- **$\phi$ (WIBANet, deployed):** a pure MLP with residual feed-forward blocks (not a GRU) over the flattened 10-frame window. Each frame holds 21 magnitude-free features, all in the body frame:
  - attitude quaternion (4), body-frame velocity $R^\top v$ (3), body rate (3) and the four rotor speeds (4);
  - each rotor's induced velocity along the body z axis (4);
  - the *direction* of the relative wind the body feels, $R^\top(w - v)/|R^\top(w - v)|$ (3), without its magnitude.
- **Training labels:** body-frame disturbance force and torque. The hypernetwork input $|R^\top(w - v)|$ varies with the flight speed within each wind condition.
- **$a$ (bilinear coefficients):** produced by the throw-away hypernetwork in training (see above).
- **Online** (`drone.disturbance_estimator.WIBADisturbanceEstimator`): by default (`law="daiml"`) $a$ is adapted by DAIML's observer, unchanged: per axis, from $a = 0$, on the label normalized with the checkpoint's training-label mean and std, with the composite tracking-error term. Only the basis differs from DAIML. `law="wiba"` keeps WIBA's own fit: recursive least squares with a forgetting factor (0.98) from the prior $a_0$, or its Kalman form; each tick it *predicts* with the current $a$, then adapts on the measurement.

Training runs through the same pipeline as the other models, `training_manager.PipelineFactory(ModelArchitecture.WIBA)` (force + torque, the deployed v1) or `WIBA_FORCE`, with the adapters in `pipeline_adapters/wiba_adapters.py` and seeds, epochs, basis and hold-out in `config/wiba/trainer_config.yaml`. The parts live in `wiba_trainer.py`: `WibaDataFactory` (its own 21 features, window and split, not `input_label_map.yaml`), `WibaNetFactory`, `WibaTrainer`, `WibaEvaluator` (in-run validation; `test_model` = per-flight least-squares $a$, as `DaimlEvaluator`) and the checkpoint. `wiba_trainer.train_and_save` composes the same parts and gives the same checkpoint. The nets are built and trained in float32 inside the module; importing it no longer changes torch's global default dtype (which the DAIML pipeline sets to double).

Torque variants:
- v1 (`python -m learning.wiba_trainer shared`): one basis for force and torque, $n_{out} = 6$.
- v2 (`... torque`): a separate torque basis on the same 21 features.

No torque model takes $\dot\Omega$ or the previous torque as an input. Together with $\Omega$ they are every term of $y_\tau$, so a model given them reconstructs the current measurement instead of predicting the disturbance. The first v2 models did, and were removed for that reason (`claude/neural_fly/WORKLOG.md`).

MLP vs GRU basis (ablation): `--basis gru` (`WIBANet(basis="gru")`) swaps the ResMLP for a 2 × 220 GRU over the same window, at the same size (0.456 M vs 0.455 M parameters). Everything else stays the same. `python -m learning.wiba_basis_comparison train|evaluate|plot` trains both bases on 5 seeds with a block hold-out and compares their streaming force and torque errors.

The GRU is slightly better in-domain and near a wall. It is slightly worse at out-of-domain wind: force 1.25 vs 1.16 N at x = −7 m/s, and 1.77 vs 1.68 N at x = −9 m/s. It also costs 3.6× the inference time, so the MLP stays the default. See [lessons learned §5](lessons_learned.md#5-a-gru-basis-inside-wiba-does-not-help-out-of-domain).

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
