# drone: controller, disturbance estimators, vehicle model

This module holds the flight controller, the disturbance estimators that feed it, and the vehicle model the in-house simulator integrates (`dynamics.py`, `rotor.py`, `sensor.py`, `imu_model.py`, `disturbance_model.py`, `parameters.py`, `trajectory.py`).

## Controller (`controller.py`)

`DroneController` is the geometric tracking controller on SE(3) of Lee et al. [1], extended with disturbance compensation for both force and torque.

The position loop computes a desired force in the inertial frame (z up). It compensates gravity, the reference acceleration and the estimated disturbance force $\hat d_f$, which is estimated in the body frame:

$$
f_d = -k_x e_x - k_v e_v + m g\, e_3 + m \ddot x_d - R\, \hat d_f ,
\qquad e_x = x - x_d,\quad e_v = v - v_d .
$$

The collective thrust is $f = f_d \cdot R e_3$. The desired attitude is $R_d = [\, b_{2d}\times b_{3d},\ b_{2d},\ b_{3d} \,]$, where $b_{3d} = f_d/\lVert f_d\rVert$ and the heading comes from the reference $b_{1d}$. The attitude loop works on SO(3):

$$
e_R = \tfrac12 \left(R_d^\top R - R^\top R_d\right)^\vee, \qquad e_\Omega = \Omega - R^\top \omega_d ,
$$

$$
\tau = W(-k_R e_R - k_\Omega e_\Omega) + \Omega \times J\Omega - J\left(\hat\Omega R^\top \omega_d - R^\top \dot\omega_d\right) + \tau_{comp},
\qquad W = \mathrm{diag}(1, 1, 0.2).
$$

- **Torque compensation:** $\tau_{comp}$ is the negated estimate $-\hat d_\tau$, saturated at 3 N m and passed through a first-order low-pass with a 0.3 s time constant. The measured torque uses the *commanded* torque, so the estimate also absorbs motor lag. Feeding it back unfiltered would create positive feedback, and wind moments are slow anyway.
- **Disabling it:** `is_compensating_torque_disturbance = False` zeroes $\tau_{comp}$. Every estimator still runs and logs its torque estimate.
- **Saturation:** the feedback force and the disturbance-force compensation are each norm-saturated at 30 N.
- **Gains:** $k_x, k_v, k_R, k_\Omega$ live in `parameters.Control`.
- **Motor allocation:** the wrench $[f, \tau]$ is mapped to per-rotor thrust by the mixing matrix. Each rotor speed is then found by inverting the BEMT lookup table (see [inflow_model](../inflow_model/README.md)) at that rotor's local wind, so the commanded speed already accounts for the thrust change caused by wind.
- **Estimator selection:** every estimator is stepped and logged each tick (shadow mode). `disturbance_estimator_choice` (`DisturbanceEstimatorChoice`) selects which one closes the loop.

## Measured disturbance

The controller measures the disturbance in the body frame from the rigid-body equations. These measurements are both the estimators' input and the learning labels (see [learning](../learning/README.md)):

$$
y_f = R^\top m\,(\dot v + g e_3) - f, \qquad
y_\tau = J\dot\Omega + \Omega \times J\Omega - \tau_{k-1}.
$$

The torque uses the torque actually applied during the step, which is the previous command $\tau_{k-1}$. `learning/signal_post_processing.py` rebuilds the same torque label from logged flights.

## Disturbance estimators (`disturbance_estimator.py`)

All estimators share one adaptive core, `UnitDisturbance`. Each force or torque axis $i$ is modelled as a linear combination of basis functions, $d_i = \phi(x)^\top a_i$, and the coefficients $a_i$ are adapted online. The core is the composite adaptation law of Neural-Fly [2], discretized as a Kalman filter for numerical stability:

$$
K = P\phi\,(\phi^\top P \phi + R)^{-1}, \qquad
\hat a^{+} = \hat a - \Lambda \hat a\, \Delta t + K\,(y_i - \phi^\top \hat a) + P\phi\, s_i\, \Delta t ,
$$

$$
P^{+} = (I - K\phi^\top) P (I - K\phi^\top)^\top + K R K^\top + Q\,\Delta t .
$$

- **Composite tracking error $s$:** $e_v$ for the force axes and $e_\Omega$ for the torque axes. The torque part is used only while torque compensation is on; otherwise it is 0.
- **Normalization:** labels are normalized with the trained label mean and scale before adaptation.

| Estimator (`DisturbanceEstimatorChoice`) | Basis $\phi$ | Torque |
|---|---|---|
| `BASELINE` (`BaselineDisturbanceEstimator`) | constant, $\phi = 1$: pure adaptive estimation of a constant disturbance | adaptive, $\phi = 1$ |
| `PURE_DAIML` (`DisturbanceEstimator`) | the learned φ-net of Neural-Fly [2] | v1: one φ-net trained on force + torque; v2: a separate torque φ-net; otherwise the force φ-net reused for torque |
| `SEQUENCE` (`SequenceNetDisturbanceEstimator`) | prediction from a windowed GRU (see [learning](../learning/README.md)), plus an adaptive residual with $\phi = 1$ | predicted when the network has torque outputs, otherwise adaptive |
| `WIBA` (`WIBADisturbanceEstimator`), Wind-magnitude-Invariant Bilinear Adaptation | $d = [\phi(x); 1]^\top a$, with $\phi$ the wind-magnitude-free WIBANet and $a$ fitted by recursive least squares (see [learning](../learning/README.md)) | v1: one shared basis; v2: a separate torque basis |
| `BEMT` (`BemtFittedDisturbanceEstimatorV1`) | BEMT prediction plus a network residual, plus an adaptive residual with $\phi = 1$ | BEMT plus adaptive |

The v2 torque models take $\dot\Omega$ and the previous torque as inputs. Those are exactly the terms of $y_\tau$, so the models learn to reconstruct the current measurement rather than predict it. v1 is the default (see `claude/neural_fly/WORKLOG.md` for the study).

## Offline estimator comparison (`estimator_replay.py`)

`estimator_replay` steps every estimator on a logged flight exactly as the controller does, with the tracking error set to 0. It then compares each estimate with the measured force and torque, both passed through the controller's 0.3 s low-pass. The figures below replay a flight from the CFD-based external simulator: the Neural-Fly figure-8 in a wind of (−9, 0, −1) m/s. They are generated by the last cell of `disturbance_estimator_user_guide.ipynb`.

![estimator replay](readme_assets/images/estimator_replay_cfd_wind9.png)

![estimator RMSE](readme_assets/images/estimator_rmse_cfd_wind9.png)

The adaptive estimators (baseline, DAIML, the GRU's residual) update on the current measurement before reporting, so they follow it closely by construction. WIBA predicts from its current coefficients *before* adapting on the measurement, so it is the only purely predictive estimate in this comparison. Closed-loop tracking results are in the [root README](../README.md).

## Lessons learned

[lessons_learned.md](lessons_learned.md): why the disturbance-torque compensation is necessary (with a with/without flight comparison), why it is filtered and saturated, and the open controller issues.

## User guides
- `disturbance_estimator_user_guide.ipynb`: the baseline and φ-net estimators on synthetic inputs, and the replay comparison above.
- `disturbance_model_user_guide.ipynb`, `imu_user_guide.ipynb`: the in-house simulator's disturbance and IMU models (see [simulation](../simulation/README.md)).

## References
[1] T. Lee, M. Leok, N. H. McClamroch, "Geometric tracking control of a quadrotor UAV on SE(3)," IEEE Conference on Decision and Control (CDC), 2010.
[2] M. O'Connell et al., "Neural-Fly enables rapid learning for agile flight in strong winds," Science Robotics 7(66), eabm6597, 2022. Code: https://github.com/aerorobotics/neural-fly
