# drone: controller, disturbance estimators, vehicle model

This module holds the flight controller, the disturbance estimators that feed it, and the vehicle model the in-house simulator integrates (`dynamics.py`, `rotor.py`, `sensor.py`, `imu_model.py`, `disturbance_model.py`, `parameters.py`, `trajectory.py`).

## Controller (`controller.py`)

`DroneController` is the geometric tracking controller on SE(3) of Lee et al. [1], extended with disturbance compensation for both force and torque.

The position loop computes a desired force in the inertial frame (z up). It compensates gravity, the reference acceleration and the estimated disturbance force $\hat d_f$, which is estimated in the body frame. The desired attitude takes its thrust axis from $f_d$ and its heading from the reference $b_{1d}$. The attitude loop works on SO(3).

**Definitions:**

$$
\begin{aligned}
e_x &= x - x_d \\
e_v &= v - v_d \\
b_{3d} &= f_d / \lVert f_d \rVert \\
R_d &= [ b_{2d}\times b_{3d}, b_{2d}, b_{3d} ] \\
e_R &= \tfrac12 \left(R_d^\top R - R^\top R_d\right)^\vee \\
e_\Omega &= \Omega - R^\top \omega_d \\
W &= \mathrm{diag}(1, 1, 0.2)
\end{aligned}
$$

**Control law:**

$$
\begin{aligned}
f_d &= -k_x e_x - k_v e_v + m g e_3 + m \ddot x_d - R \hat d_f \\
f &= f_d \cdot R e_3 \\
\tau &= W(-k_R e_R - k_\Omega e_\Omega) + \Omega \times J\Omega - J\left(\hat\Omega R^\top \omega_d - R^\top \dot\omega_d\right) + \tau_{comp}
\end{aligned}
$$

The law is static, so its discretized form is the same law evaluated on the tick-$k$ measurements and estimates, giving $f_k$ and $\tau_k$. The torque compensation $\tau_{comp}$ is the negated disturbance-torque estimate; see [Torque compensation](#torque-compensation).

- **Saturation:** the feedback force and the disturbance-force compensation are each norm-saturated at 30 N.
- **Gains:** $k_x, k_v, k_R, k_\Omega$ live in `parameters.Control`.
- **Motor allocation:** the wrench $[f, \tau]$ is mapped to per-rotor thrust by the mixing matrix. Each rotor speed is then found by inverting the BEMT lookup table (see [inflow_model](../inflow_model/README.md)) at that rotor's local wind, so the commanded speed already accounts for the thrust change caused by wind.
- **Estimator selection:** every estimator is stepped and logged each tick (shadow mode). `disturbance_estimator_choice` (`DisturbanceEstimatorChoice`) selects which one closes the loop.

## Measured disturbance

The controller measures the disturbance in the body frame from the rigid-body equations. These measurements are both the estimators' input and the learning labels (see [learning](../learning/README.md)):

**Continuous time:**

$$
\begin{aligned}
y_f &= R^\top m (\dot v + g e_3) - f \\
y_\tau &= J\dot\Omega + \Omega \times J\Omega - \tau
\end{aligned}
$$

**Discretized (tick $k$):**

$$
\begin{aligned}
y_{f,k} &= R_k^\top m (\dot v_k + g e_3) - f_{k-1} \\
y_{\tau,k} &= J\dot\Omega_k + \Omega_k \times J\Omega_k - \tau_{k-1}
\end{aligned}
$$

The thrust and torque are those applied during the step that produced the measured $\dot v_k$ and $\dot\Omega_k$, i.e. the previous tick's command. The estimator runs before the controller computes the new command, so the force and the torque terms both lag by one tick. `learning/signal_post_processing.py` rebuilds the same torque label from logged flights.

**Applied wrench (default, `is_measuring_applied_wrench = True`).** The rotors do not deliver the command exactly: they lag it (the CFD simulator's motor is a first-order lag of 0.03 s) and they saturate (a rotor commanded to 0 rad/s, or beyond its range). With the commanded $f_{k-1}, \tau_{k-1}$, that shortfall is counted as disturbance, which the compensation then tries to cancel. The controller therefore subtracts the wrench the rotors apply instead: per rotor, the thrust from the rotor table at the **sensed** rotor speed and that rotor's local wind (the table `step_motor_output` inverts), mixed by the thrust-to-wrench matrix:

$$
[f_k^{\text{app}}, \tau_k^{\text{app}}] = M\, T(\omega_k^{\text{sensed}}, u_k^{\text{local}}), \qquad
y_{f,k} = R_k^\top m (\dot v_k + g e_3) - f_k^{\text{app}}, \qquad
y_{\tau,k} = J\dot\Omega_k + \Omega_k \times J\Omega_k - \tau_k^{\text{app}}
$$

When the rotors follow the command both forms agree (on CFD logs the table at the commanded speeds reproduces the commanded thrust to 0.15 N RMS). The rotor-table error stays in the measurement, as an aerodynamic disturbance relative to the controller's model. The older training sets are labelled with the commanded wrench; in the CFD training flights the two differ little (z-force std 7.9 vs 6.0 N in the worst condition). The Flare Live 3 sets (`data/training/wind_free_space_training_cfd_fl3_aligned_bemt` / `_no_bemt`) are relabelled offline with this applied-wrench measurement, i.e. the same `get_sensed_disturbance` call on each logged snapshot.

**Where the physics (BEMT inflow model) enters.** The inflow model is the rotor table $T$ (`p600_single_rotor_after_bemt_fit`, from the fitted BEMT). It is evaluated at the rotor's relative wind $u^\text{local} - v^\text{rotor}$, where $u^\text{local}$ is the background wind at the rotor: the steady wind field without the drone, or the free stream without a wall. It is not the live CFD flow. `is_using_inflow_model` switches it in two places, and both use the same table:

| where | with BEMT (`is_using_inflow_model = True`) | without BEMT |
|---|---|---|
| label / measurement (`get_applied_wrench`) | $f^\text{app}$ from $T$ at the rotor's relative wind | $T$ at zero relative wind (hover table) |
| rotor-speed allocation (`step_motor_output`) | thrust → speed inverted at the rotor's relative wind | inverted at zero relative wind |

- **Label difference:** the two labels differ by the inflow thrust change, $y^\text{no BEMT} - y^\text{BEMT} = M\,[T(\omega, u^\text{local} - v^\text{rotor}) - T(\omega, 0)]_z$. Only the body-z thrust of each rotor enters $f^\text{app}$. The BEMT term therefore moves only the body-z force (and the small torque from the thrust mix); the in-plane rotor (H) forces stay in the label of both variants.
- **Size of the term:** on the FL3 training flights the body-z force difference averages −7.7 N in (−3, 0, −5) m/s and +2.7 N in (0, 0, 5) m/s. Within a flight its standard deviation is 0.7–3.5 N, including 1.5 N in still air, where it comes from the drone's own velocity.
- **What the learned models see:** the label. The DAIML inputs (state, body thrust and rotor speeds) are the same with and without BEMT. WIBA's input features additionally use the local wind: the rotor induced velocity (sensed − local + rotor velocity) and the relative-wind direction.

## Disturbance estimators (`disturbance_estimator.py`)

All estimators share one adaptive core, `UnitDisturbance`. Each force or torque axis $i$ is modelled as a linear combination of basis functions, $d_i = \phi(x)^\top a_i$, and the coefficients $a_i$ are adapted online. The core is the composite adaptation law of Neural-Fly [2].

`AdaptiveBasisDisturbanceEstimator` holds the six per-axis `UnitDisturbance`s and steps them with a basis its subclass supplies, so `DaimlDisturbanceEstimator` (φ-net), `WIBADisturbanceEstimator` ($[\phi; 1]$) and `BaselineDisturbanceEstimator` ($\phi = 1$) run the same observer and differ only in the basis.

**Continuous time** (Neural-Fly [2], eqs. 8–9):

$$
\begin{aligned}
\dot{\hat a} &= -\Lambda \hat a - P\phi R^{-1}(\phi^\top \hat a - y_i) + P\phi s_i \\
\dot P &= -2\Lambda P + Q - P\phi R^{-1}\phi^\top P
\end{aligned}
$$

**Discretized (tick $k$):** a forward-Euler step of the law above was numerically unstable, so the implementation uses a discrete Kalman filter update (Joseph form for $P$):

$$
\begin{aligned}
K_k &= P_k\phi_k (\phi_k^\top P_k \phi_k + R)^{-1} \\
\hat a_{k+1} &= \hat a_k - \Lambda \hat a_k \Delta t + K_k (y_{i,k} - \phi_k^\top \hat a_k) + P_k\phi_k s_{i,k} \Delta t \\
P_{k+1} &= (I - K_k\phi_k^\top) P_k (I - K_k\phi_k^\top)^\top + K_k R K_k^\top + Q \Delta t
\end{aligned}
$$

- **Composite tracking error $s$:** $R^\top e_v$ for the force axes (the velocity error rotated into the body frame, where the force is estimated) and $e_\Omega$ for the torque axes. The torque part is used only while torque compensation is on; otherwise it is 0.
- **Normalization:** labels are normalized with the trained label mean and scale before adaptation.

#### Output-space observer (equal adaptive gains across bases)

With the default $P_0 = Q = I$ per coefficient, what acts on the estimate $d = \phi^\top a$ is the output-space part: the prior variance $g = \phi^\top P \phi$, the Kalman fraction $g/(g+R)$ and the tracking-error gain $g/\text{scale}$. These grow with $|\phi|^2$, with the basis dimension and with the basis correlations, all arbitrary products of training. In CFD flights the 17-entry WIBA basis ran 2.5–3× the adaptive gain of DAIML's 4-entry basis. Tracking error falls steadily with gain, so the comparison measured the gain, not the basis.

`use_output_space_observer(p_out, q_out)` makes the gain a setting:

1. Whiten the basis on its training data: $\phi_w = W\phi$ with $E_\text{train}[\phi_w\phi_w^\top] = I_r$. Directions with no signal in training get zero rows (`basis_whitening`).
2. Set $P_0 = (p_\text{out}/r)\,I$ and $Q = (q_\text{out}/r)\,I$, so $E_\text{train}[\phi_w^\top P_0\phi_w] = p_\text{out}$ for every basis.

The law, $R$, $\Lambda$ and the label normalization stay as they are, and $\phi^\top a$ covers the same functions (a linear change of basis). $W$ comes from `learning/basis_whitening.py` and is saved as `learning/model/<model>_whitening.npz`. The realized gain of $f_x$ is recorded every step in `realized_gain`, so equal gains are checked in flight and not only in expectation. With DAIML (4 entries) and the 4-entry WIBA, the same $p_\text{out}$ gives the same realized gain, about 27 N/(m/s)·s at $p_\text{out} = q_\text{out} = 300$ in CFD free space. Off by default: $P_0 = Q = I$, as before.

| Estimator (`DisturbanceEstimatorChoice`) | Basis $\phi$ | Torque |
|---|---|---|
| `BASELINE` (`BaselineDisturbanceEstimator`) | constant, $\phi = 1$: pure adaptive estimation of a constant disturbance | adaptive, $\phi = 1$ |
| `PURE_DAIML` (`DaimlDisturbanceEstimator`) | the learned φ-net of Neural-Fly [2] | v1: one φ-net trained on force + torque; v2: a separate torque φ-net; otherwise the force φ-net reused for torque |
| `SEQUENCE` (`SequenceNetDisturbanceEstimator`) | prediction from a windowed GRU (see [learning](../learning/README.md)), plus an adaptive residual with $\phi = 1$ | predicted when the network has torque outputs, otherwise adaptive |
| `WIBA` (`WIBADisturbanceEstimator`), Wind-magnitude-Invariant Bilinear Adaptation | $d = [\phi(x); 1]^\top a$, with $\phi$ the wind-magnitude-free WIBANet (see [learning](../learning/README.md)). `law="daiml"` (default): $a$ adapted by the law above, labels normalized with the checkpoint's training-label mean and std. `law="wiba"`: WIBA's own fit, recursive least squares from the prior $a_0$ (or its Kalman form with `noise`) | v1: one shared basis; v2: a separate torque basis |
| `BEMT` (`SimpleNetDisturbanceEstimator`) | BEMT prediction plus a network residual, plus an adaptive residual with $\phi = 1$ | BEMT plus adaptive |

v1 is the default. A v2 torque model takes the same inputs as the force model, never $\dot\Omega$ or the previous torque: those are exactly the terms of $y_\tau$, so a model given them reconstructs the current measurement instead of predicting it. The first v2 models did and were removed (see `claude/neural_fly/WORKLOG.md`).

### Torque compensation

The torque path mirrors the force path. The selected estimator's torque estimate reaches the attitude loop directly, with no extra filter:

$$
\tau_{comp} = -\hat d_\tau
$$

- **Saturation:** $\tau_{comp}$ is norm-saturated at 5 N m (3 N m until 2026-12-20: in CFD wind of (−9, 0, −1) m/s the pitch moment averages −2.6 N m and exceeds 3 N m 18% of the time, so the old cap clamped the compensation in 21–29% of steps).
- **Bandwidth and stability:** these come from the estimator itself, i.e. its $R$, $Q$, $\Lambda$ and the composite tracking error $e_\Omega$, the same way as for the force. An earlier version added a 0.3 s first-order low-pass here; it was removed because it bypassed that design. The torque axes still use the force axes' $R$ and $Q$, so their tuning in torque units is open.
- **Disabling it:** `is_compensating_torque_disturbance = False` zeroes $\tau_{comp}$. Every estimator still runs and logs its torque estimate.

## Offline estimator comparison (`estimator_replay.py`)

`estimator_replay` steps every estimator on a logged flight exactly as the controller does, with the tracking error set to 0. It then compares each estimate with the measured force and torque, both passed through a 0.3 s first-order low-pass (an evaluation band; it was chosen to match the controller's former torque-compensation filter). The figures below replay a flight from the CFD-based external simulator: the Neural-Fly figure-8 in a wind of (−9, 0, −1) m/s. They are generated by the last cell of `disturbance_estimator_user_guide.ipynb`.

![estimator replay](readme_assets/images/estimator_replay_cfd_wind9.png)

![estimator RMSE](readme_assets/images/estimator_rmse_cfd_wind9.png)

The adaptive estimators (baseline, DAIML, the GRU's residual) update on the current measurement before reporting, so they follow it closely by construction. WIBA predicts from its current coefficients *before* adapting on the measurement, so it is the only purely predictive estimate in this comparison. Closed-loop tracking results are in the [root README](../README.md).

## Lessons learned

[lessons_learned.md](lessons_learned.md): why the disturbance-torque compensation is necessary (with a with/without flight comparison), why it is saturated, why the former low-pass was removed, and the open controller issues.

## User guides
- `disturbance_estimator_user_guide.ipynb`: the baseline and φ-net estimators on synthetic inputs, and the replay comparison above.
- `disturbance_model_user_guide.ipynb`, `imu_user_guide.ipynb`: the in-house simulator's disturbance and IMU models (see [simulation](../simulation/README.md)).

## References
[1] T. Lee, M. Leok, N. H. McClamroch, "Geometric tracking control of a quadrotor UAV on SE(3)," IEEE Conference on Decision and Control (CDC), 2010.
[2] M. O'Connell et al., "Neural-Fly enables rapid learning for agile flight in strong winds," Science Robotics 7(66), eabm6597, 2022. Code: https://github.com/aerorobotics/neural-fly
