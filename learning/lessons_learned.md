# Lessons learned: choosing the disturbance network

This note collects what we found while choosing a network to predict the aerodynamic disturbance, and why the final design is WIBA (Wind-magnitude-Invariant Bilinear Adaptation; see [README](README.md)).

All numbers are disturbance-force RMSE in N, from the exploration logged in `claude/learning/WORKLOG.md` (the step names below point into it). Two evaluation settings recur:

- **In-domain:** a random validation split pooled over the 10 CFD wind conditions of `wind_free_space_training_cfd_our_proposal`. Zero prediction scores 6.42 N.
- **Out-of-domain (OOD):** held-out flights at a wind outside the training grid, whose x-component spans 0 to −3 m/s. The test winds are (−7, 0, −1) m/s (`test.csv`) and (−9, 0, −1) m/s (an external-simulator run).

## 1. A plain MLP on the current state cannot fit the data well

The first "our proposal" model, `SimpleNet`, mapped the current state to the disturbance residual with a plain MLP. It could not fit even its own training data. Larger plain MLPs, and an encoder with a linear readout (a static Koopman-style model), stayed close to it:

| Model (single frame) | Train RMSE | Validation RMSE |
|---|---|---|
| `SimpleNet` (shared 64→32 backbone, per-axis heads) | 1.29 | 1.35 |
| Koopman-style encoder + linear readout | 1.18 | 1.27 |
| MLP 128×3 | 0.95 | 1.14 |
| Residual MLP (LayerNorm, SiLU), 128×3 | 0.77 | 1.00 |

The problem is ill-posed for a single frame: the same state can carry different disturbances depending on how the flow around the rotors has developed, so no function of the current frame fits it all. Two further traps made the plain MLP worse:

- **Feature scaling:** the original normalization pipeline gave every feature one global scale, so rotor speed (~333 rad/s) crushed velocity and attitude toward zero. Per-feature standardization was the largest single fix (Step 2).
- **Unnormalized residual connections:** a residual MLP without LayerNorm on a single frame scored 6.91 on the test set, worse than predicting zero (Step 3b). Residual connections need normalization to be robust.

## 2. A time window gives the network enough to fit: GRU and TCN work well

Feeding the last 10 frames (0.1 s) instead of the current one gives the network the recent flow history. This makes the training data much easier to fit, and sequence models that share weights across time use it best (Step 1, "Temporal sequence models"):

| Model | Train RMSE | Validation RMSE |
|---|---|---|
| Residual MLP, single frame | 0.77 | 1.00 |
| Residual MLP, 10-frame window (flattened) | 0.63 | 0.86 |
| TCN over the window | – | 0.91 |
| **GRU over the window (2×128)** | – | **0.82** |
| GRU, 5-seed ensemble | – | 0.79 |

Overall the in-domain error dropped from 1.35 to 0.79 (−41%), about a third below the DAIML adaptive reference (~1.2).

The window also matters most on a held-out test set: winds z = ±5 m/s flown 0.5 m from a wall, against training at 100 m (Step 3). There the 10-frame window scores 3.7–4.0 against 5.1–6.9 for a single frame, for every architecture. In-domain validation ranks models poorly here: a GRU with residual connections between layers was best in-domain (0.51) and worst on the test set (5.23).

On that test set a 3-layer GRU without LayerNorm overfits (5.28). LayerNorm brings it to 3.94 and input-noise augmentation to ~3.5, while a TCN gets ~3.8 with no tuning because its convolutions regularize it (Step 3b–3d).

## 3. The GRU does not generalize to out-of-domain wind

The same GRU, fed the wind at each rotor as an input, fails when the wind leaves the training range (Step 4):

| Wind (−7, 0, −1) m/s | RMSE overall | z |
|---|---|---|
| Deployed GRU | 3.71 | 5.31 |
| GRU retrained, 3-seed ensemble | 3.00 | ~4.0 |
| Zero prediction | 4.91 | 7.76 |
| GRU, in-domain (for reference) | ~1.1 | – |

At (−9, 0, −1) m/s the GRU scores 3.0–3.7. The diagnosis:

- **The state inputs are in-domain.** Only the wind input is out of range; the drone itself flies normally.
- **The wind response saturates.** Sweeping the wind input shows a slope inside the training grid (+0.43 N per m/s in x) that goes flat outside it. At x = −7 the GRU holds the boundary value instead of continuing the trend.
- **The prediction collapses to the mean.** The predicted z-disturbance has a standard deviation of 1.87 N against 6.12 N in the data.

Nothing on the input side fixed this. We tried sensed instead of local wind, wind noise augmentation, wind dropout, a wind-affine output, the body-relative airspeed and a per-rotor structure. All left the OOD error near 3, and several made it worse. A feed-forward network has no reason to extrapolate a trend it never saw, and part of the OOD effect (flow separation at high wind) is not observable in the inputs at all.

## 4. Isolate the wind magnitude: the network builds a basis, online estimation carries the wind

The fix is DAIML's structure (Neural-Fly), applied to our inputs: the network provides basis functions of the state, $d = [\phi(x); 1]^\top a$. All wind dependence goes into the coefficients $a$, which are estimated online from the measured disturbance. Then the deployed network never has to extrapolate (Step 4, "Neural-Fly-GRU", and Steps 6–7):

| Method (OOD) | Wind (−7, 0, −1) | Wind (−9, 0, −1) |
|---|---|---|
| GRU with wind input (feed-forward) | 3.00–3.71 | 3.0–3.7 |
| State-only GRU basis + online least squares | 1.68 (oracle $a$: 1.63) | – |
| Adaptive estimator (constant basis + residual) | – | 1.26 |
| **WIBA: magnitude-free basis + online least squares** | – | **1.11** (oracle $a$: 1.10) |

- **Inputs without the magnitude:** WIBA's basis inputs keep the in-domain information and drop only the wind magnitude. These are the induced velocity at each rotor and the *direction* of the relative airspeed (Step 6).
- **Training-only hypernetwork:** a network maps the wind magnitude to $a$ during training, which forces $\phi$ to become wind-invariant. Evaluated at the unseen wind, that network scores 7.65. This confirms that no network should be evaluated at the OOD wind, so the hypernetwork is discarded and $a$ is fitted online.
- **The basis transfers:** online fitting (1.11) matches the best constant $a$ for the whole run (1.10).
- **Network choice:** WIBA's basis is a residual MLP over the flattened 10-frame window, not a GRU. Once the wind is out of the basis, the window carries the history, and in-domain the two architectures tie within noise (Lesson 2).

## 5. A GRU basis inside WIBA does not help out of domain

Lesson 3 was about a GRU *with the wind as an input*. The explicit ablation puts a GRU in place of the MLP *as the WIBA basis*. Everything else is identical: inputs, window, normalization, force + torque labels, hypernetwork training, online RLS, and a matched size (0.478 M vs 0.475 M parameters). We trained 5 seeds of each and scored the streaming RLS estimate (`learning/wiba_basis_comparison.py`; numbers in `claude/neural_fly/WORKLOG.md`, Step 5):

| Force RMSE [N], mean of 5 seeds | MLP basis | GRU basis |
|---|---|---|
| In-domain hold-out (last 15 % of each training flight) | 1.39 | 1.36 |
| Near a wall, z = ±5 m/s | 1.65 | 1.57 |
| OOD wind (−7, 0, −1) | **1.16** | 1.25 |
| OOD wind (−9, 0, −1), 5 runs | **1.68** | 1.77 |

- **Same pattern as Lessons 2–3, much weaker:** the GRU is slightly better in-domain and slightly worse out of domain. Isolating the wind magnitude removes most of the GRU's OOD weakness (1.77 N here vs 3.0–3.7 N as a direct predictor), but the simpler basis still transfers a little better.
- **Torque:** the GRU is 10–25 % better in the 0.3 s band in-domain and near the wall, but the absolute gain is ≤ 0.015 N m.
- **Online load:** the GRU does not reduce it. Both bases need the same forgetting factor; neither works well without adaptation.
- **Cost:** ~5× the training time and 3.6× the inference time per tick.

So the MLP stays the default, and `basis: gru` remains available as an option.

## Cautions

- **The forgetting factor dominates open-loop OOD error.** Changing the forgetting factor of the online fit from 0.995 to 0.95 moved the OOD error by ~0.9 N. All basis-architecture changes together moved it by ~0.1 N (Step 5).
- **A random basis can do as well as a learned one.** A random projection of the inputs with online least squares scored 1.53, against DAIML's learned basis at 1.50. DAIML's adversarial term changed the result by only 0.016 N (Step 5).

  So the value of a good basis is not mainly lower open-loop error. It lets the online estimator adapt more slowly, and therefore more stably, for the same accuracy; that is what matters in closed loop. In the CFD simulator, WIBA and DAIML both settle to 0.15 m position RMSE on the Neural-Fly figure-8 (see the root README).
- **The OOD results come from single runs.** Each wind uses one flight of 600–1200 frames, so treat differences under ~0.3 N as noise.
- **The WIBA RLS diverges after ~17 s of streaming (open issue, fix proposed).** The update `P = (P − g φᵀP)/λ` never removes the round-off antisymmetric part of P, and the division by λ amplifies it by λ⁻ᵏ. Near k ≈ ln(10¹⁶)/(−ln λ) (≈ 18 s at λ = 0.98, 7 s at 0.95) P turns indefinite and the estimate explodes. This happens for both bases, on every 20 s training flight and in every in-house closed-loop run. The CFD flights so far were ≤ 12 s, which is why it never showed. Re-symmetrizing P each step removes it (see `claude/neural_fly/WORKLOG.md`, Step 5).
- **Torque labels:** predictive inputs only. Giving a torque model $\dot\Omega$ and the previous torque command (every term of the measured torque) lets it reconstruct the measurement instead of predicting it (see `claude/neural_fly/WORKLOG.md`, Step 1).
