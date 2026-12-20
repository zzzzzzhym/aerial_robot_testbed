"""Offline replay of the disturbance estimators on a logged flight (simulation dump or training CSV).

Each estimator is stepped exactly as DroneController.step_disturbance_estimator does, on the logged
signals, and its force/torque estimate is compared with the measured (sensed) disturbance:
  - force  : f_disturb_sensed_raw (body frame, logged by the controller)
  - torque : the body-frame torque label J*omega_dot + omega x J*omega - torque_cmd[k-1]
             (learning.signal_post_processing.compute_disturbance_torque_columns)
The composite tracking error is set to 0 (it cannot be reproduced offline), so the replay measures the
estimators' prediction quality, not the closed loop.

Accuracy is reported in a slow evaluation band: both estimate and measurement are passed through a
first-order 0.3 s low-pass before the RMSE (it matches the controller's former torque-compensation filter,
which has been removed; the controller now applies the raw estimate).

    log = estimator_replay.load_log("data/runs/20261122_174928.csv")
    results = estimator_replay.replay_all(log)
    estimator_replay.plot_replay(log, results); estimator_replay.plot_rmse(results)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from drone import disturbance_estimator as de
from learning import signal_post_processing as spp

DT = 0.01
SKIP_S = 2.0    # start-up transient excluded from the RMSE [s]
LOW_PASS_TIME_CONSTANT = 0.3   # [s], evaluation band (matches the controller's former torque-compensation filter)
AXIS_NAMES = ["$f_x$", "$f_y$", "$f_z$", r"$\tau_x$", r"$\tau_y$", r"$\tau_z$"]
AXIS_UNITS = ["N", "N", "N", "N m", "N m", "N m"]

ROTOR_FIELDS = ["rotation_spd", "sensed_wind_velocity", "local_wind_velocity", "velocity"]
LOG_FIELDS = ["position", "q", "v", "sensed_omega", "f_ctrl_input", "torque_ctrl_input", "f_disturb_sensed_raw"]

# the closed-loop estimators of DroneController (same model names as its defaults)
DEFAULT_ESTIMATORS = {
    "Baseline (adaptive)": lambda: de.BaselineDisturbanceEstimator(DT),
    "DAIML": lambda: de.DaimlDisturbanceEstimator("wind_free_space_training_cfd_daiml", DT),
    "DAIML v1 (force+torque)": lambda: de.DaimlDisturbanceEstimator("wind_free_space_training_cfd_daiml_shared", DT),
    "GRU + adaptive residual": lambda: de.SequenceNetDisturbanceEstimator(
        "wind_free_space_training_cfd_our_proposal_gru", DT),
    "WIBA v1 (force+torque)": lambda: de.WIBADisturbanceEstimator("wind_free_space_our_proposal_wiba_shared", DT),
    "WIBA v1, own RLS": lambda: de.WIBADisturbanceEstimator("wind_free_space_our_proposal_wiba_shared", DT, law="wiba"),
}


def load_log(path: str) -> dict:
    """Signals needed by every estimator, as arrays [N, d], plus "measured" [N, 6] (force | torque)."""
    df = pd.read_csv(path)
    log = {name: spp._vector_column(df, name) for name in LOG_FIELDS}
    for r in range(4):
        for k in ROTOR_FIELDS:
            log[f"rotor_{r}_{k}"] = spp._vector_column(df, f"rotor_{r}_{k}")
    for name, values in spp.compute_disturbance_torque_columns(df).items():
        log[name] = np.asarray(values, dtype=float)
    log["measured"] = np.hstack([log["f_disturb_sensed_raw"], log[spp.TORQUE_DISTURB]])
    log["t"] = np.arange(len(df))*DT
    return log


def field_values(log: dict, i: int) -> dict:
    """Input fields of the sequence / WIBA estimators at row i (same names as the controller passes)."""
    fields = {"q": log["q"][i], "v": log["v"][i], "sensed_omega": log["sensed_omega"][i]}
    for r in range(4):
        for k in ROTOR_FIELDS:
            v = log[f"rotor_{r}_{k}"][i]
            fields[f"rotor_{r}_{k}"] = v[0] if k == "rotation_spd" else v
    return fields


def replay(estimator, log: dict) -> np.ndarray:
    """Step one estimator over the log; returns its [N, 6] estimate (force | torque, body frame)."""
    n = len(log["t"])
    out = np.zeros((n, 6))
    tracking_error = np.zeros(6)
    for i in range(n):
        measured = log["measured"][i]
        if isinstance(estimator, de.DaimlDisturbanceEstimator):
            spd = np.array([log[f"rotor_{r}_rotation_spd"][i, 0] for r in range(4)])
            estimator.step_disturbance(log["position"][i], log["v"][i], log["q"][i], log["sensed_omega"][i],
                                       log["f_ctrl_input"][i, 2], log["torque_ctrl_input"][i], spd,
                                       measured, tracking_error, log[spp.OMEGA_DOT_BODY][i])
        elif isinstance(estimator, (de.WIBADisturbanceEstimator, de.SequenceNetDisturbanceEstimator)):
            estimator.step_disturbance(field_values(log, i), measured, tracking_error)
        else:
            estimator.step_disturbance(measured, tracking_error)
        out[i] = np.hstack([estimator.get_disturbance_force(), estimator.get_disturbance_torque()])
    return out


def low_pass(x: np.ndarray, time_constant: float = LOW_PASS_TIME_CONSTANT, dt: float = DT) -> np.ndarray:
    """First-order low-pass along axis 0, starting from the first sample."""
    alpha = dt/(time_constant + dt)
    y = np.empty_like(x, dtype=float)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = y[i - 1] + alpha*(x[i] - y[i - 1])
    return y


def rmse(estimate: np.ndarray, measured: np.ndarray, skip_s: float = SKIP_S, dt: float = DT) -> np.ndarray:
    """Per-axis RMSE of the low-passed estimate vs the low-passed measurement, after skip_s."""
    k = int(round(skip_s/dt))
    return np.sqrt(((low_pass(estimate)[k:] - low_pass(measured)[k:])**2).mean(axis=0))


def replay_all(log: dict, estimators: dict = None) -> dict:
    """{name: {"estimate": [N, 6], "rmse": [6]}} for each estimator factory."""
    estimators = DEFAULT_ESTIMATORS if estimators is None else estimators
    results = {}
    for name, make in estimators.items():
        estimate = replay(make(), log)
        results[name] = {"estimate": estimate, "rmse": rmse(estimate, log["measured"])}
    return results


def plot_replay(log: dict, results: dict, axes=(0, 2, 4), t_range=None, title=None):
    """Low-passed measured disturbance vs each estimator, one row per selected axis."""
    fig, axs = plt.subplots(len(axes), 1, sharex=True, figsize=(10, 2.6*len(axes)), squeeze=False)
    t = log["t"]
    mask = np.ones_like(t, dtype=bool) if t_range is None else (t >= t_range[0]) & (t <= t_range[1])
    measured = low_pass(log["measured"])
    for row, axis in enumerate(axes):
        ax = axs[row, 0]
        ax.plot(t[mask], measured[mask, axis], color="k", linewidth=2.2, label="measured")
        for name, result in results.items():
            ax.plot(t[mask], low_pass(result["estimate"])[mask, axis], linewidth=1.3, label=name)
        ax.set_ylabel(f"{AXIS_NAMES[axis]} [{AXIS_UNITS[axis]}]")
        ax.grid(True, alpha=0.4)
    axs[-1, 0].set_xlabel("time [s]")
    axs[0, 0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.45), ncol=3, frameon=False, fontsize=9)
    if title:
        fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return fig


def plot_rmse(results: dict, title=None):
    """Grouped bars: force RMSE (|f| axes, N) and torque RMSE (N m) per estimator."""
    names = list(results)
    fig, (ax_f, ax_t) = plt.subplots(1, 2, figsize=(11, 3.8))
    width = 0.8/len(names)
    for k, name in enumerate(names):
        r = results[name]["rmse"]
        ax_f.bar(np.arange(3) + k*width, r[:3], width, label=name)
        ax_t.bar(np.arange(3) + k*width, r[3:], width, label=name)
    for ax, labels, unit in [(ax_f, AXIS_NAMES[:3], "N"), (ax_t, AXIS_NAMES[3:], "N m")]:
        ax.set_xticks(np.arange(3) + 0.4 - width/2)
        ax.set_xticklabels(labels)
        ax.set_ylabel(f"RMSE [{unit}]")
        ax.grid(True, axis="y", alpha=0.4)
    ax_f.set_title("disturbance force")
    ax_t.set_title("disturbance torque")
    ax_t.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
