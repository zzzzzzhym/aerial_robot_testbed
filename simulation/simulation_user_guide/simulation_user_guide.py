"""Simulation user guide: run a flight, inspect it, and compare logged flights.

Settings live in ``config.yaml`` next to this file; the notebook only calls ``run()``. From the command line
(more stable than inside a notebook):

    python simulation/simulation_user_guide/simulation_user_guide.py                       # selected_task
    python simulation/simulation_user_guide/simulation_user_guide.py --task compare --comparison cfd_free_space
    python simulation/simulation_user_guide/simulation_user_guide.py --config-file my_config.yaml

Tasks (``selected_task``):
  run      fly one scenario (in-house simulator or CFD backend). Every logged field is saved to
           data/runs/<timestamp>.csv (git-ignored); the standard plots of the flight follow.
  inspect  load a saved flight (latest by default) and print the wind and rotor forces at one time step, with the
           fitted BEMT blade model (compare the desired and actual pose with the 3-D trace at that time).
  compare  load several saved flights and compare them. kind "tracking" (default): one row per signal (position
           error, disturbance-force estimate error, disturbance-torque estimate error); left, the signal over time of
           one representative run per group; right, RMSE per time window (mean over the group's runs, min-max
           whiskers). A markdown RMSE table is printed. kind "xz_traces": reference vs actual x-z trace per flight
           (the README figures) with the position-RMSE table. kind "summary": RMSE bars over several tracking
           comparisons. kind "xz_overlay": the x-z traces of all groups overlaid on the reference, one panel per
           tracking comparison.

Logs are flights saved by the Manager (data/runs/<timestamp>[_<tag>].csv). In a comparison each group (label) lists
one or more logs (repeats or training seeds); a log is a file name or a glob in data/runs, resolved to the latest
matching file that is at least ``min_duration`` long (a flight the simulator stopped early is skipped).
"""
import argparse
import glob
import os
import sys

import numpy as np
import yaml

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SIM_DIR = os.path.dirname(_THIS_DIR)
_ROOT_DIR = os.path.dirname(_SIM_DIR)
for _p in (_SIM_DIR, _ROOT_DIR):
    if _p not in sys.path:
        sys.path.append(_p)

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import common_utils.file_manager  # noqa: E402

DEFAULT_CONFIG_FILE = os.path.join(_THIS_DIR, "config.yaml")
RUNS_DIR = common_utils.file_manager.find_path_to_folder(["data", "runs"])
DT = 0.01
# fixed colour per estimator family (categorical order of the step-9/12 figures); other labels take the cycle in order
FAMILY_COLORS = {"baseline": "#6b7280", "baseline_no_bemt": "#9b2c2c", "daiml_bemt": "#257de0",
                 "daiml_no_bemt": "#f47230", "wiba": "#00b894"}
CYCLE = ["#257de0", "#00b894", "#f47230", "#6b7280", "#9b59b6", "#c0392b", "#16a085", "#7f8c8d"]
SIGNALS = {   # name -> (y label, unit)
    "position": ("|position error|", "m"),
    "force": ("|force estimate error|", "N"),
    "torque": ("|torque estimate error|", "N m"),
    "contact_force": ("|contact force error|", "N"),
}
CONTACT_MEAN_S = 0.5   # contact_force signal: averaging window of the measured contact force [s]
# estimator -> logged estimate keys (force, torque); "applied" = what the controller compensated (any estimator)
ESTIMATE_KEYS = {
    "daiml": ("f_disturb_est", "torque_disturb_est"),
    "wiba": ("f_disturb_est_wiba", "torque_disturb_est_wiba"),
    "baseline": ("f_disturb_est_base", "torque_disturb_est_base"),
}


# ----------------------------------------------------------------------------------------------------------- config
def load_config(config_file: str = None) -> dict:
    with open(config_file or DEFAULT_CONFIG_FILE) as f:
        return yaml.safe_load(f)


# -------------------------------------------------------------------------------------------------------------- run
def build_trajectory(spec: dict):
    import drone.trajectory
    return getattr(drone.trajectory, spec["type"])(*spec.get("args", []), **spec.get("kwargs", {}))


def build_disturbance_model(spec: dict):
    import drone.disturbance_model
    kind = spec.get("type", "WindEffectNearWall")
    if kind == "Free":
        return drone.disturbance_model.Free()
    return getattr(drone.disturbance_model, kind)(wall_origin=np.array([-float(spec["wall_distance"]), 0.0, 0.0]),
                                                  u_free=np.array(spec["wind"], dtype=float))


def run_flight(cfg: dict) -> dict:
    """Fly the scenario of cfg["run"]; returns the logger output (also saved to data/runs)."""
    import manager
    r = cfg["run"]
    sim = manager.Manager()
    backend = {} if r.get("dynamics", "default") == "default" else {"dynamics": r["dynamics"]}
    sim.set_up(disturbance_model=build_disturbance_model(r["disturbance_model"]),
               trajectory=build_trajectory(r["trajectory"]), **backend)
    sim.run(float(r["t_end"]))      # auto-saves ALL logged fields to data/runs/<timestamp>.csv
    output = sim.logger.output
    if r.get("plot", True):
        plot_flight(output, r.get("plots", ["all"]))
    return output


def plot_flight(output: dict, plots=("all",)):
    """Standard plots of one flight (decoupled from the Manager: works on a reloaded log too)."""
    import plotter
    result = plotter.Plotter.from_output(output)    # t_span reconstructed from the data (dt = 0.01)
    if "all" in plots:
        result.make_plots(output)
    for name in plots:
        if name != "all":
            getattr(result, name)(output)
    print_position_rms(output)
    return result


def print_position_rms(output: dict) -> dict:
    e = np.asarray(output["e_x"])
    rms = {ax: float(np.sqrt(np.mean(e[:, i] ** 2))) for i, ax in enumerate("xyz")}
    rms["norm"] = float(np.sqrt(np.mean(np.sum(e ** 2, 1))))
    print("RMS position error [m]: " + ", ".join(f"{k} {v:.4f}" for k, v in rms.items()))
    return rms


# ---------------------------------------------------------------------------------------------------------- inspect
def inspect_flight(cfg: dict):
    """Wind and rotor forces at time t of a saved flight, with the fitted BEMT model (cfg["inspect"])."""
    import sim_logger
    import inflow_model.propeller_lookup_table as propeller_lookup_table
    from inflow_model.blade_params import P600_Blade
    from learning.bemt_traditional_fit.manager import FittingManager
    c = cfg["inspect"]
    output = sim_logger.Logger.load_full_log(resolve_log(c["log"]) if c.get("log", "latest") != "latest" else None)
    import plotter
    result = plotter.Plotter.from_output(output)
    result.plot_3d_trace(output, c["t"])
    lt = propeller_lookup_table.PropellerLookupTable.Reader(c["lookup_table"])
    cl_1, cl_2, cd, alpha_0_deg = c["bemt_fitted_params"]
    bet_manager = FittingManager.for_single_rotor(P600_Blade(), is_ccw_rotor0=False, datasets=[])
    bet_model = bet_manager.model
    bet_model.blade.cl_1, bet_model.blade.cl_2, bet_model.blade.cd = cl_1, cl_2, cd
    bet_model.blade.alpha_0 = np.radians(alpha_0_deg)
    bet_model.bet_instance.refresh_blade()
    bet_model.adjust_resolution(is_fine_tune=True)
    result.print_wind_at_time(output, c["t"], lt, c["is_ccw"])
    result.print_rotor_forces_at_time(output, t=c["t"], lookup_table=lt, is_ccw_blade=c["is_ccw"], bet_model=bet_model)
    return output


# ------------------------------------------------------------------------------------------------------ log loading
def log_duration(path: str) -> float:
    with open(path) as f:
        return (sum(1 for _ in f) - 1) * DT


def resolve_log(pattern: str, min_duration: float = 0.0, runs_dir: str = None) -> str | None:
    """Latest file in data/runs matching the name or glob `pattern` whose log is at least min_duration long."""
    runs_dir = runs_dir or RUNS_DIR
    if os.path.isabs(pattern) and os.path.exists(pattern):
        return pattern
    for p in sorted(glob.glob(os.path.join(runs_dir, pattern)), reverse=True):
        if p.endswith(".csv") and log_duration(p) >= min_duration - 1e-9:
            return p
    return None


def expand_logs(spec: dict) -> list[str]:
    """The log patterns of a group: `logs` (list), each with "{seed}" expanded over `seeds` when given."""
    logs = spec["logs"] if isinstance(spec["logs"], list) else [spec["logs"]]
    seeds = spec.get("seeds")
    return [p.format(seed=s) for p in logs for s in seeds] if seeds is not None and any("{seed}" in p for p in logs) \
        else logs


def load_group(spec: dict, min_duration: float, runs_dir: str = None) -> list[tuple[str, dict]]:
    """[(path, logger output)] of one comparison group; patterns with no complete log are reported and skipped."""
    import sim_logger
    out = []
    for pattern in expand_logs(spec):
        path = resolve_log(pattern, min_duration, runs_dir)
        if path is None:
            print(f"  no log >= {min_duration:g} s for {pattern}")
            continue
        out.append((path, sim_logger.Logger.load_full_log(path)))
    return out


# ------------------------------------------------------------------------------------------------------ signals
def estimate(output: dict, estimator: str = "applied") -> tuple[np.ndarray, np.ndarray]:
    """(force, torque) disturbance estimate [N, 3] in the body frame. "applied": the estimate the controller
    compensated, recovered from the logged compensation (f_comp = -R f_est, tau_comp = -tau_est; both saturated)."""
    return estimate_of(output, "force", estimator), estimate_of(output, "torque", estimator)


def estimate_of(output: dict, quantity: str, estimator: str = "applied") -> np.ndarray:
    """Force or torque estimate [N, 3] (body frame) of `estimator`, see estimate()."""
    if estimator in ESTIMATE_KEYS:
        return np.asarray(output[ESTIMATE_KEYS[estimator][quantity == "torque"]], float)
    if quantity == "torque":
        return -np.asarray(output["torque_disturb_compensation"], float)
    R = np.asarray(output["pose"], float)
    return -np.einsum("nji,nj->ni", R, np.asarray(output["f_disturb_compensation"], float))


def signal(output: dict, name: str, estimator: str = "applied") -> np.ndarray:
    """|position error| [m], or |estimate - measured disturbance| for the force [N] / torque [N m], or the wall-contact
    force error |mean F_n - F_d| [N] (measured contact force on the drone along the wall normal +x, averaged over a
    centred CONTACT_MEAN_S window, vs the desired force of the wall-contact task), per step. The average is part of the
    metric, not display smoothing: the rigid rod-wall contact is a train of impulses (spikes of 20-40 N between ~0 N),
    and the force it delivers is their time average."""
    if name == "position":
        return np.linalg.norm(np.asarray(output["e_x"], float), axis=1)
    if name == "force":
        return np.linalg.norm(estimate_of(output, "force", estimator) - np.asarray(output["f_disturb_sensed_raw"], float),
                              axis=1)
    if name == "torque":
        return np.linalg.norm(estimate_of(output, "torque", estimator)
                              - np.asarray(output["torque_disturb_sensed_raw"], float), axis=1)
    if name == "contact_force":
        f_n = np.asarray(output["f_contact_measured"], float)[:, 0]
        n = max(int(round(CONTACT_MEAN_S / DT)), 1)
        f_mean = np.convolve(f_n, np.ones(n) / n, mode="same")
        return np.abs(f_mean - np.asarray(output["f_contact_d"], float)[:len(f_n)])
    raise ValueError(f"unknown signal {name!r}; one of {list(SIGNALS)}")


def moving_rms(e: np.ndarray, width_s: float, dt: float = DT) -> np.ndarray:
    """Centred moving RMS over width_s (display only; width 0 returns e)."""
    n = int(round(width_s / dt))
    if n <= 1:
        return e
    return np.sqrt(np.convolve(e ** 2, np.ones(n) / n, mode="same"))


def run_name(path: str) -> str:
    """Log file name without the timestamp prefix and extension (the tag)."""
    name = os.path.basename(path).removesuffix(".csv")
    parts = name.split("_", 2)
    return parts[2] if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit() else name


def window_rmse(e: np.ndarray, a: float, b: float, dt: float = DT) -> float:
    """RMS of e over [a, b) s (clipped to the log)."""
    seg = e[int(round(a / dt)):int(round(b / dt))]
    return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else float("nan")


def group_color(label: str, spec: dict, index: int) -> str:
    if "color" in spec:
        return spec["color"]
    if spec.get("family") in FAMILY_COLORS:
        return FAMILY_COLORS[spec["family"]]
    return CYCLE[index % len(CYCLE)]


# ------------------------------------------------------------------------------------------------------ comparison
def compare(cfg: dict, comparison: str = None, runs_dir: str = None, show: bool = False):
    """Run one comparison of cfg["comparisons"] (default cfg["selected_comparison"]); returns (figure, table rows)."""
    name = comparison or cfg["selected_comparison"]
    c = cfg["comparisons"][name]
    if c.get("kind", "tracking") == "xz_traces":
        return compare_xz_traces(c, runs_dir, show)
    if c.get("kind") == "summary":
        return compare_summary(cfg, c, runs_dir, show)
    if c.get("kind") == "xz_overlay":
        return compare_xz_overlay(cfg, c, runs_dir, show)
    return compare_tracking(c, runs_dir, show, name)


def compare_summary(cfg: dict, c: dict, runs_dir: str = None, show: bool = False):
    """One RMSE window over several tracking comparisons: per signal, bars grouped by comparison (x) and group
    (colour), mean over runs with min-max whiskers. c["of"]: {x label: comparison name}; c["window"]: [a, b] s;
    groups are matched by label across the comparisons."""
    signals = c.get("signals", ["position"])
    a, b = (float(x) for x in c.get("window", [0.0, 12.0]))
    table = {}         # (signal, x label, group) -> [rmse per run]
    colors = {}
    for x_label, name in c["of"].items():
        sub = cfg["comparisons"][name]
        t_end = float(sub.get("t_end", 12.0))
        for i, (label, spec) in enumerate(sub["groups"].items()):
            runs = load_group(spec, float(sub.get("min_duration", t_end - 0.2)), runs_dir)
            colors.setdefault(label, group_color(label, spec, i))
            for sig in signals:
                table[(sig, x_label, label)] = [window_rmse(signal(out, sig, spec.get("estimator", "applied")), a, b)
                                                for _, out in runs]
    labels = list(colors)
    xs_labels = list(c["of"])
    matplotlib.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(len(signals), 1, figsize=(3.2 + 2.6 * len(xs_labels), 3.6 * len(signals)), squeeze=False)
    rows = []
    for ax, sig in zip(axes[:, 0], signals):
        xs, w = np.arange(len(xs_labels)), 0.8 / len(labels)
        for i, label in enumerate(labels):
            v = [table.get((sig, x, label), []) for x in xs_labels]
            m = np.array([np.mean(r) if r else np.nan for r in v])
            lo = np.array([m[j] - np.min(r) if r else 0.0 for j, r in enumerate(v)])
            hi = np.array([np.max(r) - m[j] if r else 0.0 for j, r in enumerate(v)])
            bars = ax.bar(xs + (i - (len(labels) - 1) / 2) * w, m, w * 0.92, color=colors[label], label=label,
                          yerr=[lo, hi], capsize=2, error_kw={"lw": 0.8, "ecolor": "#333333"})
            ax.bar_label(bars, labels=[f"{x:.3g}" if np.isfinite(x) else "" for x in m], fontsize=7, padding=2)
            rows += [dict(signal=sig, condition=x, group=label, n=len(r), rmse=float(np.mean(r)) if r else np.nan)
                     for x, r in zip(xs_labels, v)]
        ylabel, unit = SIGNALS[sig]
        ax.set_xticks(xs, xs_labels); ax.set_ylabel(f"{ylabel}\nRMSE {a:g}-{b:g} s [{unit}]"); ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, None)
    top = 1 - 0.9 / fig.get_figheight()                         # room for the title and the legend row
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=len(labels),
               loc="upper left", bbox_to_anchor=(0.01, top + 0.35 / fig.get_figheight()))
    if c.get("title"):
        fig.suptitle(c["title"], x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, top))
    print(f"| signal | condition | " + " | ".join(labels) + " |")
    print("|---" * (2 + len(labels)) + "|")
    for sig in signals:
        for x in xs_labels:
            cells = []
            for label in labels:
                r = table.get((sig, x, label), [])
                cells.append(f"{np.mean(r):.3f} (n={len(r)})" if r else "-")
            print(f"| {sig} [{SIGNALS[sig][1]}] | {x} | " + " | ".join(cells) + " |")
    save_figure(fig, c.get("output"))
    if show:
        plt.show()
    return fig, rows


def trace(output: dict, n_end: int, max_off: float = 5.0) -> np.ndarray:
    """Flown positions [N, 3] up to row n_end; rows more than max_off [m] off the reference are NaN (a flight the CFD
    stopped can end with one garbage post-step state; the controller-side columns of that row are unaffected)."""
    pos = np.asarray(output["position"], float)[:n_end].copy()
    off = np.linalg.norm(pos - np.asarray(output["x_d"], float)[:n_end], axis=1)
    pos[~(off <= max_off)] = np.nan
    return pos


def compare_xz_overlay(cfg: dict, c: dict, runs_dir: str = None, show: bool = False):
    """x-z traces of several tracking comparisons, one panel each: the reference and, per group, the run closest to
    the group's mean position RMSE, overlaid (inertial frame, z up). c["of"]: {panel title: comparison name};
    c["walls"]: {panel title: wall plane x [m]} (optional, drawn as a hatched line); c["all_runs"]: also draw the
    group's other runs thin (default false); c["height"]: figure height [in] (default 4.2). Returns (figure, rows of group, panel, n, representative run, RMSE)."""
    panels = list(c["of"].items())
    matplotlib.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), float(c.get("height", 4.2))), squeeze=False,
                             sharex=True, sharey=True)
    rows, handles = [], {}
    for ax, (title, name) in zip(axes[0], panels):
        sub = cfg["comparisons"][name]
        t_end = float(sub.get("t_end", 12.0))
        n_end = int(round(t_end / DT)) + 1
        ref_drawn = False
        for i, (label, spec) in enumerate(sub["groups"].items()):
            runs = load_group(spec, float(sub.get("min_duration", t_end - 0.2)), runs_dir)
            if not runs:
                continue
            color = group_color(label, spec, i)
            rmse = np.array([window_rmse(signal(out, "position"), 0.0, t_end) for _, out in runs])
            k = int(np.argmin(np.abs(rmse - rmse.mean())))
            if not ref_drawn:
                x_d = np.asarray(runs[k][1]["x_d"], float)[:n_end]
                handles["reference"], = ax.plot(x_d[:, 0], x_d[:, 2], color="k", ls=(0, (4, 3)), lw=1.4, zorder=5,
                                                label="reference")
                ref_drawn = True
            if c.get("all_runs", False):
                for j, (_, out) in enumerate(runs):
                    if j != k:
                        pos = trace(out, n_end)
                        ax.plot(pos[:, 0], pos[:, 2], color=color, lw=0.7, alpha=0.35)
            pos = trace(runs[k][1], n_end)
            handles[label], = ax.plot(pos[:, 0], pos[:, 2], color=color, lw=1.5, label=label)
            ax.plot(pos[0, 0], pos[0, 2], "o", color=color, ms=4)
            rows.append(dict(panel=title, group=label, n=len(runs), run=run_name(runs[k][0]), rmse=float(rmse.mean())))
        wall = c.get("walls", {}).get(title)
        if wall is not None:
            ax.axvline(float(wall), color="#555555", lw=2.5)
            ax.axvspan(float(wall) - 0.15, float(wall), facecolor="none", edgecolor="#999999", hatch="///", lw=0)
            ax.text(float(wall) + 0.03, 0.02, "wall", transform=ax.get_xaxis_transform(), fontsize=9, color="#333333")
        ax.set_title(f"{title} ({t_end:g} s)", loc="left", fontsize=11)
        ax.set_xlabel("x [m]"); ax.set_aspect("equal", adjustable="box"); ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("z [m]")
    top = 1 - 0.75 / fig.get_figheight()
    fig.legend(list(handles.values()), list(handles), frameon=False, fontsize=9, ncol=len(handles), loc="upper left",
               bbox_to_anchor=(0.01, top + 0.35 / fig.get_figheight()))
    if c.get("title"):
        fig.suptitle(c["title"], x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, top))
    print("| panel | group | n | representative run | position RMSE whole, mean of runs [m] |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['panel']} | {r['group']} | {r['n']} | {r['run']} | {r['rmse']:.3f} |")
    save_figure(fig, c.get("output"))
    if show:
        plt.show()
    return fig, rows


def compare_tracking(c: dict, runs_dir: str = None, show: bool = False, name: str = "comparison"):
    """Left: signal over time (representative run per group); right: RMSE per window, mean over runs, min-max."""
    signals, t_end = c.get("signals", ["position"]), float(c.get("t_end", 12.0))
    smooth = {"position": 0.0, "force": 0.2, "torque": 0.2, "contact_force": 0.0, **c.get("smooth", {})}   # display moving RMS [s]
    windows = [("whole", 0.0, t_end)] + [(f"{a:g}-{b:g} s", float(a), float(b)) for a, b in c.get("windows", [])]
    groups = {}
    for i, (label, spec) in enumerate(c["groups"].items()):
        runs = load_group(spec, float(c.get("min_duration", t_end - 0.2)), runs_dir)
        if runs:
            groups[label] = (spec, runs, group_color(label, spec, i))
    rows, fig = [], None
    if not groups:
        print(f"{name}: no logs found")
        return fig, rows
    matplotlib.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(len(signals), 2, figsize=(16, 3.9 * len(signals)), squeeze=False,
                             gridspec_kw={"width_ratios": [2.2, 1.0]})
    for r, sig in enumerate(signals):
        ax_t, ax_b = axes[r]
        for a, b in c.get("shade", []):
            ax_t.axvspan(a, b, color="#999999", alpha=0.15, lw=0)
        stats, peak = {}, 0.0
        for label, (spec, runs, color) in groups.items():
            est = spec.get("estimator", "applied")
            series = [signal(out, sig, est) for _, out in runs]
            v = np.array([[window_rmse(e, a, b) for _, a, b in windows] for e in series])
            stats[label] = (v, color)
            k = int(np.argmin(np.abs(v[:, 0] - v[:, 0].mean())))        # run closest to the group mean
            e = moving_rms(series[k], smooth[sig])
            ax_t.plot(np.arange(len(e))[1:] * DT, e[1:], color=color, lw=1.3, label=f"{label} ({run_name(runs[k][0])})")
            peak = max(peak, float(np.nanmax(e[int(0.3 / DT):])) if len(e) > int(0.3 / DT) else 0.0)
            rows.append(dict(signal=sig, group=label, n=len(series),
                             **{w: float(np.nanmean(v[:, j])) for j, (w, _, _) in enumerate(windows)}))
        ylabel, unit = SIGNALS[sig]
        if smooth[sig] > 0:
            ylabel = f"{ylabel}\n({smooth[sig]:g} s moving RMS)"
        ax_t.set_xlabel("t [s]"); ax_t.set_ylabel(f"{ylabel} [{unit}]"); ax_t.set_xlim(0, t_end)
        ax_t.set_ylim(0, peak * 1.15 if peak > 0 else None); ax_t.grid(alpha=0.3)
        ax_t.legend(loc="upper right", frameon=False, fontsize=8)
        if r == 0 and c.get("title"):
            ax_t.set_title(c["title"], loc="left", fontsize=12, fontweight="bold")
        xs, w = np.arange(len(windows)), 0.8 / len(stats)
        for i, (label, (v, color)) in enumerate(stats.items()):
            m = np.nanmean(v, 0)
            bars = ax_b.bar(xs + (i - (len(stats) - 1) / 2) * w, m, w * 0.92, color=color, label=f"{label} (n={len(v)})",
                            yerr=[m - np.nanmin(v, 0), np.nanmax(v, 0) - m], capsize=2,
                            error_kw={"lw": 0.8, "ecolor": "#333333"})
            ax_b.bar_label(bars, fmt="%.3g", fontsize=7, padding=2)
        ax_b.set_xticks(xs, [wn for wn, _, _ in windows]); ax_b.set_ylabel(f"RMSE [{unit}]")
        ax_b.legend(fontsize=7, frameon=False, loc="upper right")
        top = max(np.nanmax(v) for v, _ in stats.values())
        ax_b.set_ylim(0, top * 1.4 if np.isfinite(top) and top > 0 else 1)
    fig.tight_layout()
    print_table(rows, [wn for wn, _, _ in windows])
    save_figure(fig, c.get("output"))
    if show:
        plt.show()
    return fig, rows


def print_table(rows: list[dict], windows: list[str]):
    print("| signal | group | n | " + " | ".join(f"RMSE {w}" for w in windows) + " |")
    print("|---" * (3 + len(windows)) + "|")
    for r in rows:
        unit = SIGNALS[r["signal"]][1]
        print(f"| {r['signal']} [{unit}] | {r['group']} | {r['n']} | " + " | ".join(f"{r[w]:.3f}" for w in windows) + " |")


def save_figure(fig, output: str | None):
    if not output:
        return
    path = output if os.path.isabs(output) else common_utils.file_manager.find_path_to_folder(output.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print("saved", common_utils.file_manager.relative_to_root(path))


def compare_xz_traces(c: dict, runs_dir: str = None, show: bool = False):
    """Reference vs actual x-z trace of each flight (plotter.plot_tracking_comparison) and the position RMSE table
    (whole run and second half; optional mean pitch error over the second half)."""
    import plotter
    loggers = {}
    for label, spec in c["groups"].items():
        runs = load_group(spec, float(c.get("min_duration", 0.0)), runs_dir)
        if runs:
            loggers[label] = runs[0][1]
    with_pitch = bool(c.get("with_pitch_error", False))
    print("| Estimator, compensation | Position RMSE, whole run [m] | Position RMSE, second half [m] |"
          + (" Mean pitch error, second half [deg] |" if with_pitch else ""))
    print("|---" * (4 if with_pitch else 3) + "|")
    rows = []
    for label, logger in loggers.items():
        row = dict(group=label, whole=plotter.position_rmse(logger), second_half=plotter.position_rmse(logger, 0.5))
        line = f"| {label} | {row['whole']:.2f} | {row['second_half']:.2f} |"
        if with_pitch:
            row["pitch_deg"] = float(np.degrees(logger["e_r"][len(logger["e_r"]) // 2:, 1]).mean())
            line += f" {row['pitch_deg']:.1f} |"
        print(line); rows.append(row)
    fig = plotter.plot_tracking_comparison(loggers, title=c.get("title")) if loggers else None
    if fig is not None:
        save_figure(fig, c.get("output"))
    if show:
        plt.show()
    return fig, rows


# ------------------------------------------------------------------------------------------------------------ entry
def run(task: str = None, comparison: str = None, config_file: str = None, show: bool = True):
    """Run the selected task of the config (notebook entry point)."""
    cfg = load_config(config_file)
    task = task or cfg["selected_task"]
    if task == "run":
        out = run_flight(cfg)
        if show:
            plt.show()
        return out
    if task == "inspect":
        out = inspect_flight(cfg)
        if show:
            plt.show()
        return out
    if task == "compare":
        return compare(cfg, comparison, show=show)
    raise ValueError(f"unknown task {task!r}: run | inspect | compare")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", choices=["run", "inspect", "compare"], default=None)
    ap.add_argument("--comparison", default=None, help="name in config comparisons (default selected_comparison)")
    ap.add_argument("--config-file", default=None)
    ap.add_argument("--no-show", action="store_true", help="save figures without opening windows")
    a = ap.parse_args()
    if a.no_show:
        matplotlib.use("Agg")
    run(a.task, a.comparison, a.config_file, show=not a.no_show)


if __name__ == "__main__":
    main()
