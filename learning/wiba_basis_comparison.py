"""WIBA basis ablation: MLP basis (default) vs GRU basis, everything else identical (Neural-Fly Step 5).

Both bases see the same flattened 10-frame window of the 21 magnitude-free features, use the same
normalization, the same throw-away wind-magnitude hypernetwork, the same loss, labels (force + torque,
v1 shared basis) and the same online RLS. Only the phi network changes:
  mlp : ResMLP 3 x 256 over the flattened window   (~0.455 M parameters)
  gru : GRU 2 x 220 over the window frames         (~0.456 M parameters)

Training uses the "block" split: the last 15 % of every training flight is held out (the basis never
sees that time block), so the in-domain hold-out is honest. The default "random" split of the trainer
puts overlapping windows of the same instants in train and validation.

Evaluation is the deployed streaming protocol (WIBAEstimator): each tick predict with the current
coefficients a, then adapt a by RLS (forgetting factor lam_ff, P0 = p0 I) on the measured force and
torque (each scored stretch streamed by a fresh RLS, see segments()). phi is computed in one batch (the window is left-padded with the first frame, as the
streaming buffer does), which is identical to stepping WIBAEstimator (tested in
learning/test/wiba_basis_comparison_test.py). Metrics after a 2 s start-up:
  force   : RMSE over the 3 body axes [N]
  torque  : RMSE over the 3 body axes [N m], raw and in the 0.3 s evaluation band (both low-passed)
  oracle  : force RMSE with the best constant a per stretch (basis quality, no adaptation)
  windup  : time at which one RLS run over a WHOLE flight first predicts |f| > 100 N (deployed RLS, and
            with P re-symmetrized each step -- a proposed fix, not deployed)

Splits:
  train      : the training part of the 10 CFD free-space flights (winds x in {0,-3}, z in {0,+-3,+-5})
  holdout    : the held-out last 15 % of the same flights (in-domain, unseen time block)
  near_wall  : z = +-5 m/s flown 0.5 m from a wall (in-domain magnitude, wall flow not in training)
  ood_x7     : wind (-7, 0, -1) m/s (test.csv)
  ood_x9     : wind (-9, 0, -1) m/s, external CFD runs (closed-loop flights, other controllers)

Run from the repo root (outputs default to claude/neural_fly/step5):
    python -m learning.wiba_basis_comparison train  --seeds 0 1 2 3 4
    python -m learning.wiba_basis_comparison evaluate
    python -m learning.wiba_basis_comparison plot      # fig_rmse_by_split, fig_lam_sweep, fig_timeseries_x9, fig_rls_windup
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

from learning import wiba_trainer
from learning.wiba_model import make_wiba_net

REPO = wiba_trainer.REPO
DEFAULT_OUT_DIR = os.path.join(REPO, "claude", "neural_fly", "step5")
BASES = ("mlp", "gru")
LABELS = ("force", "torque")
DT = 0.01
SKIP = 200                       # start-up frames excluded from the streaming metrics (2 s)
LAM_FF, P0 = 0.98, 10.0          # deployed RLS settings (drone.disturbance_estimator.WIBADisturbanceEstimator)
LOW_PASS_TIME_CONSTANT = 0.3     # [s] evaluation band for torque (drone.estimator_replay)

TRAIN_DIR = wiba_trainer.DEFAULT_TRAIN
TEST_DIR = os.path.join(REPO, "data", "training", "wind_free_space_test_cfd_our_proposal")
RUN_DIR = os.path.join(REPO, "data", "runs")
SPLITS = {
    "train": sorted(glob.glob(os.path.join(TRAIN_DIR, "*.csv"))),
    "holdout": sorted(glob.glob(os.path.join(TRAIN_DIR, "*.csv"))),
    "near_wall": sorted(glob.glob(os.path.join(TEST_DIR, "test_wind_near_wall_*.csv"))),
    "ood_x7": [os.path.join(TEST_DIR, "test.csv")],
    # 20261122_022937 is left out: rotors saturated 28 % of the time (claude/neural_fly/WORKLOG.md), so
    # its measured disturbance (commanded thrust) is dominated by actuator saturation, not by the wind.
    "ood_x9": [os.path.join(RUN_DIR, f) for f in
               ("20261108_235049.csv", "20261122_023604.csv", "20261122_173251.csv",
                "20261122_174928.csv", "20261123_001938.csv")],
}


def model_path(out_dir: str, basis: str, seed: int) -> str:
    return os.path.join(out_dir, "models", f"wiba_shared_{basis}_seed{seed}.pth")


# ----------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------
def train(out_dir: str = DEFAULT_OUT_DIR, seeds=(0, 1, 2, 3, 4), bases=BASES, epochs: int = 250):
    """One checkpoint per (basis, seed): train_and_save with a single seed, block split, v1 labels."""
    paths = []
    for basis in bases:
        for sd in seeds:
            path = model_path(out_dir, basis, sd)
            print(f"[train] basis={basis} seed={sd}", flush=True)
            wiba_trainer.train_and_save(out_path=path, seeds=(sd,), epochs=epochs, labels=LABELS,
                                        basis=basis, val_mode="block")
            paths.append(path)
    return paths


# ----------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------
def load_flight(path: str):
    """Per-frame basis features [N, 21] and measured force | torque [N, 6] (body frame)."""
    df = pd.read_csv(path)
    X = wiba_trainer.frame_features(df)
    force = wiba_trainer._col(df, wiba_trainer.LABEL_COLUMNS["force"]).reshape(len(df), -1)
    if wiba_trainer.LABEL_COLUMNS["torque"] in df:
        torque = wiba_trainer._col(df, wiba_trainer.LABEL_COLUMNS["torque"]).reshape(len(df), -1)
    else:   # simulation dumps: the same label, computed as the training post-processing does
        # imported here: it pulls in learning.model, which sets torch's default tensor type to double
        from learning import signal_post_processing as spp
        torque = np.asarray(spp.compute_disturbance_torque_columns(df)[spp.TORQUE_DISTURB], float)
    return X, np.hstack([force, torque])


def load_checkpoint(path: str):
    pkg = torch.load(path, map_location="cpu")
    net = make_wiba_net(pkg); net.load_state_dict(pkg["net"]); net.float(); net.eval()
    return pkg, net


def batch_phi(pkg: dict, net, X: np.ndarray) -> np.ndarray:
    """phi [N, K+1] for every frame, the window left-padded with the first frame (= WIBAEstimator)."""
    w = int(pkg["window"])
    Xp = np.vstack([np.repeat(X[:1], w - 1, 0), X])
    win = np.stack([Xp[i:i + w].reshape(-1) for i in range(len(X))], 0)
    xn = (win - np.asarray(pkg["x_mean"], float)) * np.asarray(pkg["x_scale"], float)
    with torch.no_grad():
        return net(torch.from_numpy(xn).float()).numpy().astype(float)


def rls_update(a, P, v, y, lam_ff: float = LAM_FF, symmetric: bool = False):
    """One RLS step, exactly WIBAEstimator.adapt. symmetric=True also re-symmetrizes P (NOT deployed):
    the deployed form never removes the round-off antisymmetric part of P, and the 1/lam_ff division
    amplifies it by lam_ff^-k, so after ~log(1e16)/-log(lam_ff) steps (17 s at 0.98) P turns indefinite
    and the estimate diverges (see FINDINGS of Step 5)."""
    Pv = P @ v; g = Pv / (lam_ff + v @ Pv)
    a = a + np.outer(g, y - v @ a); P = (P - np.outer(g, Pv)) / lam_ff
    if symmetric:
        P = 0.5 * (P + P.T)
    return a, P


def rls_predict(phi: np.ndarray, Y: np.ndarray, a0: np.ndarray, lam_ff: float = LAM_FF, p0: float = P0,
                symmetric: bool = False):
    """Causal streaming prediction: y_hat_k = phi_k a_{k-1}, then the RLS update on y_k (WIBAEstimator.adapt)."""
    a = np.array(a0, float); P = np.eye(phi.shape[1]) * p0
    pred = np.zeros((len(phi), a.shape[1]))
    for k in range(len(phi)):
        pred[k] = phi[k] @ a
        a, P = rls_update(a, P, phi[k], Y[k], lam_ff, symmetric)
    return pred


def low_pass(x: np.ndarray, tau: float = LOW_PASS_TIME_CONSTANT, dt: float = DT) -> np.ndarray:
    alpha = dt / (tau + dt); y = np.zeros_like(x); y[0] = x[0]
    for k in range(1, len(x)):
        y[k] = y[k - 1] + alpha * (x[k] - y[k - 1])
    return y


SEGMENT = 600   # frames (6 s): longest stretch one RLS run covers on the long training flights


def score_mask(split: str, n: int, window: int, val_frac: float) -> np.ndarray:
    """Frames scored for a split. The block hold-out is the last val_frac of the file's windows."""
    n_hold = int(val_frac * (n - window + 1))
    mask = np.zeros(n, bool)
    if split == "train":
        mask[SKIP:n - n_hold] = True
    elif split == "holdout":
        mask[n - n_hold:] = True
    else:
        mask[SKIP:] = True
    return mask


def segments(split: str, n: int, window: int, val_frac: float):
    """(start, end) stretches, each streamed by a FRESH RLS from a0; the first SKIP frames of each are
    not scored. The deployed RLS (lam 0.98) diverges after ~17 s of streaming from the numerical
    asymmetry of P (see rls_update, windup_check), so the 20 s training flights are cut into 6 s pieces, the length of
    the shortest OOD run. The hold-out gets SKIP frames of warm-up from the end of the training part."""
    m = score_mask(split, n, window, val_frac)
    idx = np.flatnonzero(m)
    lo, hi = idx[0], idx[-1] + 1
    if split == "holdout":
        return [(lo - SKIP, hi)]
    if split == "train":
        return [(s - SKIP, min(s - SKIP + SEGMENT, hi)) for s in range(lo, hi - SEGMENT // 2, SEGMENT - SKIP)]
    return [(0, n)]


def windup_check(pkg, net, files, flights, lam_ff: float = LAM_FF, limit: float = 100.0, symmetric: bool = False):
    """Stream each WHOLE flight with one RLS run; return the first time [s] |force prediction| > limit
    (None if never), the force RMSE after SKIP, and the largest covariance eigenvalue reached."""
    out = []
    for f in files:
        X, Y = flights[f]
        phi = batch_phi(pkg, net, X)
        a = np.array(pkg["a0"], float); P = np.eye(phi.shape[1]) * P0; t_div, pmax = None, 0.0
        err = np.zeros((len(phi), 3))
        for k in range(len(phi)):
            pred = phi[k] @ a; err[k] = pred[:3] - Y[k, :3]
            if t_div is None and np.abs(pred[:3]).max() > limit:
                t_div = k * DT
            a, P = rls_update(a, P, phi[k], Y[k], lam_ff, symmetric)
            pmax = max(pmax, float(np.linalg.eigvalsh(0.5 * (P + P.T))[-1])) if k % 25 == 0 else pmax
        out.append({"file": os.path.basename(f), "t_diverge": t_div, "force_rmse": _rmse(err[SKIP:]),
                    "P_max_eig": pmax, "duration": len(X) * DT})
    return out


def _rmse(e):
    return float(np.sqrt(np.mean(e ** 2)))


def evaluate_checkpoint(path: str, splits=None, lam_ff: float = LAM_FF, flights=None,
                        with_windup: bool = False, symmetric: bool = False) -> dict:
    """Pooled metrics per split for one checkpoint. flights: optional cache {path: (X, Y)}."""
    splits = SPLITS if splits is None else splits
    flights = {} if flights is None else flights
    pkg, net = load_checkpoint(path)
    a0 = np.asarray(pkg["a0"], float); w = int(pkg["window"]); vf = float(pkg.get("val_frac", 0.15))
    out = {}
    for split, files in splits.items():
        ef, et, etl, eo = [], [], [], []
        for f in files:
            if f not in flights:
                flights[f] = load_flight(f)
            X, Y = flights[f]
            phi_all = batch_phi(pkg, net, X)
            for s0, s1 in segments(split, len(X), w, vf):
                phi, Ys = phi_all[s0:s1], Y[s0:s1]
                pred = rls_predict(phi, Ys, a0, lam_ff, symmetric=symmetric)
                ef.append(pred[SKIP:, :3] - Ys[SKIP:, :3]); et.append(pred[SKIP:, 3:] - Ys[SKIP:, 3:])
                etl.append((low_pass(pred[:, 3:]) - low_pass(Ys[:, 3:]))[SKIP:])
                a_or = np.linalg.lstsq(phi[SKIP:], Ys[SKIP:, :3], rcond=None)[0]   # best constant a per segment
                eo.append(phi[SKIP:] @ a_or - Ys[SKIP:, :3])
        ef, et, etl, eo = (np.vstack(e) for e in (ef, et, etl, eo))
        out[split] = {"force": _rmse(ef), "force_axes": [_rmse(ef[:, i]) for i in range(3)],
                      "torque": _rmse(et), "torque_lp": _rmse(etl),
                      "torque_lp_axes": [_rmse(etl[:, i]) for i in range(3)],
                      "force_oracle": _rmse(eo), "frames": int(len(ef))}
    if with_windup:
        whole = splits.get("train", []) + splits.get("ood_x9", [])
        out["windup"] = windup_check(pkg, net, whole, flights, lam_ff)
        out["windup_symmetric"] = windup_check(pkg, net, whole, flights, lam_ff, symmetric=True)
    out["val_metric"] = float(pkg.get("val_metric", np.nan))
    out["params"] = int(sum(p.numel() for p in net.parameters()))
    return out


def evaluate(out_dir: str = DEFAULT_OUT_DIR, lam_sweep=(0.9, 0.95, 0.98, 0.99, 0.995, 1.0)) -> dict:
    """Evaluate every checkpoint in out_dir/models; write out_dir/results.json."""
    flights, results = {}, {"lam_ff": LAM_FF, "p0": P0, "skip": SKIP, "models": {}, "lam_sweep": {},
                             "lam_sweep_symmetric": {}}
    for path in sorted(glob.glob(os.path.join(out_dir, "models", "wiba_shared_*_seed*.pth"))):
        name = os.path.basename(path)[:-4]
        print(f"[eval] {name}", flush=True)
        results["models"][name] = evaluate_checkpoint(path, flights=flights, with_windup=True)
        ood = {k: SPLITS[k] for k in ("holdout", "ood_x7", "ood_x9")}
        results["lam_sweep"][name] = {str(lam): evaluate_checkpoint(path, ood, lam, flights)
                                      for lam in lam_sweep}
        results["lam_sweep_symmetric"][name] = {str(lam): evaluate_checkpoint(path, ood, lam, flights, symmetric=True)
                                                for lam in lam_sweep}
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    return results


def summarize(results: dict) -> str:
    """Markdown table: mean +- std over seeds per basis and split."""
    rows = ["| Split | Metric | MLP basis | GRU basis |", "|---|---|---|---|"]
    by_basis = {b: [v for k, v in results["models"].items() if f"_{b}_" in k] for b in BASES}
    metrics = [("force", "force RMSE [N]"), ("force_oracle", "force, best constant a [N]"),
               ("torque_lp", "torque RMSE, 0.3 s band [N m]"), ("torque", "torque RMSE, raw [N m]")]
    for split in SPLITS:
        for key, label in metrics:
            cells = []
            for b in BASES:
                v = np.array([m[split][key] for m in by_basis[b]])
                cells.append(f"{v.mean():.3f} ± {v.std():.3f}" if len(v) else "-")
            rows.append(f"| {split} | {label} | {cells[0]} | {cells[1]} |")
    for b in BASES:
        if by_basis[b]:
            rows.append(f"\n{b}: {len(by_basis[b])} seeds, {by_basis[b][0]['params']} parameters, trainer "
                        f"block-val (normalized) {np.mean([m['val_metric'] for m in by_basis[b]]):.3f}")
    return "\n".join(rows)


# ----------------------------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------------------------
COLORS = {"mlp": "#257de0", "gru": "#f47230", "measured": "#666666"}
SPLIT_NAMES = {"train": "train", "holdout": "in-domain\nhold-out", "near_wall": "near wall\nz ±5",
               "ood_x7": "OOD\nx = −7", "ood_x9": "OOD\nx = −9"}


def plot_rmse(results: dict, path: str):
    """Per split: force and torque (0.3 s band) RMSE, one dot per seed, bar = seed mean."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panels = [("force", "Force RMSE [N]"), ("force_oracle", "Force, best constant a [N]"),
              ("torque_lp", "Torque RMSE, 0.3 s band [N m]")]
    splits = list(SPLITS)
    for ax, (key, title) in zip(axes, panels):
        for j, b in enumerate(BASES):
            ms = [v for k, v in results["models"].items() if f"_{b}_" in k]
            for i, s in enumerate(splits):
                vals = np.array([m[s][key] for m in ms])
                x = i + (j - 0.5) * 0.36
                ax.bar(x, vals.mean(), 0.32, color=COLORS[b], alpha=0.35, label=f"{b.upper()} basis" if i == 0 else None)
                ax.scatter(np.full(len(vals), x), vals, s=14, color=COLORS[b], zorder=3)
        ax.set_xticks(range(len(splits))); ax.set_xticklabels([SPLIT_NAMES[s] for s in splits])
        ax.set_title(title); ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("WIBA basis: MLP vs GRU (bar = mean over seeds, dots = seeds; streaming RLS, λ = 0.98)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_lam_sweep(results: dict, path: str):
    """Force RMSE vs RLS forgetting factor: does a GRU basis allow slower (more stable) adaptation?"""
    import matplotlib.pyplot as plt
    splits = ["holdout", "ood_x7", "ood_x9"]
    fig, axes = plt.subplots(1, len(splits), figsize=(14, 3.8), sharey=False)
    for ax, s in zip(axes, splits):
        for b in BASES:
            runs = [v for k, v in results["lam_sweep"].items() if f"_{b}_" in k]
            lams = sorted(float(x) for x in runs[0])
            vals = np.array([[r[str(l) if str(l) in r else repr(l)][s]["force"] for l in lams] for r in runs])
            xs = np.arange(len(lams))
            ax.plot(xs, vals.mean(0), "-o", color=COLORS[b], lw=2, ms=6, label=f"{b.upper()} basis (deployed RLS)")
            ax.fill_between(xs, vals.min(0), vals.max(0), color=COLORS[b], alpha=0.15)
            sym = [v for k, v in results.get("lam_sweep_symmetric", {}).items() if f"_{b}_" in k]
            if sym:
                vs = np.array([[r[str(l) if str(l) in r else repr(l)][s]["force"] for l in lams] for r in sym])
                ax.plot(xs, vs.mean(0), "--s", color=COLORS[b], lw=1.5, ms=5, label=f"{b.upper()} basis, symmetrized P")
        ax.set_yscale("log"); ax.axhspan(10, ax.get_ylim()[1], color="#999999", alpha=0.12, lw=0)
        ax.text(0.98, 0.97, "> 10 N: deployed RLS diverged (asymmetric P)", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="#666666")
        ax.set_xticks(xs); ax.set_xticklabels([f"{l:g}" for l in lams])
        ax.set_xlabel("RLS forgetting factor λ"); ax.set_title(SPLIT_NAMES[s].replace("\n", " "))
        ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("force RMSE [N]"); axes[0].legend(frameon=False)
    fig.suptitle("Force RMSE vs RLS forgetting factor (line = seed mean, band = seed range; log scale)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_timeseries(out_dir: str, path: str, flight: str = None, seed: int = 0):
    """Measured vs MLP vs GRU estimate on one flight (default: the x = -9 run 20261122_174928)."""
    import matplotlib.pyplot as plt
    flight = flight or os.path.join(RUN_DIR, "20261122_174928.csv")
    X, Y = load_flight(flight)
    t = np.arange(len(X)) * DT
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(t, Y[:, 2], color=COLORS["measured"], lw=1, alpha=0.6, label="measured")
    axes[1].plot(t, low_pass(Y[:, 4]), color=COLORS["measured"], lw=1.5, alpha=0.8, label="measured (0.3 s band)")
    for b in BASES:
        pkg, net = load_checkpoint(model_path(out_dir, b, seed))
        pred = rls_predict(batch_phi(pkg, net, X), Y, np.asarray(pkg["a0"], float))
        axes[0].plot(t, pred[:, 2], color=COLORS[b], lw=1.5, label=f"{b.upper()} basis")
        axes[1].plot(t, low_pass(pred[:, 4]), color=COLORS[b], lw=1.5, label=f"{b.upper()} basis")
    axes[0].set_ylabel("$f_z$ [N]"); axes[1].set_ylabel(r"$\tau_y$, 0.3 s band [N m]")
    axes[1].set_xlabel("t [s]")
    for ax in axes:
        ax.axvline(SKIP * DT, color="#999999", lw=1, ls="--"); ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, ncol=3)
    axes[0].set_title(f"{os.path.basename(flight)} (seed {seed}, streaming RLS; dashed: end of the 2 s start-up)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_windup(out_dir: str, path: str, flight: str = None, seed: int = 0):
    """One RLS run over a whole 20 s training flight, both bases: force prediction error (deployed RLS and
    with P re-symmetrized) and the relative asymmetry of P, which grows as lam^-k until the RLS diverges."""
    import matplotlib.pyplot as plt
    flight = flight or SPLITS["train"][0]
    X, Y = load_flight(flight)
    t = np.arange(len(X)) * DT
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
    for b in BASES:
        pkg, net = load_checkpoint(model_path(out_dir, b, seed))
        phi = batch_phi(pkg, net, X)
        for symmetric in (False, True):
            a = np.array(pkg["a0"], float); P = np.eye(phi.shape[1]) * P0
            err, asym = np.zeros(len(X)), np.zeros(len(X))
            for k in range(len(X)):
                pred = phi[k] @ a
                err[k] = np.linalg.norm(pred[:3] - Y[k, :3])
                a, P = rls_update(a, P, phi[k], Y[k], LAM_FF, symmetric)
                asym[k] = np.abs(P - P.T).max() / np.abs(P).max()
            if symmetric:
                axes[0].semilogy(t, np.maximum(err, 1e-2), color=COLORS[b], lw=0.8, alpha=0.6, ls="--",
                                 label=f"{b.upper()} basis, symmetrized P (not deployed)")
            else:
                axes[0].semilogy(t, np.maximum(err, 1e-2), color=COLORS[b], lw=1.2, label=f"{b.upper()} basis, deployed RLS")
                axes[1].semilogy(t, np.maximum(asym, 1e-18), color=COLORS[b], lw=1.5, label=f"{b.upper()} basis")
    axes[1].semilogy(t, 1e-16 * LAM_FF ** -(t / DT), color="#666666", lw=1, ls=":", label="1e-16 · λ^-k")
    axes[0].set_ylabel("|force error| [N]"); axes[1].set_ylabel("max |P - Pᵀ| / max |P|")
    axes[1].legend(frameon=False, ncol=3)
    axes[1].set_xlabel("t [s]"); axes[0].legend(frameon=False, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title(f"One RLS run (λ = {LAM_FF}, P0 = {P0:g} I) over {os.path.basename(flight)}")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_all(out_dir: str = DEFAULT_OUT_DIR):
    with open(os.path.join(out_dir, "results.json")) as fh:
        results = json.load(fh)
    plot_rmse(results, os.path.join(out_dir, "fig_rmse_by_split.png"))
    plot_lam_sweep(results, os.path.join(out_dir, "fig_lam_sweep.png"))
    plot_timeseries(out_dir, os.path.join(out_dir, "fig_timeseries_x9.png"))
    plot_windup(out_dir, os.path.join(out_dir, "fig_rls_windup.png"))
    print(summarize(results))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "evaluate", "plot"])
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--bases", nargs="+", default=list(BASES), choices=list(BASES))
    args = ap.parse_args()
    if args.command == "train":
        train(args.out_dir, args.seeds, args.bases)
    elif args.command == "evaluate":
        print(summarize(evaluate(args.out_dir)))
    else:
        plot_all(args.out_dir)
