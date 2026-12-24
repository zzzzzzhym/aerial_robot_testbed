"""Training for the WIBA (Wind-magnitude-Invariant Bilinear Adaptation) disturbance model (phi/a split) -- production.

Builds the two kernel groups and fits them jointly, then saves a checkpoint consumable by
learning/wiba_model.py:WIBAEstimator (which runs the phi basis + online RLS):

  phi-net (DEPLOYED)  : WIBANet -- flattened-window ResMLP (basis="gru": a GRU over the same window) over magnitude-FREE features,
                        all in the body frame (q, R^T v, sensed_omega, rotor speed, body-z kinematic induced
                        velocity, flow direction of R^T(wind - v)). Shared with inference via
                        wiba_model.basis_frame_from_fields.
  a-net   (TRAINING)  : CoefficientNet -- a hypernetwork mapping the relative-wind SPEED |R^T(wind - v)| (the
                        magnitude of the flow whose direction phi sees) to the coefficient matrix a in R^{(K+1)x3}. It forces phi
                        to become wind-invariant, then is DISCARDED: at inference a is recovered
                        on-the-fly by RLS. (Wind DIRECTION already lives in phi, so a-net input is 1-D.)

d = [phi(state); 1] @ a.  Checkpoint saves ONLY phi + normalization + an a0 prior (mean per-condition
least-squares a), since the a-net is not deployed.

Labels (body frame) select what d is: ("force",) -- the original force model; ("force", "torque") --
v1, ONE shared phi for force and torque, a in R^{(K+1)x6}; ("torque",) -- v2, a separate torque basis on the
same 21 features. No label term (body angular acceleration, previous control torque) is a basis input: the net
would reconstruct the measured torque instead of predicting it. The torque label is written by
learning.signal_post_processing (torque columns). The loss and the model
selection use per-axis normalized errors so force (N) and torque (N m) are weighted alike.

Run (from repo root):
    python -m learning.wiba_trainer                 # force-only (original)
    python -m learning.wiba_trainer shared          # v1: force + torque on one phi
    python -m learning.wiba_trainer torque          # v2: torque-only phi with extra inputs
    python -m learning.wiba_trainer shared --basis gru   # v1 with a GRU basis (Step-5 ablation)
"""
import sys
import glob
import os
from ast import literal_eval

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from learning.wiba_model import WIBANet, BASIS_FRAME_DIM, quat_to_R, relative_wind_body

torch.set_default_dtype(torch.float32)

# K = 3 learned functions (+ the constant = 4, as DAIML's 3 + bias): at the same adaptive gain (output-space observer)
# K = 16 flew no better in CFD free space and fan gusts, and with 17 coefficients the same per-coefficient observer
# setting gave 2.5-3x DAIML's adaptive gain (claude/cfd_sim_env_setup/WORKLOG.md 9.5-9.7).
WINDOW, K, WIDTH, BLOCKS = 10, 3, 256, 3
GRU_HIDDEN, GRU_LAYERS = 220, 2   # basis="gru": 2 x 220 matches the 3 x 256 ResMLP in size (~0.455 M params, 21-dim frames)
VAL_FRAC = 0.15
DEV = torch.device("cpu")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_TRAIN = os.path.join(REPO, "data", "training", "wind_free_space_training_cfd_our_proposal")
DEFAULT_OUT = os.path.join(REPO, "learning", "model", "wind_free_space_our_proposal_wiba_force.pth")
LABEL_COLUMNS = {"force": "f_disturb_sensed_raw", "torque": "torque_disturb_sensed_raw"}


def _col(df, n):
    v = df[n]
    return np.array(v.apply(literal_eval).to_list()) if isinstance(v.iloc[0], str) else np.array(v.to_list())


def basis_features(df: pd.DataFrame) -> np.ndarray:
    """VECTORIZED magnitude-free per-frame features, identical layout to
    wiba_model.basis_frame_from_fields, every vector in the BODY frame (R = body->world from q):
    q(4), R^T v(3), sensed_omega(3), rotor speeds(4), (R^T v_i_r)_z(4), flow direction(3) = 21.

    v_i is the KINEMATIC induced velocity (sensed_wind - local_wind + rotor_velocity), body z only: in-domain
    even at an OOD background wind and computable online with no lookup table. The flow DIRECTION is the
    unit oncoming wind felt by the body, R^T(wind - v) (magnitude dropped)."""
    q = _col(df, "q"); v = _col(df, "v"); om = _col(df, "sensed_omega")
    Rt = np.transpose(quat_to_R(q), (0, 2, 1))                                        # world -> body
    spd = np.stack([_col(df, f"rotor_{r}_rotation_spd").reshape(-1) for r in range(4)], 1)
    vi_z = np.stack([np.einsum("nij,nj->ni", Rt, _col(df, f"rotor_{r}_sensed_wind_velocity")
                               - _col(df, f"rotor_{r}_local_wind_velocity")
                               + _col(df, f"rotor_{r}_velocity"))[:, 2] for r in range(4)], 1)   # [N,4]
    rel = relative_wind_body(q, _col(df, "rotor_0_local_wind_velocity"), v)
    direction = rel / (np.linalg.norm(rel, axis=1, keepdims=True) + 1e-6)
    X = np.concatenate([q, np.einsum("nij,nj->ni", Rt, v), om, spd, vi_z, direction], 1)
    assert X.shape[1] == BASIS_FRAME_DIM, (X.shape[1], BASIS_FRAME_DIM)
    return X


def frame_features(df: pd.DataFrame, extra_fields=()) -> np.ndarray:
    """VECTORIZED per-frame features, identical layout to wiba_model.frame_from_fields:
    the 21 basis features, then each extra field (name, dims) in order."""
    cols = [basis_features(df)]
    for name, dims in extra_fields:
        x = _col(df, name)
        x = x.reshape(len(df), -1)
        cols.append(x if dims is None else x[:, list(dims)])
    return np.concatenate(cols, 1)


def label_values(df: pd.DataFrame, labels) -> np.ndarray:
    """Stacked label columns in labels order, e.g. ("force", "torque") -> [N, 6]."""
    return np.concatenate([_col(df, LABEL_COLUMNS[name]).reshape(len(df), -1) for name in labels], 1)


def wind_magnitude(df: pd.DataFrame) -> np.ndarray:
    """a-net input: speed of the oncoming wind felt by the body, |R^T(wind - v)| -- the magnitude of the
    same body-frame relative wind whose direction is a basis feature (varies with the flight speed)."""
    rel = relative_wind_body(_col(df, "q"), _col(df, "rotor_0_local_wind_velocity"), _col(df, "v"))
    return np.linalg.norm(rel, axis=1, keepdims=True)


class CoefficientNet(nn.Module):
    """a-net: wind magnitude -> coefficient matrix a in R^{(K+1)x n_out}. Discarded at inference."""
    def __init__(self, cin: int = 1, k: int = K, n_out: int = 3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cin, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                                 nn.Linear(64, (k + 1) * n_out))
        self.k = k; self.n_out = n_out

    def forward(self, c):
        return self.net(c).reshape(len(c), self.k + 1, self.n_out)


class _Std:
    def __init__(s, X): s.m = X.mean(0); d = X.std(0); d[d < 1e-6] = 1; s.s = 1 / d
    def f(s, X): return (X - s.m) * s.s


def _windowize(X, Y, w):
    idx = np.arange(w - 1, len(X))
    return np.stack([X[i - w + 1:i + 1].reshape(-1) for i in idx], 0), Y[idx], idx


def _load(files, labels=("force",), extra_fields=()):
    Xs, Cs, Ys, spans = [], [], [], []
    off = 0
    for f in files:
        df = pd.read_csv(f)
        X = frame_features(df, extra_fields); Y = label_values(df, labels); C = wind_magnitude(df)
        Xw, Yw, idx = _windowize(X, Y, WINDOW); Cw = C[idx]
        spans.append((off, len(Xw))); off += len(Xw)
        Xs.append(Xw); Cs.append(Cw); Ys.append(Yw)
    return np.concatenate(Xs), np.concatenate(Cs), np.concatenate(Ys), spans


def split_indices(spans, val_mode: str = "random", val_frac: float = VAL_FRAC, seed: int = 0):
    """(train, val) window indices. "random": a random val_frac of all windows (the original split;
    overlapping windows put near-copies of val samples in train). "block": the last val_frac of every
    file's windows (a time block the basis never sees -- an honest in-domain hold-out)."""
    n = sum(n_ for _, n_ in spans)
    if val_mode == "random":
        perm = np.random.default_rng(seed).permutation(n); nv = int(val_frac * n)
        return perm[nv:], perm[:nv]
    if val_mode == "block":
        tr, va = [], []
        for s, n_ in spans:
            nv = int(val_frac * n_)
            tr.append(np.arange(s, s + n_ - nv)); va.append(np.arange(s + n_ - nv, s + n_))
        return np.concatenate(tr), np.concatenate(va)
    raise ValueError(f"val_mode must be 'random' or 'block', got {val_mode!r}")


def train_and_save(train_dir: str = DEFAULT_TRAIN, out_path: str = DEFAULT_OUT,
                   seeds=(0, 1, 2), epochs: int = 250, verbose: bool = True,
                   labels=("force",), extra_fields=(), basis: str = "mlp", val_mode: str = "random"):
    """Train the phi/a split on every CSV in train_dir; save the best-val phi basis checkpoint.
    labels: outputs of the basis (see module doc); extra_fields: per-frame inputs appended to the
    21 basis features. Force-only keeps the original selection metric (physical RMSE in N); with
    torque the metric is the per-axis normalized RMSE (N and N m are not commensurable).
    basis: "mlp" (ResMLP over the flattened window, default) or "gru" (GRU over the window frames);
    everything else (features, normalization, a-net, loss, split, selection) is identical.
    val_mode: "random" (default, original) or "block" (see split_indices)."""
    labels = tuple(labels); extra_fields = [(name, list(dims) if dims is not None else None)
                                             for name, dims in extra_fields]
    files = sorted(glob.glob(os.path.join(train_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"no training CSVs in {train_dir}")
    Xtr, Ctr, Ytr, spans = _load(files, labels, extra_fields)
    n_out = Ytr.shape[1]
    frame_dim = Xtr.shape[1] // WINDOW
    is_force_only = labels == ("force",)
    tr, va = split_indices(spans, val_mode)
    fit = slice(None) if val_mode == "random" else tr    # block split: statistics from training windows only
    xs = _Std(Xtr[fit]); ys_sc = Ytr[fit].std(0); ys_sc[ys_sc < 1e-6] = 1
    cs = _Std(Ctr[fit])
    T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    Xt, Ct, Yt = T(xs.f(Xtr[tr])), T(cs.f(Ctr[tr])), T(Ytr[tr])
    Xv, Cv, Yv = T(xs.f(Xtr[va])), T(cs.f(Ctr[va])), Ytr[va]
    Xall = T(xs.f(Xtr)); fsc = T(ys_sc)
    in_dim = WINDOW * frame_dim

    best_basis, best_val, best_seed = None, 1e9, None
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        basis_net = WIBANet(in_dim, K, width=WIDTH, blocks=BLOCKS, basis=basis, frame_dim=frame_dim,
                            gru_hidden=GRU_HIDDEN, gru_layers=GRU_LAYERS).float().to(DEV)
        # .float(): learning.model / trainer / validator set the global default tensor type to double on
        # import (e.g. via learning.signal_post_processing), which would otherwise make these nets float64
        anet = CoefficientNet(Ct.shape[1], K, n_out).float().to(DEV)
        opt = torch.optim.Adam(list(basis_net.parameters()) + list(anet.parameters()), 5e-4, weight_decay=1e-5)
        crit = nn.MSELoss(); best = 1e9; bstate = None; bad = 0
        for ep in range(epochs):
            basis_net.train(); anet.train(); pm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 1024):
                b = pm[i:i + 1024]; opt.zero_grad()
                fpred = torch.einsum("bk,bka->ba", basis_net(Xt[b]), anet(Ct[b]))
                loss = crit(fpred / fsc, Yt[b] / fsc); loss.backward(); opt.step()
            basis_net.eval(); anet.eval()
            with torch.no_grad():
                fv = torch.einsum("bk,bka->ba", basis_net(Xv), anet(Cv)).numpy()
            r = float(np.sqrt(np.mean((fv - Yv) ** 2))) if is_force_only else \
                float(np.sqrt(np.mean(((fv - Yv) / ys_sc) ** 2)))
            if r < best - 1e-4:
                best = r; bstate = {k_: v_.clone() for k_, v_ in basis_net.state_dict().items()}; bad = 0
            else:
                bad += 1
                if bad > 30:
                    break
        basis_net.load_state_dict(bstate); basis_net.eval()
        if verbose:
            print(f"  seed {sd}: in-dom joint val = {best:.3f}", flush=True)
        if best < best_val:
            best_val, best_basis, best_seed = best, basis_net, sd

    # a0 prior = mean per-condition least-squares a on the saved basis (physical units)
    with torch.no_grad():
        Phi_all = best_basis(Xall).numpy()
    is_train = np.ones(len(Xtr), bool)                             # random split: all windows (original)
    if val_mode == "block":                                        # block split: training windows only
        is_train[:] = False; is_train[tr] = True
    a0 = np.mean([np.linalg.lstsq(Phi_all[s:s + n][is_train[s:s + n]], Ytr[s:s + n][is_train[s:s + n]],
                                  rcond=None)[0] for s, n in spans], 0)

    pkg = {
        "net": best_basis.state_dict(),
        "x_mean": xs.m.astype(np.float32), "x_scale": xs.s.astype(np.float32),
        "a0": a0.astype(np.float32),
        "window": WINDOW, "K": K, "frame_dim": frame_dim, "width": WIDTH, "blocks": BLOCKS,
        "labels": list(labels), "extra_fields": extra_fields,
        "label_scale": ys_sc.astype(np.float32), "label_mean": Ytr[fit].mean(0).astype(np.float32),
        "basis": basis, "gru_hidden": GRU_HIDDEN, "gru_layers": GRU_LAYERS,
        "val_mode": val_mode, "val_frac": VAL_FRAC, "val_metric": best_val, "seed": best_seed,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(pkg, out_path)
    if verbose:
        print(f"saved {out_path}  (best-val seed {best_seed}, val={best_val:.3f}, K={K}, window={WINDOW}, "
              f"labels={labels}, basis={basis}, val_mode={val_mode})")
    return out_path


VARIANTS = {
    "force":  dict(labels=("force",), extra_fields=(), out="wind_free_space_our_proposal_wiba_force.pth"),
    "shared": dict(labels=("force", "torque"), extra_fields=(), out="wind_free_space_our_proposal_wiba_shared.pth"),
    "torque": dict(labels=("torque",), extra_fields=(), out="wind_free_space_our_proposal_wiba_torque.pth"),
}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Train a WIBA basis (see module doc).")
    ap.add_argument("variant", nargs="?", default="force", choices=sorted(VARIANTS))
    ap.add_argument("--basis", default="mlp", choices=["mlp", "gru"],
                    help="basis network (default mlp); gru saves to <name>_gru.pth")
    args = ap.parse_args()
    variant = VARIANTS[args.variant]
    out = variant["out"] if args.basis == "mlp" else variant["out"].replace(".pth", "_gru.pth")
    train_and_save(out_path=os.path.join(REPO, "learning", "model", out),
                   labels=variant["labels"], extra_fields=variant["extra_fields"], basis=args.basis)
