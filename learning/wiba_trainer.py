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

The training also runs as a pipeline of learning/training_manager.py like the other models
(PipelineFactory(ModelArchitecture.WIBA) for force + torque, WIBA_FORCE for force only; adapters in
pipeline_adapters/wiba_adapters.py): WibaDataFactory -> WibaNetFactory -> WibaTrainer (+ WibaEvaluator) -> checkpoint.
The nets are built and trained in float32 inside the module; torch's global default dtype is not changed.
"""
import contextlib
import sys
import glob
import os
from ast import literal_eval

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from learning.wiba_model import WIBANet, BASIS_FRAME_DIM, quat_to_R, relative_wind_body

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


@contextlib.contextmanager
def _float32_default():
    """torch's default dtype float32 inside the block only. WIBA builds and trains its nets in float32 (as it did when
    this module set the global default on import); learning.model / trainer / validator set double on import, so
    the global default is left untouched for them (the pipeline imports this module next to the DAIML trainer)."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


# ---------------------------------------------------------------------------------------------------------------------
# Pipeline parts (learning/training_manager.py, ModelArchitecture.WIBA / WIBA_FORCE, pipeline_adapters/wiba_adapters.py):
# data factory -> net factory -> trainer (+ evaluator for the in-run validation) -> saver. train_and_save composes the
# same parts directly; both give the same checkpoint.
# ---------------------------------------------------------------------------------------------------------------------
class WibaData:
    """Windowed features / labels of a set of training CSVs with the split and the normalization."""
    def __init__(self, files, labels=("force",), extra_fields=(), val_mode: str = "random"):
        self.files, self.labels, self.val_mode = list(files), tuple(labels), val_mode
        self.extra_fields = [(name, list(dims) if dims is not None else None) for name, dims in extra_fields]
        if not self.files:
            raise FileNotFoundError("no training CSVs")
        self.X, self.C, self.Y, self.spans = _load(self.files, self.labels, self.extra_fields)
        self.n_out = self.Y.shape[1]
        self.frame_dim = self.X.shape[1] // WINDOW
        self.in_dim = WINDOW * self.frame_dim
        self.is_force_only = self.labels == ("force",)
        self.tr, self.va = split_indices(self.spans, val_mode)
        fit = slice(None) if val_mode == "random" else self.tr    # block split: statistics from training windows only
        self.xs = _Std(self.X[fit]); self.ys_sc = self.Y[fit].std(0); self.ys_sc[self.ys_sc < 1e-6] = 1
        self.cs = _Std(self.C[fit])
        self.label_mean = self.Y[fit].mean(0)
        T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        self.Xt, self.Ct, self.Yt = T(self.xs.f(self.X[self.tr])), T(self.cs.f(self.C[self.tr])), T(self.Y[self.tr])
        self.Xv, self.Cv, self.Yv = T(self.xs.f(self.X[self.va])), T(self.cs.f(self.C[self.va])), self.Y[self.va]
        self.Xall = T(self.xs.f(self.X)); self.fsc = T(self.ys_sc)


class WibaDataFactory:
    """Data factory of the pipeline: data menu (paths relative to data/training, as data_factory.generate_data_list
    gives) -> WibaData."""
    def __init__(self, labels=("force",), extra_fields=(), val_mode: str = "random"):
        self.labels, self.extra_fields, self.val_mode = tuple(labels), list(extra_fields), val_mode

    @staticmethod
    def get_path_to_data_file(file_name: str) -> str:
        return file_name if os.path.isabs(file_name) else os.path.join(REPO, "data", "training", file_name)

    def prepare(self, data_menu) -> WibaData:
        return WibaData(sorted(self.get_path_to_data_file(f) for f in data_menu), self.labels, self.extra_fields,
                        self.val_mode)


class WibaNetFactory:
    """phi-net (WIBANet, deployed) and the training-only a-net (CoefficientNet) for one seed."""
    def __init__(self, in_dim: int, frame_dim: int, n_out: int, cin: int = 1, basis: str = "mlp"):
        self.in_dim, self.frame_dim, self.n_out, self.cin, self.basis = in_dim, frame_dim, n_out, cin, basis

    def generate_nets(self, seed: int):
        torch.manual_seed(seed); np.random.seed(seed)
        with _float32_default():
            basis_net = WIBANet(self.in_dim, K, width=WIDTH, blocks=BLOCKS, basis=self.basis, frame_dim=self.frame_dim,
                                gru_hidden=GRU_HIDDEN, gru_layers=GRU_LAYERS).float().to(DEV)
            anet = CoefficientNet(self.cin, K, self.n_out).float().to(DEV)
        return basis_net, anet

    def generate_self_config(self) -> dict:
        return {"window": WINDOW, "K": K, "frame_dim": self.frame_dim, "width": WIDTH, "blocks": BLOCKS,
                "basis": self.basis, "gru_hidden": GRU_HIDDEN, "gru_layers": GRU_LAYERS}


class WibaEvaluator:
    """Validation of the phi/a split: in-run joint validation on the held-out windows (physical RMSE for force only,
    per-axis normalized RMSE otherwise), and the test of a saved basis on other flights (per-file least-squares a,
    i.e. the best constant adaptation per condition, as DaimlEvaluator)."""
    def __init__(self, data: WibaData = None):
        self.data = data

    def callback_validation(self, basis_net, anet) -> float:
        d = self.data
        basis_net.eval(); anet.eval()
        with torch.no_grad():
            fv = torch.einsum("bk,bka->ba", basis_net(d.Xv), anet(d.Cv)).numpy()
        return float(np.sqrt(np.mean((fv - d.Yv) ** 2))) if d.is_force_only else \
            float(np.sqrt(np.mean(((fv - d.Yv) / d.ys_sc) ** 2)))

    @staticmethod
    def test_model(pkg: dict, files, verbose: bool = True) -> dict:
        """{file: per-axis RMSE} of [phi; 1] a with a = lstsq per file, plus "mean" (over files)."""
        from learning.wiba_model import make_wiba_net
        net = make_wiba_net(pkg); net.load_state_dict(pkg["net"]); net.float(); net.eval()
        out = {}
        for f in sorted(files):
            df = pd.read_csv(f)
            X = frame_features(df, pkg.get("extra_fields", ())); Y = label_values(df, pkg["labels"])
            Xw, Yw, _ = _windowize(X, Y, int(pkg["window"]))
            with torch.no_grad():
                phi = net(torch.from_numpy(((Xw - pkg["x_mean"]) * pkg["x_scale"]).astype(np.float32))).numpy()
            a, *_ = np.linalg.lstsq(phi, Yw, rcond=None)
            out[os.path.basename(f)] = np.sqrt(np.mean((Yw - phi @ a) ** 2, 0))
            if verbose:
                print(f"  {os.path.basename(f)}: RMSE per axis {np.round(out[os.path.basename(f)], 3).tolist()}")
        out["mean"] = np.mean([v for k, v in out.items()], 0)
        return out


class WibaTrainer:
    """Joint training of phi-net and a-net over the seeds; keeps the basis with the best in-run validation."""
    def __init__(self, data: WibaData, net_factory: WibaNetFactory, in_run_validate, seeds=(0, 1, 2),
                 epochs: int = 250, verbose: bool = True):
        self.data, self.net_factory, self.validate = data, net_factory, in_run_validate
        self.seeds, self.epochs, self.verbose = tuple(seeds), epochs, verbose
        self.best_basis, self.best_val, self.best_seed = None, 1e9, None
        self.val_history = {}        # seed -> in-run validation per epoch

    def train_model(self):
        d = self.data
        for sd in self.seeds:
            basis_net, anet = self.net_factory.generate_nets(sd)
            with _float32_default():
                best, bstate = self._train_one(sd, basis_net, anet)
            basis_net.load_state_dict(bstate); basis_net.eval()
            if self.verbose:
                print(f"  seed {sd}: in-dom joint val = {best:.3f}", flush=True)
            if best < self.best_val:
                self.best_val, self.best_basis, self.best_seed = best, basis_net, sd
        return self.best_basis

    def _train_one(self, sd, basis_net, anet):
        d = self.data
        opt = torch.optim.Adam(list(basis_net.parameters()) + list(anet.parameters()), 5e-4, weight_decay=1e-5)
        crit = nn.MSELoss(); best = 1e9; bstate = None; bad = 0
        history = self.val_history[sd] = []
        for ep in range(self.epochs):
            basis_net.train(); anet.train(); pm = torch.randperm(len(d.Xt))
            for i in range(0, len(d.Xt), 1024):
                b = pm[i:i + 1024]; opt.zero_grad()
                fpred = torch.einsum("bk,bka->ba", basis_net(d.Xt[b]), anet(d.Ct[b]))
                loss = crit(fpred / d.fsc, d.Yt[b] / d.fsc); loss.backward(); opt.step()
            r = self.validate(basis_net, anet)
            history.append(r)
            if r < best - 1e-4:
                best = r; bstate = {k_: v_.clone() for k_, v_ in basis_net.state_dict().items()}; bad = 0
            else:
                bad += 1
                if bad > 30:
                    break
        return best, bstate

    def plot_loss(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for sd, h in self.val_history.items():
            ax.plot(h, label=f"seed {sd}")
        ax.set_xlabel("epoch"); ax.set_ylabel("in-run validation"); ax.set_yscale("log"); ax.legend(frameon=False)
        ax.set_title("WIBA phi/a training"); fig.tight_layout()
        return fig


def make_checkpoint(data: WibaData, net_factory: WibaNetFactory, trainer: WibaTrainer) -> dict:
    """Checkpoint of the best basis: phi + normalization + the a0 prior (mean per-condition least-squares a on the
    saved basis, physical units); the a-net is not saved."""
    with torch.no_grad():
        Phi_all = trainer.best_basis(data.Xall).numpy()
    is_train = np.ones(len(data.X), bool)                         # random split: all windows (original)
    if data.val_mode == "block":                                   # block split: training windows only
        is_train[:] = False; is_train[data.tr] = True
    a0 = np.mean([np.linalg.lstsq(Phi_all[s:s + n][is_train[s:s + n]], data.Y[s:s + n][is_train[s:s + n]],
                                  rcond=None)[0] for s, n in data.spans], 0)
    return {
        "net": trainer.best_basis.state_dict(),
        "x_mean": data.xs.m.astype(np.float32), "x_scale": data.xs.s.astype(np.float32),
        "a0": a0.astype(np.float32),
        "window": WINDOW, "K": K, "frame_dim": data.frame_dim, "width": WIDTH, "blocks": BLOCKS,
        "labels": list(data.labels), "extra_fields": data.extra_fields,
        "label_scale": data.ys_sc.astype(np.float32), "label_mean": data.label_mean.astype(np.float32),
        "basis": net_factory.basis, "gru_hidden": GRU_HIDDEN, "gru_layers": GRU_LAYERS,
        "val_mode": data.val_mode, "val_frac": VAL_FRAC, "val_metric": trainer.best_val, "seed": trainer.best_seed,
    }


def save_checkpoint(pkg: dict, out_path: str, verbose: bool = True) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(pkg, out_path)
    if verbose:
        print(f"saved {out_path}  (best-val seed {pkg['seed']}, val={pkg['val_metric']:.3f}, K={pkg['K']}, "
              f"window={pkg['window']}, labels={tuple(pkg['labels'])}, basis={pkg['basis']}, val_mode={pkg['val_mode']})")
    return out_path


def model_path(name: str) -> str:
    """learning/model/<name>.pth (name without extension, as the other model savers)."""
    return os.path.join(REPO, "learning", "model", name if name.endswith(".pth") else name + ".pth")


def train_and_save(train_dir: str = DEFAULT_TRAIN, out_path: str = DEFAULT_OUT,
                   seeds=(0, 1, 2), epochs: int = 250, verbose: bool = True,
                   labels=("force",), extra_fields=(), basis: str = "mlp", val_mode: str = "random"):
    """Train the phi/a split on every CSV in train_dir; save the best-val phi basis checkpoint.
    labels: outputs of the basis (see module doc); extra_fields: per-frame inputs appended to the
    21 basis features. Force-only keeps the original selection metric (physical RMSE in N); with
    torque the metric is the per-axis normalized RMSE (N and N m are not commensurable).
    basis: "mlp" (ResMLP over the flattened window, default) or "gru" (GRU over the window frames);
    everything else (features, normalization, a-net, loss, split, selection) is identical.
    val_mode: "random" (default, original) or "block" (see split_indices).
    The same parts as the training pipeline (training_manager.ModelArchitecture.WIBA), composed directly."""
    files = sorted(glob.glob(os.path.join(train_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"no training CSVs in {train_dir}")
    data = WibaData(files, labels, extra_fields, val_mode)
    nets = WibaNetFactory(data.in_dim, data.frame_dim, data.n_out, data.Ct.shape[1], basis)
    trainer = WibaTrainer(data, nets, WibaEvaluator(data).callback_validation, seeds, epochs, verbose)
    trainer.train_model()
    return save_checkpoint(make_checkpoint(data, nets, trainer), out_path, verbose)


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
