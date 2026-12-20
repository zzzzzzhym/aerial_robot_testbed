"""WIBA (Wind-magnitude-Invariant Bilinear Adaptation) -- deployable disturbance handler, WIBANet basis.
Isolates the wind MAGNITUDE so it is never a deployed-network input, and recovers its effect ON-THE-FLY.

    d = [phi(state); 1] @ a        (d = force, force+torque, or torque -- see "labels" below)

  - phi(state): a flattened-window ResMLP basis (default; "basis": "gru" in the checkpoint selects a
    GRU over the same window, the Step-5 ablation), DEPLOYED. Its inputs are ONLY in-domain,
    magnitude-FREE features, every vector in the BODY frame -- quaternion, body velocity R^T v, sensed
    body rate, rotor speeds, the body-z rotor INDUCED velocity (R^T v_i)_z with v_i = sensed_wind -
    local_wind + rotor_velocity (in-domain even at an OOD background wind), and the flow DIRECTION
    unit(R^T(wind - v)) (the oncoming wind felt by the body) with NO magnitude. Because the network
    never sees the relative-wind magnitude, it never extrapolates -> no OOD collapse.
  - a in R^{(K+1)x3}: the per-axis coefficients that carry ALL the wind dependence. A separate
    hypernetwork (WindNet) produced `a` during training so phi would become a wind-invariant
    basis; that hypernetwork is DISCARDED at deployment. Online, `a` is recovered by causal
    recursive-least-squares on the measured disturbance -- exactly the knob that lets the handler
    track an out-of-domain wind a plain feed-forward net cannot predict.

This is the self-contained inference counterpart of claude/learning/experiments/step7_windnet.py
(best OOD result to date: ~1.11 N on the x=-9 run vs direct GRU 3.0-3.7, adaptive est 1.26, prior
NFG invariant-basis 1.68). Checkpoints are produced by
claude/learning/experiments/step7_train_deploy.py.

Streaming protocol (causal, no leakage): each tick assemble the magnitude-free feature frame,
push it on the window buffer, compute phi, PREDICT with the current `a`, then UPDATE `a` (and the
shared covariance P) from the measured disturbance via RLS with a forgetting factor.

Outputs ("labels" in the checkpoint, body frame): ("force",) -> a in R^{(K+1)x3};
("force", "torque") -> one shared phi, a in R^{(K+1)x6} (v1); ("torque",) -> a torque-only basis (v2),
whose frame may append extra per-frame fields ("extra_fields") after the 21 magnitude-free features
(none of the deployed variants uses any). Checkpoints without "labels" are force-only.
"""
import collections

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------------
# Feature construction (shared contract between training and deployment)
# ----------------------------------------------------------------------------------------------
# Per-frame magnitude-free feature layout (21 dims), in this fixed order, every vector in the BODY frame:
#   q(4) + v_body(3) + sensed_omega(3) + rotor_rotation_spd(4) + v_i_body_z(4 rotors x 1) + flow_direction(3)
BASIS_FRAME_DIM = 21
ROTORS = 4


def quat_to_R(q: np.ndarray) -> np.ndarray:
    """Rotation matrix body->world from a [w,x,y,z] quaternion. q: [...,4] -> R: [...,3,3]."""
    q = np.asarray(q, dtype=float)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - w * z); R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y); R[..., 2, 1] = 2 * (y * z + w * x); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def basis_frame_from_fields(field_values: dict) -> np.ndarray:
    """Build ONE magnitude-free feature frame [21] from a dict of raw controller fields.

    Required keys (value = array-like):
      q(4) [w,x,y,z] body->world, v(3) world, sensed_omega(3) body,
      rotor_{r}_rotation_spd (scalar), rotor_{r}_sensed_wind_velocity(3) world,
      rotor_{r}_local_wind_velocity(3) world, rotor_{r}_velocity(3) world   for r in 0..3
    Output (all vectors in the BODY frame, R = body->world from q):
      q, R^T v, sensed_omega, rotor speeds, (R^T v_i_r)_z per rotor, unit(R^T(wind - v)).
    The relative wind R^T(wind - v) enters only through its DIRECTION; its magnitude (relative_wind_speed,
    the training-only a-net input) never reaches the feature vector.
    """
    def g(name):
        return np.atleast_1d(np.asarray(field_values[name], dtype=float)).reshape(-1)

    q = g("q"); v = g("v"); om = g("sensed_omega")
    R = quat_to_R(q)                                   # body -> world
    spd = np.array([g(f"rotor_{r}_rotation_spd")[0] for r in range(ROTORS)])
    vi_z = np.empty(ROTORS)
    for r in range(ROTORS):
        sw = g(f"rotor_{r}_sensed_wind_velocity")
        lw = g(f"rotor_{r}_local_wind_velocity")
        rv = g(f"rotor_{r}_velocity")
        vi_z[r] = (R.T @ (sw - lw + rv))[2]           # induced velocity, body z (in-domain at OOD wind)
    rel = relative_wind_body(q, g("rotor_0_local_wind_velocity"), v)
    direction = rel / (np.linalg.norm(rel) + 1e-6)    # DIRECTION only, magnitude dropped
    return np.concatenate([q, R.T @ v, om, spd, vi_z, direction])


def relative_wind_body(q, wind, v) -> np.ndarray:
    """Oncoming wind felt by the body, R^T (wind - v) (body frame): background wind minus ego velocity,
    without the rotor inflow. Its direction is a basis feature; its magnitude is the a-net input.
    Vectorized: q [...,4], wind [...,3] (world), v [...,3] (world) -> [...,3]."""
    R = quat_to_R(q)
    return np.einsum("...ji,...j->...i", R, np.asarray(wind, float) - np.asarray(v, float))


def frame_from_fields(field_values: dict, extra_fields=()) -> np.ndarray:
    """Per-frame feature vector: the 21 magnitude-free basis features, then each extra field
    (name, dims) in order -- dims None = scalar, else the listed components."""
    cols = [basis_frame_from_fields(field_values)]
    for name, dims in extra_fields:
        val = np.atleast_1d(np.asarray(field_values[name], dtype=float)).reshape(-1)
        cols.append(val if dims is None else val[list(dims)])
    return np.concatenate(cols)


LABEL_DIMS = {"force": 3, "torque": 3}


# ----------------------------------------------------------------------------------------------
# Deployed basis network (flattened window -> K-dim basis with an appended bias column)
# ----------------------------------------------------------------------------------------------
class _ResMLP(nn.Module):
    """Residual-block MLP (LayerNorm + SiLU). Mirrors the training architecture
    (claude/learning/experiments/models.py:ResMLP) so a checkpoint loads exactly."""
    def __init__(self, din, dout, width=256, blocks=3):
        super().__init__()
        self.inp = nn.Linear(din, width)
        self.blocks = nn.ModuleList()
        for _ in range(blocks):
            self.blocks.append(nn.ModuleDict({
                "ln": nn.LayerNorm(width),
                "fc1": nn.Linear(width, width),
                "fc2": nn.Linear(width, width),
                "drop": nn.Dropout(0.0),
            }))
        self.out_ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, dout)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            z = b["ln"](h)
            z = F.silu(b["fc1"](z))
            z = b["drop"](z)
            z = b["fc2"](z)
            h = h + z
        return self.out(self.out_ln(h))


class _WindowGRU(nn.Module):
    """GRU over the window frames (oldest first) -> LayerNorm(last hidden) -> Linear -> dout.
    Takes the SAME flattened, normalized window as _ResMLP and reshapes it to [N, window, frame_dim],
    so normalization, features and the streaming buffer are shared with the MLP basis."""
    def __init__(self, frame_dim, dout, hidden=220, layers=2):
        super().__init__()
        self.frame_dim = frame_dim
        self.gru = nn.GRU(frame_dim, hidden, num_layers=layers, batch_first=True)
        self.out_ln = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, dout)

    def forward(self, x):
        seq = x.reshape(len(x), -1, self.frame_dim)    # flattened window is frame-major, oldest first
        h, _ = self.gru(seq)
        return self.out(self.out_ln(h[:, -1]))


BASIS_TYPES = ("mlp", "gru")


class WIBANet(nn.Module):
    """Window -> phi(state) in R^K with a bias column appended -> [N, K+1].

    basis = "mlp" (default): ResMLP over the flattened window (width, blocks).
    basis = "gru": GRU over the window frames (frame_dim, gru_hidden, gru_layers); same input and output."""
    def __init__(self, in_dim: int, k: int, width: int = 256, blocks: int = 3, basis: str = "mlp",
                 frame_dim: int = None, gru_hidden: int = 220, gru_layers: int = 2):
        super().__init__()
        if basis == "mlp":
            self.net = _ResMLP(in_dim, k, width=width, blocks=blocks)
        elif basis == "gru":
            if frame_dim is None or in_dim % frame_dim:
                raise ValueError(f"gru basis needs frame_dim dividing in_dim ({in_dim}), got {frame_dim}")
            self.net = _WindowGRU(frame_dim, k, hidden=gru_hidden, layers=gru_layers)
        else:
            raise ValueError(f"basis must be one of {BASIS_TYPES}, got {basis!r}")
        self.k = k
        self.basis = basis

    def forward(self, x):                             # [N, window*frame_dim] -> [N, K+1]
        phi = self.net(x)
        return torch.cat([phi, torch.ones(len(x), 1, device=x.device, dtype=x.dtype)], dim=1)


def make_wiba_net(pkg: dict) -> WIBANet:
    """WIBANet with the architecture recorded in a checkpoint (no "basis" key = the MLP basis)."""
    window, frame_dim = int(pkg["window"]), int(pkg["frame_dim"])
    return WIBANet(window * frame_dim, int(pkg["K"]),
                   width=int(pkg.get("width", 256)), blocks=int(pkg.get("blocks", 3)),
                   basis=pkg.get("basis", "mlp"), frame_dim=frame_dim,
                   gru_hidden=int(pkg.get("gru_hidden", 220)), gru_layers=int(pkg.get("gru_layers", 2)))


# ----------------------------------------------------------------------------------------------
# Streaming estimator
# ----------------------------------------------------------------------------------------------
class WIBAEstimator:
    """Streaming WIBA basis + online-RLS disturbance estimator (physical units: force N, torque N m).

    lam_ff : RLS forgetting factor in (0,1]; <1 tracks a drifting (OOD) wind, =1 is pure RLS.
    p0     : initial covariance scale (P0 = I*p0). Larger p0 = weaker trust in the prior a0.
    add_torque_on_basis : for a checkpoint without torque, append 3 torque columns on the same
                 basis (zero prior, fitted online) so the estimator still reports a torque.

    noise : None (default) = the RLS above. {"force": (q, r), "torque": (q, r)} = Kalman form instead, the
                 random-walk model DAIML's adaptation uses: a drifts by N(0, q I) per step, the measurement has noise
                 variance r; one covariance per label group (force and torque have different noise), no forgetting
                 factor, so P stays bounded when phi is not exciting. Bandwidth is set by q / r.

    The RLS here uses a single covariance P shared across all output axes with a per-axis
    coefficient column a[:,axis]. Because phi, lam and P0 are identical across axes, this is
    numerically identical to running independent per-axis RLS filters (the experiment form), and
    adding output columns never changes the existing ones.
    """
    noise = None   # Kalman (q, r) per label, set in __init__; None = RLS (class default for instances built without __init__)

    def __init__(self, ckpt_path: str, lam_ff: float = 0.98, p0: float = 10.0,
                 use_prior: bool = True, add_torque_on_basis: bool = False, noise: dict = None):
        pkg = torch.load(ckpt_path, map_location="cpu")
        self.window = int(pkg["window"]); self.K = int(pkg["K"])
        self.frame_dim = int(pkg["frame_dim"])
        self.extra_fields = [(name, dims) for name, dims in pkg.get("extra_fields", [])]
        self.labels = tuple(pkg.get("labels", ("force",)))
        self.in_dim = self.window * self.frame_dim
        self.net = make_wiba_net(pkg)
        self.net.load_state_dict(pkg["net"]); self.net.float(); self.net.eval()
        self.x_mean = np.asarray(pkg["x_mean"], float)     # [window*frame_dim]
        self.x_scale = np.asarray(pkg["x_scale"], float)   # multiplicative (1/std)
        self.a0 = np.asarray(pkg["a0"], float)             # [K+1, n_outputs] physical-unit prior
        n_lab = self.a0.shape[1]
        # training-label statistics (labels order), the normalization of the DAIML-law observer; checkpoints saved
        # before label_mean was stored report mean 0
        self.label_mean = np.asarray(pkg.get("label_mean", np.zeros(n_lab)), float)
        self.label_std = np.asarray(pkg.get("label_scale", np.ones(n_lab)), float)
        if add_torque_on_basis and "torque" not in self.labels:
            self.labels = self.labels + ("torque",)
            self.a0 = np.hstack([self.a0, np.zeros((self.K + 1, LABEL_DIMS["torque"]))])
            self.label_mean = np.hstack([self.label_mean, np.zeros(LABEL_DIMS["torque"])])
            self.label_std = np.hstack([self.label_std, np.ones(LABEL_DIMS["torque"])])
        self.slices, start = {}, 0
        for name in self.labels:
            self.slices[name] = slice(start, start + LABEL_DIMS[name]); start += LABEL_DIMS[name]
        if self.a0.shape[1] != start:
            raise ValueError(f"a0 has {self.a0.shape[1]} columns, labels {self.labels} need {start}")
        self.lam_ff = float(lam_ff); self.p0 = float(p0)
        self.noise = None if noise is None else {name: (float(q), float(r)) for name, (q, r) in noise.items()}
        if self.noise is not None and set(self.noise) != set(self.labels):
            raise ValueError(f"noise needs one (q, r) per label {self.labels}, got {sorted(self.noise)}")
        self.use_prior = bool(use_prior)
        self.reset()

    def reset(self):
        self.a = self.a0.copy() if self.use_prior else np.zeros_like(self.a0)
        self.P = np.eye(self.K + 1) * self.p0
        self.P_group = {name: np.eye(self.K + 1) * self.p0 for name in self.labels}   # Kalman form only
        self.buffer = collections.deque(maxlen=self.window)
        self.pred = np.zeros(self.a0.shape[1])
        self._phi_cur = None

    def _phi(self, field_values: dict) -> np.ndarray:
        frame = frame_from_fields(field_values, self.extra_fields)
        if len(self.buffer) == 0:
            for _ in range(self.window):               # left-pad at startup
                self.buffer.append(frame)
        else:
            self.buffer.append(frame)
        win = np.concatenate(list(self.buffer))        # [window*frame_dim], trained-frame order
        xn = ((win - self.x_mean) * self.x_scale)[None]
        with torch.no_grad():
            return self.net(torch.from_numpy(xn).float()).numpy()[0]   # [K+1]

    def basis(self, field_values: dict) -> np.ndarray:
        """phi_tilde = [phi; 1] of this tick (advances the rolling window: call once per tick)."""
        self._phi_cur = self._phi(field_values)
        return self._phi_cur

    def predict(self, field_values: dict) -> np.ndarray:
        """Compute phi for this tick and return the physical prediction of all outputs (labels order)."""
        self.pred = self.basis(field_values) @ self.a            # a is already in physical units
        return self.pred

    def measurement_for_labels(self, measured_force=None, measured_torque=None) -> np.ndarray:
        """Stack the measurements in this estimator's labels order."""
        by_name = {"force": measured_force, "torque": measured_torque}
        return np.concatenate([np.asarray(by_name[name], float).reshape(-1)[:LABEL_DIMS[name]]
                               for name in self.labels])

    def adapt(self, measured) -> None:
        """RLS update of a (and shared P) from the measured disturbance for the last tick.
        measured: all outputs in labels order (for a force-only model: the 3 force components)."""
        phi = self._phi_cur
        y = np.asarray(measured, float).reshape(-1)[:self.a.shape[1]]
        if self.noise is not None:
            self._adapt_kalman(phi, y)
            return
        Pphi = self.P @ phi
        g = Pphi / (self.lam_ff + phi @ Pphi)
        err = y - phi @ self.a
        self.a = self.a + np.outer(g, err)
        self.P = (self.P - np.outer(g, Pphi)) / self.lam_ff

    def _adapt_kalman(self, phi: np.ndarray, y: np.ndarray) -> None:
        """Kalman update per label group: K = P phi / (phi^T P phi + r); a += K (y - phi^T a); P = (I - K phi^T) P + q I."""
        for name, sl in self.slices.items():
            q, r = self.noise[name]
            P = self.P_group[name]
            Pphi = P @ phi
            gain = Pphi / (phi @ Pphi + r)
            self.a[:, sl] = self.a[:, sl] + np.outer(gain, y[sl] - phi @ self.a[:, sl])
            P = P - np.outer(gain, Pphi)
            self.P_group[name] = 0.5 * (P + P.T) + q * np.eye(self.K + 1)

    def step(self, field_values: dict, measured=None) -> np.ndarray:
        """Causal step: predict with current a, then (if a measurement is given) adapt."""
        self.predict(field_values)
        if measured is not None:
            self.adapt(measured)
        return self.pred

    def get_disturbance_force(self) -> np.ndarray:
        return self.pred[self.slices["force"]] if "force" in self.slices else np.zeros(3)

    def get_disturbance_torque(self) -> np.ndarray:
        return self.pred[self.slices["torque"]] if "torque" in self.slices else np.zeros(3)
