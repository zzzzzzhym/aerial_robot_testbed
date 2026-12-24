"""Whitening of a trained basis on its training data, for the output-space observer
(drone.disturbance_estimator.AdaptiveBasisDisturbanceEstimator.use_output_space_observer).

The basis is evaluated with the flight estimator itself (DaimlDisturbanceEstimator.update_kernel or the WIBA basis, a
fresh feature window per flight file) on every row of the training CSVs; W = basis_whitening(rows) is saved to
learning/model/<model>_whitening.npz together with the eigenvalues of E[phi phi^T], the row count and rms |phi|.

  .venv/bin/python -m learning.basis_whitening daiml|wiba MODEL_NAME TRAINING_FOLDER
  e.g. .venv/bin/python -m learning.basis_whitening wiba wind_free_space_fl3_wiba_shared_s0 \
           wind_free_space_training_cfd_fl3_aligned_bemt
Imports the flight stack (not learning.wiba_trainer, which sets torch's global default dtype to float32), so the basis
is evaluated exactly as in flight.
"""
import argparse
import ast
import contextlib
import glob
import io
import os

import numpy as np
import pandas as pd

import drone.controller  # noqa: F401  (import the flight stack first, as in flight: it sets torch's default dtype)
import drone.disturbance_estimator as de

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ROTOR_FIELDS = ("rotation_spd", "sensed_wind_velocity", "local_wind_velocity", "velocity")
KINDS = ("daiml", "wiba")


def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    """Column as an array (vector fields are stored as list strings). Local copy of learning.wiba_trainer._col:
    importing wiba_trainer sets torch's global default dtype to float32, and the DAIML phi then rejects its input."""
    v = df[name]
    return np.array(v.apply(ast.literal_eval).to_list()) if isinstance(v.iloc[0], str) else np.array(v.to_list())


def training_rows(df: pd.DataFrame):
    """Per-row {field: value} for both estimators' inputs from one training CSV."""
    c = {k: _col(df, k) for k in ("position", "q", "v", "sensed_omega", "f_ctrl_input", "torque_ctrl_input")}
    for i in range(4):
        for f in ROTOR_FIELDS:
            c[f"rotor_{i}_{f}"] = _col(df, f"rotor_{i}_{f}")
    for t in range(len(df)):
        yield {k: (float(np.ravel(v[t])[0]) if k.endswith("rotation_spd") else np.asarray(v[t], float))
               for k, v in c.items()}


def make_estimator(kind: str, model_name: str):
    with contextlib.redirect_stdout(io.StringIO()):
        if kind == "wiba":
            return de.WIBADisturbanceEstimator(model_name, 0.01)
        return de.DaimlDisturbanceEstimator(model_name, 0.01)


def kernel(est, kind: str, row: dict) -> np.ndarray:
    """1-D force basis of the estimator at one row (the functions the flight calls)."""
    if kind == "wiba":
        return np.ravel(est.estimator.basis(row))
    rotor_spd = np.array([row[f"rotor_{i}_rotation_spd"] for i in range(4)])
    return np.ravel(est.update_kernel(row["position"], row["v"], row["q"], row["sensed_omega"],
                                      row["f_ctrl_input"][2], row["torque_ctrl_input"], rotor_spd))


def basis_rows(kind: str, model_name: str, files) -> np.ndarray:
    """Basis rows (N x K) over the training files; WIBA starts a fresh feature window per file."""
    rows, est = [], None
    for f in files:
        if est is None or kind == "wiba":
            est = make_estimator(kind, model_name)
        rows += [kernel(est, kind, r) for r in training_rows(pd.read_csv(f))]
    return np.asarray(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("kind", choices=KINDS)
    ap.add_argument("model", help="checkpoint name in learning/model (no extension)")
    ap.add_argument("training_folder", help="folder in data/training the model was trained on")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(REPO, "data", "training", a.training_folder, "*.csv")))
    if not files:
        raise SystemExit(f"no CSVs in data/training/{a.training_folder}")
    phi = basis_rows(a.kind, a.model, files)
    W, eig = de.basis_whitening(phi)
    rms = float(np.sqrt(np.mean(np.sum(phi ** 2, 1))))
    out = os.path.join(REPO, "learning", "model", a.model + "_whitening.npz")
    np.savez(out, W=W, eig=eig, n=len(phi), rms_norm=rms, training_folder=a.training_folder)
    r = int(np.sum(np.any(W != 0, axis=1)))
    print(f"{out}: K={phi.shape[1]} rows={len(phi)} rms|phi|={rms:.3f} top eigenvalue share={eig.max() / eig.sum():.5f} "
          f"effective rank={eig.sum() ** 2 / np.sum(eig ** 2):.2f} whitened directions={r}")


if __name__ == "__main__":
    main()
