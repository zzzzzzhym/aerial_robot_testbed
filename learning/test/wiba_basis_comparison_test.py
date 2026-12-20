"""Unit tests for the WIBA basis option (basis = "mlp" | "gru") and the Step-5 comparison tooling.

Covers:
  1. WIBANet(basis="gru"): output shape and bias column, comparable size to the MLP basis, the
     window reshape is frame-major / oldest-first (matches the trainer's flattening), bad options raise.
  2. Checkpoints: make_wiba_net builds the recorded basis; a checkpoint without "basis" is the MLP.
  3. Trainer: split_indices ("random" = the original split, "block" = the last 15 % of every file),
     and a GRU-basis checkpoint trained end to end loads in WIBAEstimator.
  4. learning.wiba_basis_comparison: batch phi + rls_predict == stepping WIBAEstimator on real rows.

Run from the repo root:
    python -m unittest learning.test.wiba_basis_comparison_test
"""
import glob
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

from learning.wiba_model import WIBANet, WIBAEstimator, make_wiba_net, BASIS_FRAME_DIM, basis_frame_from_fields
from learning import wiba_trainer
from learning import wiba_basis_comparison as cmp

TRAIN = os.path.join(REPO, "data", "training", "wind_free_space_training_cfd_our_proposal")
W = 10


def _n_params(net):
    return sum(p.numel() for p in net.parameters())


class TestGruBasisNet(unittest.TestCase):
    def test_shape_and_bias(self):
        torch.manual_seed(0)
        net = WIBANet(W * BASIS_FRAME_DIM, 16, basis="gru", frame_dim=BASIS_FRAME_DIM)
        out = net(torch.randn(5, W * BASIS_FRAME_DIM))
        self.assertEqual(tuple(out.shape), (5, 17))
        np.testing.assert_array_equal(out[:, -1].detach().numpy(), np.ones(5))
        self.assertEqual(net.basis, "gru")

    def test_size_comparable_to_mlp(self):
        mlp = WIBANet(W * BASIS_FRAME_DIM, 16)
        gru = WIBANet(W * BASIS_FRAME_DIM, 16, basis="gru", frame_dim=BASIS_FRAME_DIM)
        self.assertLess(abs(_n_params(gru) - _n_params(mlp)) / _n_params(mlp), 0.02)

    def test_window_order_is_oldest_first(self):
        # the GRU must read frames in time order: its output depends on the LAST frame most directly.
        # Check the reshape: frame j of the flattened window = x[j*frame_dim:(j+1)*frame_dim].
        net = WIBANet(W * 3, 4, basis="gru", frame_dim=3)
        x = torch.arange(W * 3, dtype=torch.float32)[None]
        seq = x.reshape(1, -1, 3)
        np.testing.assert_array_equal(seq[0, 0].numpy(), [0, 1, 2])
        np.testing.assert_array_equal(seq[0, -1].numpy(), [27, 28, 29])
        # changing only the oldest frame changes the output less than changing only the newest
        torch.manual_seed(0); net = WIBANet(W * 3, 4, basis="gru", frame_dim=3)
        base = torch.zeros(1, W * 3)
        old, new = base.clone(), base.clone()
        old[0, :3] = 3.0; new[0, -3:] = 3.0
        with torch.no_grad():
            d_old = (net(old) - net(base)).abs().sum().item()
            d_new = (net(new) - net(base)).abs().sum().item()
        self.assertGreater(d_new, d_old)

    def test_bad_options_raise(self):
        with self.assertRaises(ValueError):
            WIBANet(290, 16, basis="tcn")
        with self.assertRaises(ValueError):
            WIBANet(290, 16, basis="gru")             # frame_dim missing
        with self.assertRaises(ValueError):
            WIBANet(290, 16, basis="gru", frame_dim=7)  # does not divide in_dim


class TestCheckpointArchitecture(unittest.TestCase):
    def test_legacy_checkpoint_is_mlp(self):
        pkg = {"window": W, "K": 16, "frame_dim": BASIS_FRAME_DIM, "width": 256, "blocks": 3}
        self.assertEqual(make_wiba_net(pkg).basis, "mlp")

    def test_gru_checkpoint(self):
        pkg = {"window": W, "K": 8, "frame_dim": BASIS_FRAME_DIM, "basis": "gru", "gru_hidden": 32, "gru_layers": 1}
        net = make_wiba_net(pkg)
        self.assertEqual(net.basis, "gru")
        self.assertEqual(net.net.gru.hidden_size, 32)
        self.assertEqual(net.net.gru.num_layers, 1)


class TestSplit(unittest.TestCase):
    spans = [(0, 100), (100, 40)]

    def test_random_matches_original(self):
        tr, va = wiba_trainer.split_indices(self.spans, "random")
        perm = np.random.default_rng(0).permutation(140); nv = int(0.15 * 140)
        np.testing.assert_array_equal(va, perm[:nv]); np.testing.assert_array_equal(tr, perm[nv:])

    def test_block_is_tail_of_each_file(self):
        tr, va = wiba_trainer.split_indices(self.spans, "block")
        np.testing.assert_array_equal(va, np.r_[85:100, 134:140])
        self.assertEqual(len(np.intersect1d(tr, va)), 0)
        self.assertEqual(len(tr) + len(va), 140)

    def test_score_mask_matches_block_split(self):
        n = 300  # frames; windows = n - W + 1
        m = cmp.score_mask("holdout", n, W, 0.15)
        self.assertEqual(m.sum(), int(0.15 * (n - W + 1)))
        self.assertTrue(m[-1] and not m[n - m.sum() - 1])
        self.assertFalse((cmp.score_mask("train", n, W, 0.15) & m).any())

    def test_segments_cover_scored_frames(self):
        n = 2002
        for split in ("train", "holdout", "ood_x9"):
            segs = cmp.segments(split, n, W, 0.15)
            scored = np.zeros(n, bool)
            for s0, s1 in segs:
                self.assertGreaterEqual(s0, 0); self.assertLessEqual(s1 - s0, max(cmp.SEGMENT, n if split == "ood_x9" else 0))
                self.assertFalse(scored[s0 + cmp.SKIP:s1].any())     # scored stretches do not overlap
                scored[s0 + cmp.SKIP:s1] = True
            np.testing.assert_array_equal(scored, cmp.score_mask(split, n, W, 0.15))

    def test_bad_mode_raises(self):
        with self.assertRaises(ValueError):
            wiba_trainer.split_indices(self.spans, "kfold")


class TestGruTrainerAndStreaming(unittest.TestCase):
    """Train a GRU-basis v1 checkpoint on a tiny copy of the data, load it, and check that the
    batch evaluation of the comparison module equals stepping the deployed WIBAEstimator."""
    @classmethod
    def setUpClass(cls):
        import pandas as pd
        files = sorted(glob.glob(os.path.join(TRAIN, "*.csv")))[:2]
        if not files or "torque_disturb_sensed_raw" not in pd.read_csv(files[0], nrows=1).columns:
            raise unittest.SkipTest("training CSVs with torque columns not present")
        cls.tmp = tempfile.mkdtemp()
        for i, f in enumerate(files):
            pd.read_csv(f).head(120).to_csv(os.path.join(cls.tmp, f"c{i}.csv"), index=False)
        cls.csv = os.path.join(cls.tmp, "c0.csv")
        cls.ckpt = os.path.join(cls.tmp, "gru.pth")
        wiba_trainer.train_and_save(train_dir=cls.tmp, out_path=cls.ckpt, seeds=(0,), epochs=2, verbose=False,
                                    labels=("force", "torque"), basis="gru", val_mode="block")

    def test_checkpoint_records_basis(self):
        pkg = torch.load(self.ckpt, map_location="cpu")
        self.assertEqual(pkg["basis"], "gru"); self.assertEqual(pkg["val_mode"], "block")
        est = WIBAEstimator(self.ckpt)
        self.assertEqual(est.net.basis, "gru")
        self.assertEqual(est.a0.shape, (est.K + 1, 6))

    def test_batch_equals_streaming(self):
        import pandas as pd
        from ast import literal_eval
        df = pd.read_csv(self.csv).head(40)
        X, Y = cmp.load_flight(self.csv)
        X, Y = X[:40], Y[:40]
        pkg, net = cmp.load_checkpoint(self.ckpt)
        pred_batch = cmp.rls_predict(cmp.batch_phi(pkg, net, X), Y, np.asarray(pkg["a0"], float))

        est = WIBAEstimator(self.ckpt, lam_ff=cmp.LAM_FF, p0=cmp.P0)
        P = lambda v: np.array(literal_eval(v)) if isinstance(v, str) else np.atleast_1d(v)
        names = ["q", "v", "sensed_omega"] + [f"rotor_{r}_{k}" for r in range(4) for k in
                                             ("rotation_spd", "sensed_wind_velocity", "local_wind_velocity", "velocity")]
        pred_stream = []
        for i in range(len(df)):
            fields = {n: P(df[n].iloc[i]) for n in names}
            np.testing.assert_allclose(basis_frame_from_fields(fields), X[i], atol=1e-9)
            pred_stream.append(est.step(fields, Y[i]).copy())
        np.testing.assert_allclose(pred_batch, np.array(pred_stream), atol=1e-4)


class TestRlsAndLowPass(unittest.TestCase):
    def test_rls_converges(self):
        rng = np.random.default_rng(0)
        phi = np.hstack([rng.normal(size=(400, 4)), np.ones((400, 1))])
        a = rng.normal(size=(5, 2))
        pred = cmp.rls_predict(phi, phi @ a, np.zeros((5, 2)), lam_ff=1.0, p0=1e3)
        self.assertLess(np.abs(pred[-50:] - (phi @ a)[-50:]).max(), 1e-3)

    def test_rls_update_matches_estimator(self):
        """rls_update (deployed form) is WIBAEstimator.adapt, step for step."""
        rng = np.random.default_rng(3)
        est = WIBAEstimator.__new__(WIBAEstimator)
        est.lam_ff, est.a, est.P = 0.98, np.zeros((5, 2)), np.eye(5) * 10.0
        a, P = est.a.copy(), est.P.copy()
        for _ in range(100):
            v, y = rng.normal(size=5), rng.normal(size=2)
            est._phi_cur = v; est.adapt(y)
            a, P = cmp.rls_update(a, P, v, y, 0.98)
        np.testing.assert_allclose(a, est.a, atol=1e-12); np.testing.assert_allclose(P, est.P, atol=1e-12)

    def test_symmetrized_rls_stays_symmetric_and_bounded(self):
        """Weak excitation (one dominant direction) and lam 0.9: the symmetrized form keeps P
        symmetric positive definite; on short runs it equals the deployed form."""
        rng = np.random.default_rng(4)
        n = 2000
        phi = np.hstack([rng.normal(size=(n, 1)), 1e-3 * rng.normal(size=(n, 3)), np.ones((n, 1))])
        Y = phi @ rng.normal(size=(5, 1)) + 0.01 * rng.normal(size=(n, 1))
        short_dep = cmp.rls_predict(phi[:30], Y[:30], np.zeros((5, 1)), lam_ff=0.9)
        short_sym = cmp.rls_predict(phi[:30], Y[:30], np.zeros((5, 1)), lam_ff=0.9, symmetric=True)
        np.testing.assert_allclose(short_dep, short_sym, atol=1e-8)
        a, P = np.zeros((5, 1)), np.eye(5) * 10.0
        for k in range(n):
            a, P = cmp.rls_update(a, P, phi[k], Y[k], 0.9, symmetric=True)
        np.testing.assert_array_equal(P, P.T)
        self.assertGreater(np.linalg.eigvalsh(P)[0], 0.0)
        self.assertTrue(np.isfinite(a).all())

    def test_low_pass_step(self):
        y = cmp.low_pass(np.ones((300, 1)) * np.r_[0, np.ones(299)][:, None])
        self.assertAlmostEqual(y[-1, 0], 1.0, places=3)
        self.assertLess(y[1, 0], 0.1)


if __name__ == "__main__":
    unittest.main()
