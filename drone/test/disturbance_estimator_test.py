import os
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

import drone.disturbance_estimator as de
from learning import model as learning_model
from learning.wiba_model import WIBANet, BASIS_FRAME_DIM

MODEL_DIR = os.path.join(os.path.dirname(learning_model.__file__), "model")
DAIML_FORCE = "wind_free_space_training_cfd_daiml"
DAIML_SHARED = "wind_free_space_training_cfd_daiml_shared"


def has_models(*names):
    return all(os.path.exists(os.path.join(MODEL_DIR, n + ".pth")) for n in names)


def daiml_signals(seed):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    return dict(position=rng.normal(size=3), v=rng.normal(size=3), q=q/np.linalg.norm(q),
                omega=rng.normal(size=3), f=30.0 + rng.normal(), tq=rng.normal(size=3),
                rotor_spd=400.0 + rng.normal(size=4), omega_dot=rng.normal(size=3))


class TestDaimlTorque(unittest.TestCase):
    @unittest.skipUnless(has_models(DAIML_FORCE), "DAIML force model not present")
    def test_input_assembly_matches_legacy_order(self):
        est = de.DaimlDisturbanceEstimator(DAIML_FORCE, 0.01)
        s = daiml_signals(0)
        legacy = np.hstack([s["position"], s["q"], s["v"], s["omega"], s["f"], s["tq"], s["rotor_spd"]])
        with torch.no_grad():
            expected = est.phi(torch.from_numpy(legacy)).numpy()
        kernel = est.update_kernel(s["position"], s["v"], s["q"], s["omega"], s["f"], s["tq"], s["rotor_spd"])
        np.testing.assert_allclose(kernel, expected, atol=1e-12)

    @unittest.skipUnless(has_models(DAIML_FORCE), "DAIML force model not present")
    def test_force_only_model_reuses_force_kernel_for_torque(self):
        est = de.DaimlDisturbanceEstimator(DAIML_FORCE, 0.01)
        self.assertIsNone(est.phi_torque)
        self.assertEqual(est.tq_x.a_hat.shape[0], est.num_of_kernals)
        self.assertEqual((est.tq_y.mean, est.tq_y.scale), (0.0, 1.0))

    @unittest.skipUnless(has_models(DAIML_SHARED), "DAIML v1 model not present")
    def test_shared_model_uses_torque_label_normalization(self):
        est = de.DaimlDisturbanceEstimator(DAIML_SHARED, 0.01)
        self.assertIsNone(est.phi_torque)
        self.assertEqual(len(est.phi.output_mean), 6)
        self.assertAlmostEqual(float(est.tq_y.mean), float(est.phi.output_mean[4]))
        self.assertAlmostEqual(float(est.tq_y.scale), float(est.phi.output_scale[4]))


class TestSequenceTorque(unittest.TestCase):
    def make(self, n_out):
        est = de.SequenceNetDisturbanceEstimator.__new__(de.SequenceNetDisturbanceEstimator)
        est.input_fields = {"v": [0, 1, 2]}
        est.window = 2
        est.buffer = __import__("collections").deque(maxlen=2)
        est.infer = lambda x: torch.arange(1, n_out + 1, dtype=torch.float64)
        return est

    def test_force_only_net_predicts_zero_torque(self):
        np.testing.assert_array_equal(self.make(3).predict_disturbance({"v": np.zeros(3)}), [1, 2, 3, 0, 0, 0])

    def test_force_torque_net_predicts_torque(self):
        np.testing.assert_array_equal(self.make(6).predict_disturbance({"v": np.zeros(3)}), [1, 2, 3, 4, 5, 6])


def make_wiba_ckpt(path, labels=("force",), extra_fields=(), window=3, K=5, width=16, blocks=1, seed=0,
                   label_mean=None, label_scale=None):
    torch.manual_seed(seed)
    frame_dim = BASIS_FRAME_DIM + sum(len(d) for _, d in extra_fields)
    net = WIBANet(window * frame_dim, K, width=width, blocks=blocks)
    n_out = 3 * len(labels)
    pkg = {"net": net.state_dict(), "x_mean": np.zeros(window * frame_dim, np.float32),
           "x_scale": np.ones(window * frame_dim, np.float32), "a0": np.zeros((K + 1, n_out), np.float32),
           "window": window, "K": K, "frame_dim": frame_dim, "width": width, "blocks": blocks}
    if labels != ("force",):
        pkg["labels"] = list(labels)
        pkg["extra_fields"] = [(n, list(d)) for n, d in extra_fields]
    if label_mean is not None:
        pkg["label_mean"] = np.asarray(label_mean, np.float32)
    if label_scale is not None:
        pkg["label_scale"] = np.asarray(label_scale, np.float32)
    torch.save(pkg, path)


def wiba_fields(seed):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    fields = {"q": q/np.linalg.norm(q), "v": rng.normal(size=3), "sensed_omega": rng.normal(size=3)}
    for r in range(4):
        fields[f"rotor_{r}_rotation_spd"] = 300.0 + rng.normal()
        for k in ["sensed_wind_velocity", "local_wind_velocity", "velocity"]:
            fields[f"rotor_{r}_{k}"] = rng.normal(size=3)
    return fields


class TestWibaTorque(unittest.TestCase):
    """law "wiba": WIBAEstimator's own online fit (RLS / Kalman)."""
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        make_wiba_ckpt(os.path.join(self.tmp, "force.pth"))
        make_wiba_ckpt(os.path.join(self.tmp, "shared.pth"), labels=("force", "torque"))
        make_wiba_ckpt(os.path.join(self.tmp, "torque.pth"), labels=("torque",), seed=1)
        self.patcher = patch.object(de.WIBADisturbanceEstimator, "_ckpt_path",
                                    staticmethod(lambda name: os.path.join(self.tmp, name + ".pth")))
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()

    def run_steps(self, est, n=30):
        rng = np.random.default_rng(5)
        for t in range(n):
            est.step_disturbance(wiba_fields(t), rng.normal(size=6), np.zeros(6))

    def test_force_only_model_adds_torque_on_basis_without_changing_force(self):
        est = de.WIBADisturbanceEstimator("force", 0.01, law="wiba")
        self.assertEqual(est.estimator.labels, ("force", "torque"))
        reference = de.wiba_model.WIBAEstimator(os.path.join(self.tmp, "force.pth"))
        rng = np.random.default_rng(5)
        for t in range(30):
            y = rng.normal(size=6)
            est.step_disturbance(wiba_fields(t), y, np.zeros(6))
            reference.step(wiba_fields(t), y[:3])
        np.testing.assert_allclose(est.estimator.a[:, :3], reference.a, atol=1e-12)   # same up to BLAS roundoff
        self.assertGreater(np.abs(est.get_disturbance_torque()).sum(), 0.0)

    def test_shared_model_gives_force_and_torque(self):
        est = de.WIBADisturbanceEstimator("shared", 0.01, law="wiba")
        self.assertIsNone(est.torque_estimator)
        self.run_steps(est)
        np.testing.assert_array_equal(est.get_disturbance_torque(), est.estimator.get_disturbance_torque())

    def test_separate_torque_model(self):
        est = de.WIBADisturbanceEstimator("force", 0.01, torque_model_name="torque", law="wiba")
        self.assertEqual(est.estimator.labels, ("force",))           # no torque added on the force basis
        self.assertEqual(est.torque_estimator.labels, ("torque",))
        self.assertEqual(est.torque_estimator.frame_dim, BASIS_FRAME_DIM)   # same features, no label terms
        self.run_steps(est)
        np.testing.assert_array_equal(est.get_disturbance_torque(), est.torque_estimator.get_disturbance_torque())
        self.assertGreater(np.abs(est.torque_estimator.a).sum(), 0.0)  # adapted on the measured torque


class TestAdaptiveBasisLaw(unittest.TestCase):
    """Every AdaptiveBasisDisturbanceEstimator subclass runs DAIML's per-axis law; only the basis differs."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mean = np.array([0.5, -0.2, -7.0, 0.01, -0.5, 0.0])
        self.std = np.array([2.0, 3.0, 7.0, 0.5, 0.7, 0.2])
        make_wiba_ckpt(os.path.join(self.tmp, "shared.pth"), labels=("force", "torque"),
                       label_mean=self.mean, label_scale=self.std)
        make_wiba_ckpt(os.path.join(self.tmp, "force.pth"))
        make_wiba_ckpt(os.path.join(self.tmp, "torque.pth"), labels=("torque",), K=4, seed=1)
        self.patcher = patch.object(de.WIBADisturbanceEstimator, "_ckpt_path",
                                    staticmethod(lambda name: os.path.join(self.tmp, name + ".pth")))
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()

    @staticmethod
    def reference_axes(k_force, k_torque, mean, scale):
        return [de.UnitDisturbance(k_force if j < 3 else k_torque, 0.01, mean[j], scale[j]) for j in range(6)]

    def test_wiba_daiml_law_is_unit_disturbance_on_the_wiba_basis(self):
        est = de.WIBADisturbanceEstimator("shared", 0.01)
        basis = de.wiba_model.WIBAEstimator(os.path.join(self.tmp, "shared.pth"))
        ref = self.reference_axes(basis.K + 1, basis.K + 1, self.mean.astype(np.float32).astype(float),
                                  1.0 / self.std.astype(np.float32).astype(float))     # checkpoint stores float32
        rng = np.random.default_rng(3)
        for t in range(25):
            y, s = rng.normal(size=6) * 3, rng.normal(size=6)
            est.step_disturbance(wiba_fields(t), y, s)
            kernel = np.atleast_2d(basis.basis(wiba_fields(t)))
            for j, unit in enumerate(ref):
                unit.step_estimator(kernel, y[j], s[j])
        expected = np.array([unit.disturbance for unit in ref])
        np.testing.assert_allclose(np.hstack([est.get_disturbance_force(), est.get_disturbance_torque()]), expected,
                                   rtol=1e-10, atol=1e-10)

    def test_normalization_from_checkpoint_and_override(self):
        est = de.WIBADisturbanceEstimator("shared", 0.01)
        np.testing.assert_allclose([u.mean for u in est.axes], self.mean, rtol=1e-6)
        np.testing.assert_allclose([u.scale for u in est.axes], 1.0 / self.std, rtol=1e-6)
        est = de.WIBADisturbanceEstimator("shared", 0.01, label_mean=np.ones(6), label_scale=2 * np.ones(6))
        np.testing.assert_array_equal([u.mean for u in est.axes], np.ones(6))
        np.testing.assert_array_equal([u.scale for u in est.axes], 2 * np.ones(6))

    def test_force_only_basis_without_torque_model_uses_unnormalized_torque_like_daiml(self):
        est = de.WIBADisturbanceEstimator("force", 0.01)
        self.assertEqual(est.estimator.labels, ("force",))     # no torque columns added under the DAIML law
        np.testing.assert_array_equal([u.mean for u in est.axes[3:]], np.zeros(3))
        np.testing.assert_array_equal([u.scale for u in est.axes[3:]], np.ones(3))
        self.assertEqual(est.tq_x.a_hat.shape, (est.estimator.K + 1, 1))

    def test_separate_torque_basis_sets_torque_kernel_size(self):
        est = de.WIBADisturbanceEstimator("force", 0.01, torque_model_name="torque")
        self.assertEqual(est.f_x.a_hat.shape, (6, 1))
        self.assertEqual(est.tq_x.a_hat.shape, (5, 1))
        rng = np.random.default_rng(4)
        for t in range(5):
            est.step_disturbance(wiba_fields(t), rng.normal(size=6), np.zeros(6))
        self.assertGreater(np.abs(est.tq_x.a_hat).sum(), 0.0)

    def test_unknown_law_rejected(self):
        with self.assertRaises(ValueError):
            de.WIBADisturbanceEstimator("shared", 0.01, law="rls")

    def test_baseline_is_the_constant_basis(self):
        est = de.BaselineDisturbanceEstimator(0.01)
        ref = self.reference_axes(1, 1, np.zeros(6), np.ones(6))
        rng = np.random.default_rng(6)
        for _ in range(20):
            y, s = rng.normal(size=6), rng.normal(size=6)
            est.step_disturbance(y, s)
            for j, unit in enumerate(ref):
                unit.step_estimator(np.array([[1]]), y[j], s[j])
        np.testing.assert_allclose(np.hstack([est.get_disturbance_force(), est.get_disturbance_torque()]),
                                   [unit.disturbance for unit in ref], rtol=0, atol=1e-14)

    def test_daiml_subclass_shares_the_parent_law(self):
        self.assertTrue(issubclass(de.DaimlDisturbanceEstimator, de.AdaptiveBasisDisturbanceEstimator))
        self.assertTrue(issubclass(de.WIBADisturbanceEstimator, de.AdaptiveBasisDisturbanceEstimator))
        self.assertFalse(issubclass(de.WIBADisturbanceEstimator, de.BaselineDisturbanceEstimator))


class LinearBasisEstimator(de.AdaptiveBasisDisturbanceEstimator):
    """Shared observer on a fixed linear basis phi = B x (same basis for force and torque)."""
    def __init__(self, B):
        super().__init__(0.01, B.shape[0], B.shape[0])
        self.B = B

    def step(self, x, y, s, transform=None):
        k = np.atleast_2d(self.B @ x)
        k = k if transform is None else k @ transform.T
        self.step_axes(k, k, y, s)


class TestOutputSpaceObserver(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(4000, 3)) * [1.0, 0.1, 5.0] + [2.0, 0, 0]

    def test_whitening_gives_identity_second_moment(self):
        Phi = self.X @ np.array([[3.0, 0, 1], [0, 0.2, 0], [1, 1, 40]]).T
        W, eig = de.basis_whitening(Phi)
        Pw = Phi @ W.T
        np.testing.assert_allclose(Pw.T @ Pw / len(Pw), np.eye(3), atol=1e-9)
        self.assertEqual(len(eig), 3)

    def test_output_space_prior_is_the_same_for_any_basis_scale_dimension_and_rank(self):
        """E_train[phi_w^T P0 phi_w] = p_out and E_train[phi_w^T Q phi_w] = q_out, also for a rank-deficient basis
        (5 functions of 3 inputs: 2 null directions get zero rows and no gain)."""
        p_out, q_out = 50.0, 500.0
        for B in (np.eye(3) * 30.0, np.array([[0.1, 0, 0], [0, 2.0, 0], [0, 0, 0.3], [1, 1, 1], [0.5, -1, 2]])):
            Phi = self.X @ B.T
            W, _ = de.basis_whitening(Phi)
            self.assertEqual(int(np.sum(np.any(W != 0, axis=1))), 3)
            est = LinearBasisEstimator(B)
            est.set_output_space_observer(W, p_out, q_out)
            Pw = Phi @ W.T
            for unit in est.axes:
                self.assertAlmostEqual(np.mean(np.einsum("ni,ij,nj->n", Pw, unit.p_cov, Pw)), p_out, places=6)
                self.assertAlmostEqual(np.mean(np.einsum("ni,ij,nj->n", Pw, unit.q, Pw)), q_out, places=6)

    def test_baseline_output_space_observer_is_p_out_on_the_constant(self):
        est = de.BaselineDisturbanceEstimator(0.01)
        est.use_output_space_observer(300.0)
        for unit in est.axes:
            np.testing.assert_array_equal(unit.p_cov, [[300.0]]); np.testing.assert_array_equal(unit.q, [[300.0]])
        est.step_disturbance(np.zeros(6), np.zeros(6))
        self.assertEqual(est.realized_gain[0][0], 300.0)
        est = de.BaselineDisturbanceEstimator(0.01, np.full(6, -1.5), np.full(6, 0.4))
        self.assertEqual((est.f_x.mean, est.tq_z.scale), (-1.5, 0.4))

    def test_step_whitens_the_kernel_and_records_the_realized_gain(self):
        B = np.diag([30.0, 0.5, 2.0])
        W, _ = de.basis_whitening(self.X @ B.T)
        est, ref = LinearBasisEstimator(B), LinearBasisEstimator(B)
        est.set_output_space_observer(W, 30.0, 300.0)
        for unit in ref.axes:
            unit.p_cov, unit.q = np.eye(3) * 10.0, np.eye(3) * 100.0
        x, y, s = self.X[0], np.arange(6.0), np.ones(6) * 0.1
        k = np.atleast_2d(B @ x) @ W.T
        g = float(k @ (np.eye(3) * 10.0) @ k.T)
        est.step(x, y, s); ref.step(x, y, s, transform=W)
        np.testing.assert_allclose(est.realized_gain, [(g, g / (g + 20.0), g / est.f_x.scale)])
        np.testing.assert_allclose(est.get_disturbance_force(), ref.get_disturbance_force(), rtol=1e-12)
        np.testing.assert_allclose(est.get_disturbance_torque(), ref.get_disturbance_torque(), rtol=1e-12)

    def test_whitening_alone_does_not_change_the_estimate(self):
        """With P0 and Q transformed along (a_w = W^-T a), an invertible change of basis leaves the estimate history
        unchanged: only the output-space P0 and Q (the observer setting) change the behaviour."""
        B = np.diag([30.0, 0.5, 2.0])
        W, _ = de.basis_whitening(self.X @ B.T)
        a, b = LinearBasisEstimator(B), LinearBasisEstimator(B)
        Winv = np.linalg.inv(W)
        for u in b.axes:
            u.p_cov = Winv.T @ Winv; u.q = Winv.T @ Winv
        for u in a.axes + b.axes:
            u.lambda_reg = np.zeros((3, 3))
        rng = np.random.default_rng(1)
        for x in self.X[:200]:
            y, s = rng.normal(size=6), rng.normal(size=6) * 0.1
            a.step(x, y, s); b.step(x, y, s, transform=W)
        np.testing.assert_allclose(b.get_disturbance_force(), a.get_disturbance_force(), rtol=1e-6, atol=1e-8)

    def test_dimension_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            LinearBasisEstimator(np.eye(3)).set_output_space_observer(np.eye(4), 1.0, 1.0)

    def test_saved_whitening_is_loaded_by_model_name(self):
        est = LinearBasisEstimator(np.eye(3)); est.model_name = "m"
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m_whitening.npz")
            np.savez(path, W=np.eye(3) * 2.0)
            with patch.object(de, "whitening_path", return_value=path):
                est.use_output_space_observer(30.0)
        np.testing.assert_allclose(est.whitening_force, np.eye(3) * 2.0)
        np.testing.assert_allclose(est.f_x.q, np.eye(3) * 10.0)


if __name__ == '__main__':
    unittest.main()
