"""Unit tests for the deployable bilinear-basis disturbance handler (STEP 7).

Covers the correctness-critical pieces of learning/wiba_model.py:
  1. quat_to_R: known quaternion + orthonormality.
  2. Feature CONTRACT: the per-frame dict feature builder (basis_frame_from_fields, used at
     deployment) must exactly match the vectorized training feature builder
     (wiba_trainer.basis_features) on real CSV rows -- otherwise train/deploy diverge.
  3. The flow-DIRECTION block is a unit vector and carries no magnitude (scaling the background
     wind relative vector leaves it unchanged); the wind magnitude never enters the frame.
     Body frame: the velocity and induced-velocity blocks are R^T-rotated (known attitude), every block
     but q is invariant to a common world yaw, and the a-net input |R^T(wind - v)| varies with v.
  4. Streaming estimator: predict/adapt shapes, and RLS converges on a synthetic linear target.
  5. Shared-P RLS == three independent per-axis RLS filters (the equivalence the module relies on).
  6. Torque: labels (force / force+torque / torque) and extra per-frame fields in the checkpoint,
     torque on the force basis, the trainer's v1 (shared) / v2 (torque) variants end to end on a tiny set.

Run from the repo root:
    python -m unittest learning.test.wiba_test
or directly:
    python learning/test/wiba_test.py
"""
import os
import sys
import glob
import tempfile
import unittest

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

from learning.wiba_model import (
    quat_to_R, basis_frame_from_fields, frame_from_fields, WIBANet, WIBAEstimator,
    BASIS_FRAME_DIM,
)

TRAIN = os.path.join(REPO, "data", "training", "wind_free_space_training_cfd_our_proposal")


class TestQuatToR(unittest.TestCase):
    def test_identity(self):
        np.testing.assert_allclose(quat_to_R(np.array([1.0, 0, 0, 0])), np.eye(3), atol=1e-12)

    def test_90deg_z(self):
        # +90 deg about world/body z: body-x -> world-y
        q = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
        R = quat_to_R(q)
        np.testing.assert_allclose(R @ np.array([1.0, 0, 0]), np.array([0, 1, 0]), atol=1e-7)

    def test_orthonormal(self):
        q = np.array([0.5, 0.5, -0.5, 0.5]); q = q / np.linalg.norm(q)
        R = quat_to_R(q)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=10)


class TestFeatureContract(unittest.TestCase):
    """The deploy-time per-frame builder must match the train-time vectorized builder exactly."""
    @classmethod
    def setUpClass(cls):
        import pandas as pd
        from learning.wiba_trainer import basis_features  # vectorized (training path)
        cls.basis_features = staticmethod(basis_features)
        files = sorted(glob.glob(os.path.join(TRAIN, "*.csv")))
        if not files:
            raise unittest.SkipTest("training CSVs not present")
        cls.df = pd.read_csv(files[0])
        from ast import literal_eval
        cls.literal_eval = staticmethod(literal_eval)

    def _row_fields(self, i):
        import numpy as np
        le = self.literal_eval
        def a(n):
            col = self.df[n]
            return np.array(col.apply(le).to_list()) if isinstance(col.iloc[0], str) \
                else np.array(col.to_list())
        fv = {"q": a("q")[i], "v": a("v")[i], "sensed_omega": a("sensed_omega")[i]}
        for r in range(4):
            fv[f"rotor_{r}_rotation_spd"] = a(f"rotor_{r}_rotation_spd")[i]
            fv[f"rotor_{r}_sensed_wind_velocity"] = a(f"rotor_{r}_sensed_wind_velocity")[i]
            fv[f"rotor_{r}_local_wind_velocity"] = a(f"rotor_{r}_local_wind_velocity")[i]
            fv[f"rotor_{r}_velocity"] = a(f"rotor_{r}_velocity")[i]
        return fv

    def test_extra_fields_match_vectorized(self):
        from learning.wiba_trainer import frame_features
        extra = [("sensed_dv", [0, 1, 2])]      # any logged vector column: tests the extra_fields mechanism
        Xvec = frame_features(self.df, extra)
        self.assertEqual(Xvec.shape[1], BASIS_FRAME_DIM + 3)
        for i in [0, 1, 250, len(self.df) - 1]:
            fv = self._row_fields(i)
            fv["sensed_dv"] = np.array(self.literal_eval(self.df["sensed_dv"].iloc[i]))
            np.testing.assert_allclose(frame_from_fields(fv, extra), Xvec[i], atol=1e-9)

    def test_frame_dim(self):
        f = basis_frame_from_fields(self._row_fields(0))
        self.assertEqual(f.shape, (BASIS_FRAME_DIM,))

    def test_matches_vectorized(self):
        Xvec = self.basis_features(self.df)              # [N, 21]
        for i in [0, 1, 37, 250, len(self.df) - 1]:
            got = basis_frame_from_fields(self._row_fields(i))
            np.testing.assert_allclose(got, Xvec[i], atol=1e-9,
                                       err_msg=f"frame mismatch at row {i}")

    def test_direction_is_unit_and_magnitude_free(self):
        fv = self._row_fields(100)
        f1 = basis_frame_from_fields(fv)
        direction = f1[-3:]
        self.assertAlmostEqual(np.linalg.norm(direction), 1.0, places=5)
        # scaling the background-wind RELATIVE vector (wind-v) by a positive factor must not
        # change the direction block -> magnitude of the relative airspeed never enters the frame.
        v = np.asarray(fv["v"], float)
        for r in range(4):
            key = f"rotor_{r}_local_wind_velocity"
            fv[key] = v + 3.0 * (np.asarray(fv[key], float) - v)  # scale (wind-v) about v, x3
        f2 = basis_frame_from_fields(fv)
        np.testing.assert_allclose(f2[-3:], direction, atol=1e-5)


    def test_a_net_input_is_relative_wind_speed_and_varies_in_flight(self):
        from learning.wiba_trainer import wind_magnitude
        from learning.wiba_model import relative_wind_body
        c = wind_magnitude(self.df)[:, 0]
        for i in [0, 250, len(self.df) - 1]:
            fv = self._row_fields(i)
            rel = relative_wind_body(fv["q"], fv["rotor_0_local_wind_velocity"], fv["v"])
            self.assertAlmostEqual(c[i], np.linalg.norm(rel), places=9)
        self.assertGreater(c.std(), 0.1)     # varies with the flight speed (the background wind is constant)


def _synthetic_fields(q, v, wind, vi_world, rotor_v):
    """Field dict with the same vectors at every rotor: sensed = wind + v_i - rotor_velocity (simulator)."""
    fv = {"q": np.asarray(q, float), "v": np.asarray(v, float), "sensed_omega": np.array([0.1, -0.2, 0.3])}
    for r in range(4):
        fv[f"rotor_{r}_rotation_spd"] = 300.0 + r
        fv[f"rotor_{r}_local_wind_velocity"] = np.asarray(wind, float)
        fv[f"rotor_{r}_velocity"] = np.asarray(rotor_v, float)
        fv[f"rotor_{r}_sensed_wind_velocity"] = np.asarray(wind, float) + np.asarray(vi_world, float) \
            - np.asarray(rotor_v, float)
    return fv


class TestBodyFrameFeatures(unittest.TestCase):
    """Layout q(4) | R^T v(3) | omega(3) | rotor speed(4) | (R^T v_i)_z(4) | unit(R^T(wind - v))(3)."""
    ROLL90 = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0])    # +90 deg about x: body z -> world -y

    def test_layout_known_attitude(self):
        f = basis_frame_from_fields(_synthetic_fields(self.ROLL90, v=[0, 2.0, 0], wind=[0, 0, 0],
                                                      vi_world=[0, -3.0, 0], rotor_v=[0, 2.0, 0]))
        self.assertEqual(f.shape, (21,))
        np.testing.assert_allclose(f[0:4], self.ROLL90)
        np.testing.assert_allclose(f[4:7], [0, 0, -2.0], atol=1e-9)        # R^T v: world +y is body -z
        np.testing.assert_allclose(f[7:10], [0.1, -0.2, 0.3])
        np.testing.assert_allclose(f[10:14], [300, 301, 302, 303])
        np.testing.assert_allclose(f[14:18], [3.0] * 4, atol=1e-9)        # (R^T v_i)_z, world -y is body +z
        np.testing.assert_allclose(f[18:21], [0, 0, 1.0], atol=1e-6)      # R^T(wind - v) = R^T(0,-2,0) = +z body

    def test_invariant_to_world_yaw_except_q(self):
        rng = np.random.default_rng(0)
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        v, wind, vi, rv = rng.normal(size=(4, 3))
        f1 = basis_frame_from_fields(_synthetic_fields(q, v, wind, vi, rv))
        yaw = 0.7; Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        qz = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        w0, x0, y0, z0 = qz; w1, x1, y1, z1 = q                                # q' = qz * q (world yaw applied)
        q2 = np.array([w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1, w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                       w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1, w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1])
        np.testing.assert_allclose(quat_to_R(q2), Rz @ quat_to_R(q), atol=1e-12)
        f2 = basis_frame_from_fields(_synthetic_fields(q2, Rz @ v, Rz @ wind, Rz @ vi, Rz @ rv))
        np.testing.assert_allclose(f2[4:], f1[4:], atol=1e-9)             # every body-frame block unchanged

    def test_induced_velocity_ignores_ego_motion(self):
        # sensed = wind + v_i - rotor_velocity -> v_i block depends on v_i only, not on how fast the drone flies
        a = basis_frame_from_fields(_synthetic_fields(self.ROLL90, [0, 0, 0], [1, 0, 0], [0, -3.0, 0], [0, 0, 0]))
        b = basis_frame_from_fields(_synthetic_fields(self.ROLL90, [4, 1, 0], [1, 0, 0], [0, -3.0, 0], [4, 1, 0]))
        np.testing.assert_allclose(a[14:18], b[14:18], atol=1e-9)


def _make_ckpt(path, window=4, K=6, frame_dim=BASIS_FRAME_DIM, width=32, blocks=2):
    torch.manual_seed(0)
    net = WIBANet(window * frame_dim, K, width=width, blocks=blocks)
    in_dim = window * frame_dim
    pkg = {
        "net": net.state_dict(),
        "x_mean": np.zeros(in_dim, np.float32), "x_scale": np.ones(in_dim, np.float32),
        "a0": np.zeros((K + 1, 3), np.float32),
        "window": window, "K": K, "frame_dim": frame_dim, "width": width, "blocks": blocks,
    }
    torch.save(pkg, path)


def _fields(seed):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    fv = {"q": q, "v": rng.normal(size=3), "sensed_omega": rng.normal(size=3)}
    for r in range(4):
        fv[f"rotor_{r}_rotation_spd"] = float(300 + rng.normal())
        fv[f"rotor_{r}_sensed_wind_velocity"] = rng.normal(size=3)
        fv[f"rotor_{r}_local_wind_velocity"] = rng.normal(size=3)
        fv[f"rotor_{r}_velocity"] = rng.normal(size=3)
    return fv


class TestEstimator(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ckpt = os.path.join(self.tmp, "ckpt.pth")
        _make_ckpt(self.ckpt)

    def test_predict_adapt_shapes(self):
        est = WIBAEstimator(self.ckpt, lam_ff=0.99, p0=10.0)
        p = est.step(_fields(1), measured=np.array([1.0, 2.0, 3.0]))
        self.assertEqual(p.shape, (3,))
        np.testing.assert_array_equal(est.get_disturbance_force(), p)

    def test_rls_converges_on_linear_target(self):
        """With a fixed basis, a constant true a* makes f = phi @ a*; RLS must recover it."""
        est = WIBAEstimator(self.ckpt, lam_ff=1.0, p0=1e3)   # pure RLS, diffuse prior
        rng = np.random.default_rng(0)
        a_true = rng.normal(size=(est.K + 1, 3))
        errs = []
        for t in range(400):
            fv = _fields(t)
            est.predict(fv)
            phi = est._phi_cur
            y = phi @ a_true                      # noiseless linear measurement
            errs.append(np.linalg.norm(est.pred - y))
            est.adapt(y)
        # threshold accommodates the float32 basis (weights are stored/run in float32)
        self.assertLess(np.mean(errs[-20:]), 5e-3,
                        f"RLS did not converge (tail err {np.mean(errs[-20:]):.2e})")

    def test_shared_P_equals_per_axis(self):
        """Shared-P matrix RLS == three independent per-axis RLS (module's efficiency claim)."""
        est = WIBAEstimator(self.ckpt, lam_ff=0.97, p0=5.0)
        # independent per-axis reference
        d = est.K + 1
        a_ax = [np.zeros(d) for _ in range(3)]
        P_ax = [np.eye(d) * 5.0 for _ in range(3)]
        lam = 0.97
        rng = np.random.default_rng(3)
        for t in range(50):
            fv = _fields(t + 100)
            est.predict(fv); phi = est._phi_cur
            y = rng.normal(size=3)
            for ax in range(3):
                Pph = P_ax[ax] @ phi
                k = Pph / (lam + phi @ Pph)
                a_ax[ax] = a_ax[ax] + k * (y[ax] - phi @ a_ax[ax])
                P_ax[ax] = (P_ax[ax] - np.outer(k, Pph)) / lam
            est.adapt(y)
        ref = np.stack(a_ax, axis=1)              # [d, 3]
        np.testing.assert_allclose(est.a, ref, atol=1e-9)


def _make_labeled_ckpt(path, labels, extra_fields=(), window=4, K=6, width=32, blocks=2):
    torch.manual_seed(0)
    frame_dim = BASIS_FRAME_DIM + sum(len(d) for _, d in extra_fields)
    net = WIBANet(window * frame_dim, K, width=width, blocks=blocks)
    in_dim = window * frame_dim
    torch.save({"net": net.state_dict(), "x_mean": np.zeros(in_dim, np.float32), "x_scale": np.ones(in_dim, np.float32),
                "a0": np.zeros((K + 1, 3 * len(labels)), np.float32), "window": window, "K": K,
                "frame_dim": frame_dim, "width": width, "blocks": blocks,
                "labels": list(labels), "extra_fields": [(n, list(d)) for n, d in extra_fields]}, path)


class TestEstimatorTorque(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_legacy_checkpoint_is_force_only(self):
        ckpt = os.path.join(self.tmp, "legacy.pth"); _make_ckpt(ckpt)
        est = WIBAEstimator(ckpt)
        self.assertEqual(est.labels, ("force",))
        est.predict(_fields(0))
        np.testing.assert_array_equal(est.get_disturbance_torque(), np.zeros(3))

    def test_torque_on_basis_starts_at_zero_and_keeps_force(self):
        ckpt = os.path.join(self.tmp, "legacy.pth"); _make_ckpt(ckpt)
        with_torque = WIBAEstimator(ckpt, lam_ff=0.97, p0=5.0, add_torque_on_basis=True)
        force_only = WIBAEstimator(ckpt, lam_ff=0.97, p0=5.0)
        self.assertEqual(with_torque.labels, ("force", "torque"))
        with_torque.predict(_fields(0))
        np.testing.assert_array_equal(with_torque.get_disturbance_torque(), np.zeros(3))
        rng = np.random.default_rng(7)
        for t in range(50):
            f, tq = rng.normal(size=3), rng.normal(size=3)
            with_torque.step(_fields(t), with_torque.measurement_for_labels(f, tq))
            force_only.step(_fields(t), f)
        np.testing.assert_allclose(with_torque.a[:, :3], force_only.a, atol=1e-12)
        np.testing.assert_allclose(with_torque.P, force_only.P, atol=1e-12)

    def test_measurement_order_follows_labels(self):
        ckpt = os.path.join(self.tmp, "torque.pth"); _make_labeled_ckpt(ckpt, ("torque",))
        est = WIBAEstimator(ckpt)
        np.testing.assert_array_equal(est.measurement_for_labels([1, 2, 3], [4, 5, 6]), [4, 5, 6])
        ckpt = os.path.join(self.tmp, "shared.pth"); _make_labeled_ckpt(ckpt, ("force", "torque"))
        est = WIBAEstimator(ckpt)
        np.testing.assert_array_equal(est.measurement_for_labels([1, 2, 3], [4, 5, 6]), [1, 2, 3, 4, 5, 6])

    def test_torque_rls_converges_with_extra_fields(self):
        extra = [("omega_dot_body", [0, 1, 2])]
        ckpt = os.path.join(self.tmp, "torque.pth"); _make_labeled_ckpt(ckpt, ("torque",), extra)
        est = WIBAEstimator(ckpt, lam_ff=1.0, p0=1e3)
        self.assertEqual(est.frame_dim, BASIS_FRAME_DIM + 3)
        rng = np.random.default_rng(1)
        a_true = rng.normal(size=(est.K + 1, 3))
        errs = []
        for t in range(400):
            fv = _fields(t); fv["omega_dot_body"] = rng.normal(size=3)
            est.predict(fv)
            y = est._phi_cur @ a_true
            errs.append(np.linalg.norm(est.get_disturbance_torque() - y))
            est.adapt(y)
        self.assertLess(np.mean(errs[-20:]), 5e-3)
        np.testing.assert_array_equal(est.get_disturbance_force(), np.zeros(3))


class TestEstimatorKalman(unittest.TestCase):
    """Kalman form of the online fit (noise={label: (q, r)}): per-group covariance, bounded P."""
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ckpt = os.path.join(self.tmp, "shared.pth")
        _make_labeled_ckpt(self.ckpt, ("force", "torque"))

    def test_converges_on_linear_target(self):
        est = WIBAEstimator(self.ckpt, p0=1e3, noise={"force": (0.0, 1e-4), "torque": (0.0, 1e-4)})
        rng = np.random.default_rng(0)
        a_true = rng.normal(size=(est.K + 1, 6))
        errs = []
        for t in range(400):
            est.predict(_fields(t))
            y = est._phi_cur @ a_true
            errs.append(np.linalg.norm(est.pred - y))
            est.adapt(y)
        self.assertLess(np.mean(errs[-20:]), 5e-3)

    def test_matches_scalar_kalman_per_axis(self):
        """Each output axis is the textbook scalar-measurement Kalman filter on its group's covariance."""
        noise = {"force": (1e-3, 4.0), "torque": (1e-4, 0.25)}
        est = WIBAEstimator(self.ckpt, p0=5.0, use_prior=False, noise=noise)
        d = est.K + 1
        a_ref = np.zeros((d, 6)); P_ref = {"force": np.eye(d) * 5.0, "torque": np.eye(d) * 5.0}
        rng = np.random.default_rng(4)
        for t in range(60):
            est.predict(_fields(t + 50)); phi = est._phi_cur
            y = rng.normal(size=6)
            for name, sl in (("force", slice(0, 3)), ("torque", slice(3, 6))):
                q, r = noise[name]
                P = P_ref[name]
                k = P @ phi / (phi @ P @ phi + r)
                for ax in range(sl.start, sl.stop):
                    a_ref[:, ax] = a_ref[:, ax] + k * (y[ax] - phi @ a_ref[:, ax])
                P_ref[name] = (np.eye(d) - np.outer(k, phi)) @ P + q * np.eye(d)
            est.adapt(y)
        np.testing.assert_allclose(est.a, a_ref, atol=1e-9)

    def test_covariance_stays_bounded_without_excitation(self):
        """RLS with forgetting winds P up when phi does not change; the Kalman form settles."""
        rls = WIBAEstimator(self.ckpt, lam_ff=0.95, p0=1.0)
        kf = WIBAEstimator(self.ckpt, p0=1.0, noise={"force": (1e-3, 1.0), "torque": (1e-3, 1.0)})
        for est in (rls, kf):
            for _ in range(400):
                est.step(_fields(0), np.zeros(6))   # the same frame every step: one excited direction only
        self.assertGreater(np.trace(rls.P), 1e6)
        self.assertLess(np.trace(kf.P_group["force"]), 10.0)

    def test_noise_must_cover_every_label(self):
        with self.assertRaises(ValueError):
            WIBAEstimator(self.ckpt, noise={"force": (1e-3, 1.0)})


class TestTrainerVariants(unittest.TestCase):
    """v1 (shared) and v2 (torque) trainer variants end to end on a tiny copy of the training data."""
    @classmethod
    def setUpClass(cls):
        import pandas as pd
        files = sorted(glob.glob(os.path.join(TRAIN, "*.csv")))[:2]
        if not files or "torque_disturb_sensed_raw" not in pd.read_csv(files[0], nrows=1).columns:
            raise unittest.SkipTest("training CSVs with torque columns not present")
        cls.tmp = tempfile.mkdtemp()
        for i, f in enumerate(files):
            pd.read_csv(f).head(120).to_csv(os.path.join(cls.tmp, f"c{i}.csv"), index=False)

    def _train(self, variant):
        from learning import wiba_trainer
        v = wiba_trainer.VARIANTS[variant]
        out = os.path.join(self.tmp, variant + ".pth")
        wiba_trainer.train_and_save(train_dir=self.tmp, out_path=out, seeds=(0,), epochs=2, verbose=False,
                                    labels=v["labels"], extra_fields=v["extra_fields"])
        return WIBAEstimator(out)

    def test_shared_variant(self):
        est = self._train("shared")
        self.assertEqual(est.labels, ("force", "torque"))
        self.assertEqual(est.a0.shape, (est.K + 1, 6))
        est.predict(_fields(3))
        self.assertEqual(est.pred.shape, (6,))

    def test_torque_variant(self):
        est = self._train("torque")
        self.assertEqual(est.labels, ("torque",))
        self.assertEqual(est.frame_dim, BASIS_FRAME_DIM)     # same features as the force basis, no label terms
        self.assertEqual(est.extra_fields, [])
        est.predict(_fields(3))
        self.assertEqual(est.get_disturbance_torque().shape, (3,))


if __name__ == "__main__":
    unittest.main()
