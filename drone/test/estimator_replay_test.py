import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drone import disturbance_estimator as de
from drone import estimator_replay as er
from learning import signal_post_processing as spp


def synthetic_log(n=400, seed=0):
    """Minimal log with every field the estimators read; measured = smooth sinusoid + noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)*er.DT
    q = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    log = {"t": t, "position": np.zeros((n, 3)), "q": q, "v": rng.normal(size=(n, 3)),
           "sensed_omega": rng.normal(size=(n, 3))*0.1, "f_ctrl_input": np.tile([0.0, 0.0, 40.0], (n, 1)),
           "torque_ctrl_input": np.zeros((n, 3)),
           spp.OMEGA_DOT_BODY: np.zeros((n, 3)), spp.TORQUE_CTRL_PREV: np.zeros((n, 3))}
    for r in range(4):
        log[f"rotor_{r}_rotation_spd"] = np.full((n, 1), 400.0)
        for k in ["sensed_wind_velocity", "local_wind_velocity", "velocity"]:
            log[f"rotor_{r}_{k}"] = np.zeros((n, 3))
    clean = np.outer(np.sin(2*np.pi*0.2*t), [1.0, -2.0, 3.0, 0.1, -0.2, 0.3])
    log["measured"] = clean + rng.normal(scale=0.05, size=clean.shape)
    return log


class TestFiltersAndMetrics(unittest.TestCase):
    def test_low_pass_steady_state_and_time_constant(self):
        x = np.ones((1000, 2))
        x[0] = 0.0
        y = er.low_pass(x, time_constant=0.3, dt=0.01)
        np.testing.assert_allclose(y[-1], 1.0, atol=1e-6)
        k = int(0.3/0.01)
        self.assertAlmostEqual(y[k, 0], 1 - np.exp(-1), delta=0.02)   # 63 % after one time constant

    def test_rmse_zero_for_identical_and_skips_startup(self):
        x = np.random.default_rng(1).normal(size=(500, 6))
        np.testing.assert_array_equal(er.rmse(x, x), np.zeros(6))
        y = x.copy()
        y[:10] += 100.0    # error only inside the start-up window; the low-pass carries it ~a few time constants
        self.assertGreater(er.rmse(y, x, skip_s=0.0).min(), 1.0)
        self.assertLess(er.rmse(y, x, skip_s=4.0).max(), 1e-3)


class TestReplay(unittest.TestCase):
    def test_baseline_replay_tracks_constant_measurement(self):
        log = synthetic_log()
        log["measured"] = np.tile([1.0, 2.0, 3.0, 0.1, 0.2, 0.3], (len(log["t"]), 1))
        estimate = er.replay(de.BaselineDisturbanceEstimator(er.DT), log)
        self.assertEqual(estimate.shape, (len(log["t"]), 6))
        np.testing.assert_allclose(estimate[-1], log["measured"][-1], rtol=0.05)

    def test_field_values_match_controller_names(self):
        fields = er.field_values(synthetic_log(n=5), 2)
        for name in ["q", "v", "sensed_omega",
                     "rotor_0_rotation_spd", "rotor_3_local_wind_velocity", "rotor_1_sensed_wind_velocity"]:
            self.assertIn(name, fields)
        for name in [spp.OMEGA_DOT_BODY, spp.TORQUE_CTRL_PREV]:     # torque label terms: never basis inputs
            self.assertNotIn(name, fields)
        self.assertEqual(np.ndim(fields["rotor_0_rotation_spd"]), 0)   # scalar, as the controller passes

    def test_replay_all_and_plots(self):
        log = synthetic_log()
        results = er.replay_all(log, {"baseline": lambda: de.BaselineDisturbanceEstimator(er.DT)})
        self.assertEqual(set(results), {"baseline"})
        self.assertEqual(results["baseline"]["rmse"].shape, (6,))
        fig = er.plot_replay(log, results, axes=(0, 4), t_range=(1.0, 3.0))
        self.assertEqual(len(fig.axes), 2)
        fig_bars = er.plot_rmse(results)
        self.assertEqual(len(fig_bars.axes), 2)
        plt.close("all")


if __name__ == '__main__':
    unittest.main()
