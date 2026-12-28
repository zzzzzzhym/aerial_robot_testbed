import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

import simulation.simulation_user_guide.simulation_user_guide as sug


def write_log(folder, name, n=300, e_x=0.1, f_err=1.0, f_est_key="f_disturb_est"):
    """A minimal full-log dump: constant position error e_x [m] along x and a force estimate f_err [N] off the
    measured disturbance (body frame, identity attitude)."""
    rows = []
    for _ in range(n):
        rows.append({"e_x": str([e_x, 0.0, 0.0]),
                     "position": str([e_x, 0.0, 0.0]),
                     "x_d": str([0.0, 0.0, 0.0]),
                     "pose": str(np.eye(3).tolist()),
                     "f_disturb_sensed_raw": str([1.0, 0.0, 0.0]),
                     "torque_disturb_sensed_raw": str([0.0, 0.0, 0.0]),
                     f_est_key: str([1.0 + f_err, 0.0, 0.0]),
                     "torque_disturb_est": str([0.0, 0.0, 0.5]),
                     "f_disturb_compensation": str([-(1.0 + f_err), 0.0, 0.0]),
                     "torque_disturb_compensation": str([0.0, 0.0, -0.5])})
    path = os.path.join(folder, name)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class TestLogResolution(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_latest_complete_log_wins_and_short_logs_are_skipped(self):
        write_log(self.dir, "20260101_000000_run_s0.csv", n=300)
        write_log(self.dir, "20260102_000000_run_s0.csv", n=100)       # newer but stopped early
        self.assertTrue(sug.resolve_log("*_run_s0.csv", 2.5, self.dir).endswith("20260101_000000_run_s0.csv"))
        self.assertTrue(sug.resolve_log("*_run_s0.csv", 0.0, self.dir).endswith("20260102_000000_run_s0.csv"))
        self.assertIsNone(sug.resolve_log("*_other.csv", 0.0, self.dir))

    def test_seed_expansion(self):
        self.assertEqual(sug.expand_logs({"logs": ["*_a_s{seed}.csv"], "seeds": [0, 2]}), ["*_a_s0.csv", "*_a_s2.csv"])
        self.assertEqual(sug.expand_logs({"logs": "x.csv"}), ["x.csv"])

    def test_run_name_strips_the_timestamp(self):
        self.assertEqual(sug.run_name("/a/20261224_000738_s9_free3on300_daiml_bemt_s0.csv"), "s9_free3on300_daiml_bemt_s0")
        self.assertEqual(sug.run_name("plain.csv"), "plain")


class TestSignals(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        import sim_logger
        self.out = sim_logger.Logger.load_full_log(write_log(self.dir, "20260101_000000_x.csv", e_x=0.2, f_err=1.5))

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_position_and_estimate_errors(self):
        np.testing.assert_allclose(sug.signal(self.out, "position"), 0.2)
        np.testing.assert_allclose(sug.signal(self.out, "force", "daiml"), 1.5)
        np.testing.assert_allclose(sug.signal(self.out, "torque", "daiml"), 0.5)

    def test_applied_estimate_is_recovered_from_the_compensation(self):
        f, tq = sug.estimate(self.out, "applied")
        np.testing.assert_allclose(f[0], [2.5, 0.0, 0.0])
        np.testing.assert_allclose(tq[0], [0.0, 0.0, 0.5])

    def test_contact_force_error_is_on_the_averaged_force(self):
        f = np.zeros((200, 3))
        f[::5, 0] = 10.0                                   # impulses: 10 N every 5th step = 2 N on average
        out = {"f_contact_measured": f, "f_contact_d": np.full(200, 5.0)}
        np.testing.assert_allclose(sug.signal(out, "contact_force")[50:150], 3.0)

    def test_window_rmse_and_moving_rms(self):
        e = np.r_[np.ones(100), 3 * np.ones(100)]
        self.assertAlmostEqual(sug.window_rmse(e, 0.0, 1.0), 1.0)
        self.assertAlmostEqual(sug.window_rmse(e, 1.0, 2.0), 3.0)
        np.testing.assert_allclose(sug.moving_rms(np.full(50, 2.0), 0.1)[10:40], 2.0)
        self.assertIs(sug.moving_rms(e, 0.0), e)


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        for s, ex in ((0, 0.1), (1, 0.3)):
            write_log(self.dir, f"20260101_00000{s}_a_s{s}.csv", e_x=ex, f_err=1.0)
        write_log(self.dir, "20260101_000009_b_s0.csv", e_x=0.2, f_err=0.5, f_est_key="f_disturb_est_wiba")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_rmse_rows_average_over_the_group(self):
        import matplotlib
        matplotlib.use("Agg")
        cfg = {"comparisons": {"t": {"t_end": 3.0, "windows": [[0, 1]], "signals": ["position", "force"],
                                     "groups": {"A": {"logs": ["*_a_s{seed}.csv"], "seeds": [0, 1], "family": "daiml_bemt",
                                                      "estimator": "daiml"},
                                                "B": {"logs": ["*_b_s0.csv"], "estimator": "wiba"}}}}}
        fig, rows = sug.compare(cfg, "t", runs_dir=self.dir)
        r = {(x["signal"], x["group"]): x for x in rows}
        self.assertEqual(r[("position", "A")]["n"], 2)
        self.assertAlmostEqual(r[("position", "A")]["whole"], 0.2)          # mean of 0.1 and 0.3
        self.assertAlmostEqual(r[("force", "B")]["0-1 s"], 0.5)
        self.assertEqual(len(fig.axes), 4)

    def test_summary_over_comparisons(self):
        import matplotlib
        matplotlib.use("Agg")
        groups = {"A": {"logs": ["*_a_s{seed}.csv"], "seeds": [0, 1], "estimator": "daiml"}}
        cfg = {"comparisons": {"c1": {"t_end": 3.0, "groups": groups},
                               "c2": {"t_end": 3.0, "groups": {"A": {"logs": ["*_a_s1.csv"], "estimator": "daiml"}}},
                               "s": {"kind": "summary", "window": [0, 3], "signals": ["position"],
                                     "of": {"one": "c1", "two": "c2"}}}}
        fig, rows = sug.compare(cfg, "s", runs_dir=self.dir)
        r = {x["condition"]: x for x in rows}
        self.assertAlmostEqual(r["one"]["rmse"], 0.2)
        self.assertAlmostEqual(r["two"]["rmse"], 0.3)
        self.assertEqual(r["one"]["n"], 2)


    def test_xz_overlay_picks_the_run_closest_to_the_group_mean(self):
        import matplotlib
        matplotlib.use("Agg")
        write_log(self.dir, "20260101_000005_a_s2.csv", e_x=0.25, f_err=1.0)     # a: 0.1, 0.3, 0.25 -> mean 0.217
        groups = {"A": {"logs": ["*_a_s{seed}.csv"], "seeds": [0, 1, 2], "estimator": "daiml"},
                  "B": {"logs": ["*_b_s0.csv"], "estimator": "wiba"}}
        cfg = {"comparisons": {"c1": {"t_end": 3.0, "groups": groups},
                               "o": {"kind": "xz_overlay", "of": {"P": "c1"}, "walls": {"P": -0.5}}}}
        fig, rows = sug.compare(cfg, "o", runs_dir=self.dir)
        r = {x["group"]: x for x in rows}
        self.assertEqual(r["A"]["run"], "a_s2")
        self.assertAlmostEqual(r["A"]["rmse"], (0.1 + 0.3 + 0.25) / 3)
        self.assertEqual(r["B"]["n"], 1)
        self.assertEqual(len(fig.axes), 1)

    def test_trace_masks_rows_far_off_the_reference(self):
        out = {"position": np.array([[0.1, 0, 0], [0.2, 0, 0], [4e3, 0, 2e4]]), "x_d": np.zeros((3, 3))}
        pos = sug.trace(out, 3)
        self.assertTrue(np.all(np.isfinite(pos[:2])))
        self.assertTrue(np.all(np.isnan(pos[2])))


class TestConfig(unittest.TestCase):
    def test_shipped_config_is_complete(self):
        cfg = sug.load_config()
        self.assertIn(cfg["selected_task"], ("run", "inspect", "compare"))
        self.assertIn(cfg["selected_comparison"], cfg["comparisons"])
        for name, c in cfg["comparisons"].items():
            if c.get("kind") in ("summary", "xz_overlay"):
                for sub in c["of"].values():
                    self.assertIn(sub, cfg["comparisons"], name)
            else:
                self.assertTrue(c["groups"], name)
        sug.build_trajectory(cfg["run"]["trajectory"])
        sug.build_disturbance_model(cfg["run"]["disturbance_model"])


if __name__ == "__main__":
    unittest.main()
