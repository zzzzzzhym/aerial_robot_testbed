import os
import sys
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # plotter's own bare imports
from simulation import plotter


def figure8_log(n=200, offset=0.0):
    t = np.arange(n)*0.01
    x_d = np.stack([np.sin(t), np.zeros(n), np.sin(2*t)], axis=1)
    position = x_d + offset
    return {"x_d": x_d, "position": position, "e_x": position - x_d}


class TestPositionRmse(unittest.TestCase):
    def test_constant_offset(self):
        self.assertAlmostEqual(plotter.position_rmse(figure8_log(offset=0.1)), np.sqrt(3)*0.1)

    def test_start_fraction_skips_start(self):
        log = figure8_log()
        log["e_x"][:100] = 1.0      # error only in the first half
        self.assertGreater(plotter.position_rmse(log), 1.0)
        self.assertEqual(plotter.position_rmse(log, start_fraction=0.5), 0.0)


class TestPlotTrackingComparison(unittest.TestCase):
    def test_one_panel_per_run_with_reference_and_trace(self):
        loggers = {"run a": figure8_log(offset=0.1), "run b": figure8_log()}
        fig = plotter.plot_tracking_comparison(loggers, title="t")
        self.assertEqual(len(fig.axes), 2)
        for ax, label in zip(fig.axes, loggers):
            self.assertEqual(ax.get_title(), label)
            self.assertEqual(len(ax.lines), 2)       # reference + actual
        plt.close("all")


if __name__ == '__main__':
    unittest.main()
