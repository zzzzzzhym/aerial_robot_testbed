import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from inflow_model.airfoil.aero_coeff import BandCorrectedAeroCoefficients
from learning.bemt_traditional_fit.fit_plotter import FitPlotter


class TestPlotAeroCoefficientCorrection(unittest.TestCase):
    def test_corrected_curve_passes_through_knot_offsets(self):
        knots = np.radians([-180.0, -90.0, 0.0, 90.0])
        coeffs = BandCorrectedAeroCoefficients(cl_knots=knots, cl_offsets=[0.1, -0.2, 0.3, 0.0],
                                               cd_knots=knots, cd_offsets=[0.0, 0.1, 0.0, -0.1])
        fig = FitPlotter.plot_aero_coefficient_correction(coeffs, cl_limit=0.5, cd_limit=0.2)
        ax_cl, ax_cd = fig.axes
        classical, corrected, markers = ax_cl.lines[0], ax_cl.lines[1], ax_cl.lines[2]
        diff = corrected.get_ydata() - classical.get_ydata()
        alpha_deg = corrected.get_xdata()
        self.assertAlmostEqual(diff[np.argmin(np.abs(alpha_deg - 0.0))], 0.3, places=6)
        self.assertAlmostEqual(diff[np.argmin(np.abs(alpha_deg + 90.0))], -0.2, places=6)
        np.testing.assert_allclose(markers.get_xdata(), [-180.0, -90.0, 0.0, 90.0])
        self.assertEqual(len(ax_cd.lines), 3)
        plt.close("all")


if __name__ == '__main__':
    unittest.main()
