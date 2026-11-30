"""Tests for the bracketed inflow solve in BladeElementTheory.solve_v_i (step 4 fix A).

Uses the fitted P600 blade of p600_single_rotor_after_bemt_fit.yaml. The previous least_squares solve stalled at
non-roots when the axial wind exceeded its wind-independent initial guess (e.g. u = 9 m/s, pitch = 60 deg,
omega = 400 rad/s: 61 % thrust residual, thrust 10.47 N) and when the guess saturated at high omega (hover at
2600 rad/s: 18 % residual)."""
import unittest
import warnings
import numpy as np

import inflow_model.bet as bet
from inflow_model.blade_params import P600_Blade
from learning.bemt_traditional_fit.post_processing import _apply_fitted_params_to_blade

# fitted params used for p600_single_rotor_after_bemt_fit.yaml
# (learning/bemt_traditional_fit/single_propeller_param_fitter_users_guide.ipynb cell 8)
FITTED_PARAMS = [
    4.562, 1.855, 2.470, np.radians(11.507), np.radians(-7.920), np.radians(8.063),
    -0.354, -0.360, -0.466, 0.333, 0.280, 0.485, 0.184,
    0.059, -0.195, 0.035, 0.195, -0.077, -0.145, 0.097,
]
ELEMENTS = (1, 10, 25, 40, 55, 70, 80, 90, 95, 99)


def make_p600_bet():
    blade = P600_Blade()
    _apply_fitted_params_to_blade(FITTED_PARAMS, blade)
    return bet.BladeElementTheory(blade)


def wind_setup(u, pitch_deg):
    r_disk = bet.BladeElementTheory.pitch_rotor_disk_along_y_axis(np.radians(pitch_deg))
    return np.array([u, 0.0, 0.0]), np.zeros(3), r_disk


class TestInflowSolver(unittest.TestCase):
    def setUp(self):
        self.bet_instance = make_p600_bet()

    def max_relative_residual(self, u, pitch_deg, omega, is_ccw_blade=True):
        u_free, v_forward, r_disk = wind_setup(u, pitch_deg)
        worst = 0.0
        for i in ELEMENTS:
            y = i*self.bet_instance.dy + self.bet_instance.blade.y_min
            v_i = self.bet_instance.solve_v_i(y, u_free, v_forward, r_disk, omega, is_ccw_blade)
            residual, d_thrust_bet = self.bet_instance._get_thrust_difference_and_bet_thrust(
                v_i, y, u_free, v_forward, r_disk, omega, is_ccw_blade)
            worst = max(worst, abs(residual)/abs(d_thrust_bet))
            # down-flow branch: flow goes down through the disk
            self.assertGreater(v_i, self.bet_instance.get_axial_wind(u_free, v_forward, r_disk))
        return worst

    def test_residual_descent_like_wind(self):
        # u = 9, pitch = 60 deg: V_ax = 7.79 m/s > the old guess (6.4 m/s at 400 rad/s)
        self.assertLess(self.max_relative_residual(9.0, 60.0, 400.0), 1e-3)

    def test_residual_high_omega_hover(self):
        # u = 0, omega = 2600 rad/s: old guess saturated at 9.46 m/s, root ~40 m/s
        self.assertLess(self.max_relative_residual(0.0, 0.0, 2600.0), 1e-3)

    def test_residual_cw_blade(self):
        self.assertLess(self.max_relative_residual(9.0, 60.0, -400.0, is_ccw_blade=False), 1e-3)

    def test_thrust_descent_like_wind(self):
        u_free, v_forward, r_disk = wind_setup(9.0, 60.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no residual warning
            f_x, f_y, f_z, v_i = self.bet_instance.get_rotor_forces(u_free, v_forward, r_disk, 400.0, True)
        self.assertGreater(f_z, 12.8)  # old stalled solve: 10.47 N
        self.assertLess(f_z, 13.1)
        self.assertGreater(f_x, 0.0)   # old: -0.039 N (spurious negative in-plane drag)

    def test_regression_converged_cells(self):
        # cells where the old solver converged: forces from the original (least_squares-built) p600_single_rotor_after_bemt_fit.yaml.
        # The old least_squares stopped at xtol = ftol = 1e-6, so agreement is to ~1e-4 N, not to machine precision.
        reference = {  # (u, pitch_deg, omega): (f_x, f_z, v_i)
            (5.0, -60.0, 400.0): (7.13632953e-02, 1.02634771e+01, 4.01805381e+00),
            (3.0, 30.0, 1000.0): (1.02922904e-01, 7.50752811e+01, 1.63829650e+01),
        }
        for (u, pitch_deg, omega), (f_x_ref, f_z_ref, v_i_ref) in reference.items():
            u_free, v_forward, r_disk = wind_setup(u, pitch_deg)
            f_x, f_y, f_z, v_i = self.bet_instance.get_rotor_forces(u_free, v_forward, r_disk, omega, True)
            self.assertAlmostEqual(f_x, f_x_ref, delta=1e-4)
            self.assertAlmostEqual(f_z, f_z_ref, delta=1e-3)
            self.assertAlmostEqual(v_i, v_i_ref, delta=1e-4)
            self.assertAlmostEqual(f_y, 0.0, delta=1e-9)

    def test_residual_sign_at_bracket_ends(self):
        # residual > 0 at zero mass flux (v_i = V_ax) and < 0 at large v_i, so brentq is always bracketed
        for u, pitch_deg, omega in ((9.0, 60.0, 400.0), (0.0, 0.0, 2600.0), (15.0, 90.0, 200.0), (15.0, -60.0, 400.0)):
            u_free, v_forward, r_disk = wind_setup(u, pitch_deg)
            v_ax = self.bet_instance.get_axial_wind(u_free, v_forward, r_disk)
            y = 50*self.bet_instance.dy
            args = (y, u_free, v_forward, r_disk, omega, True)
            self.assertGreater(self.bet_instance.get_thrust_difference(np.array([max(v_ax, 0.0)]), *args), 0.0)
            self.assertLess(self.bet_instance.get_thrust_difference(np.array([max(v_ax, 0.0) + 100.0]), *args), 0.0)

    def test_guess_initial_v_i_unchanged(self):
        # still used by notebooks; wind independent, saturates at the end of the static-thrust data
        self.assertAlmostEqual(self.bet_instance.guess_initial_v_i(0.0, 600.0)[0],
                               self.bet_instance.guess_initial_v_i(0.0, 2600.0)[0])


if __name__ == '__main__':
    unittest.main()
