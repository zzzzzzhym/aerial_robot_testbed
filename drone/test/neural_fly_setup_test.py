import unittest
import numpy as np

import drone.parameters as params
import drone.trajectory as trajectory


class TestMockNeuralFlyByP600(unittest.TestCase):
    def setUp(self):
        self.p600 = params.P600()
        self.mock = params.MockNeuralFlyByP600()

    def test_thrust_to_weight_ratio(self):
        ratio = 4*self.mock.f_motor_max/(self.mock.m*params.Environment.g)
        self.assertAlmostEqual(ratio, 2.2, places=6)

    def test_mass(self):
        self.assertAlmostEqual(self.mock.m, 4.85, places=2)

    def test_geometry_inherited_from_p600(self):
        np.testing.assert_array_almost_equal(self.mock.inertia, self.p600.inertia)
        np.testing.assert_array_almost_equal(self.mock.m_thrust_to_wrench, self.p600.m_thrust_to_wrench)
        self.assertEqual(self.mock.is_ccw_blade, self.p600.is_ccw_blade)

    def test_hover_thrust_per_rotor_below_max(self):
        f_hover = self.mock.m*params.Environment.g/4
        self.assertLess(f_hover, self.mock.f_motor_max)


class TestNeuralFlyFigure8(unittest.TestCase):
    def test_position_matches_spec(self):
        traj = trajectory.NeuralFlyFigure8()
        for t in np.linspace(0, 10, 37):
            traj.step_reference_state(t)
            np.testing.assert_array_almost_equal(
                traj.x_d, [1.25 + 1.25*np.sin(t), 0.0, 0.75*np.sin(2*t)])
            np.testing.assert_array_almost_equal(
                traj.v_d, [1.25*np.cos(t), 0.0, 1.5*np.cos(2*t)])
            np.testing.assert_array_almost_equal(
                traj.x_d_dot2, [-1.25*np.sin(t), 0.0, -3.0*np.sin(2*t)])

    def test_derivatives_consistent_by_finite_difference(self):
        traj = trajectory.NeuralFlyFigure8()
        h = 1e-5
        for t in [0.0, 0.7, 2.1, 4.4]:
            traj.step_reference_state(t + h)
            plus = [traj.x_d, traj.v_d, traj.x_d_dot2, traj.x_d_dot3]
            traj.step_reference_state(t - h)
            minus = [traj.x_d, traj.v_d, traj.x_d_dot2, traj.x_d_dot3]
            traj.step_reference_state(t)
            derivs = [traj.v_d, traj.x_d_dot2, traj.x_d_dot3, traj.x_d_dot4]
            for p, m, d in zip(plus, minus, derivs):
                np.testing.assert_allclose((p - m)/(2*h), d, atol=1e-5)

    def test_limits_from_spec(self):
        traj = trajectory.NeuralFlyFigure8()
        t_span = np.linspace(0, traj.lap_period, 20001)
        pos, spd, acc = [], [], []
        for t in t_span:
            traj.step_reference_state(t)
            pos.append(traj.x_d.copy())
            spd.append(np.linalg.norm(traj.v_d))
            acc.append(np.linalg.norm(traj.x_d_dot2))
        pos = np.array(pos)
        self.assertAlmostEqual(pos[:, 0].min(), 0.0, places=4)
        self.assertAlmostEqual(pos[:, 0].max(), 2.5, places=4)
        self.assertAlmostEqual(pos[:, 2].max(), 0.75, places=4)
        self.assertAlmostEqual(max(spd), 1.953, places=2)
        self.assertAlmostEqual(max(acc), 3.14, places=1)

    def test_init_state_and_protocol_time(self):
        traj = trajectory.NeuralFlyFigure8()
        traj.set_init_state()
        np.testing.assert_array_almost_equal(traj.init_x, [1.25, 0.0, 0.0])
        np.testing.assert_array_almost_equal(traj.init_v, [1.25, 0.0, 1.5])
        self.assertAlmostEqual(traj.get_total_time(), 7*2*np.pi)
        self.assertAlmostEqual(traj.get_eval_start_time(), 2*np.pi)

    def test_x_offset_moves_position_only(self):
        ref, shifted = trajectory.NeuralFlyFigure8(), trajectory.NeuralFlyFigure8(x_offset=0.5)
        np.testing.assert_array_almost_equal(shifted.init_x, ref.init_x + [0.5, 0.0, 0.0])
        for t in (0.0, 1.3, 5.0):
            ref.step_reference_state(t); shifted.step_reference_state(t)
            np.testing.assert_array_almost_equal(shifted.x_d, ref.x_d + [0.5, 0.0, 0.0])
            for a, b in ((shifted.v_d, ref.v_d), (shifted.x_d_dot2, ref.x_d_dot2), (shifted.x_d_dot4, ref.x_d_dot4)):
                np.testing.assert_array_equal(a, b)


class TestSurgingFigure8(unittest.TestCase):
    def test_beta_zero_is_the_neural_fly_figure8(self):
        ref, surge = trajectory.NeuralFlyFigure8(x_offset=0.5), trajectory.SurgingFigure8(x_offset=0.5, beta=0.0)
        for t in (0.0, 1.3, 5.0):
            ref.step_reference_state(t); surge.step_reference_state(t)
            for a, b in ((ref.x_d, surge.x_d), (ref.v_d, surge.v_d), (ref.x_d_dot2, surge.x_d_dot2),
                         (ref.x_d_dot3, surge.x_d_dot3), (ref.x_d_dot4, surge.x_d_dot4)):
                np.testing.assert_allclose(a, b, atol=1e-12)

    def test_derivatives_consistent_by_finite_difference(self):
        traj = trajectory.SurgingFigure8()
        h = 1e-5
        for t in [0.0, 0.7, 2.1, 4.4]:
            traj.step_reference_state(t + h)
            plus = [traj.x_d, traj.v_d, traj.x_d_dot2, traj.x_d_dot3]
            traj.step_reference_state(t - h)
            minus = [traj.x_d, traj.v_d, traj.x_d_dot2, traj.x_d_dot3]
            traj.step_reference_state(t)
            derivs = [traj.v_d, traj.x_d_dot2, traj.x_d_dot3, traj.x_d_dot4]
            for p, m, d in zip(plus, minus, derivs):
                np.testing.assert_allclose((p - m)/(2*h), d, atol=1e-4)

    def test_same_path_and_lap_with_surging_speed(self):
        ref, traj = trajectory.NeuralFlyFigure8(), trajectory.SurgingFigure8()
        for k in range(3):     # same point after every whole lap
            t = k*traj.lap_period
            ref.step_reference_state(t); traj.step_reference_state(t)
            np.testing.assert_allclose(traj.x_d, ref.x_d, atol=1e-12)
        spd, acc = [], []
        for t in np.linspace(0, traj.lap_period, 20001):
            traj.step_reference_state(t)
            spd.append(np.linalg.norm(traj.v_d)); acc.append(traj.x_d_dot2.copy())
            ref.step_reference_state(traj.phase(t)[0])     # the same point of the path (omega = 1: time = phase)
            np.testing.assert_allclose(traj.x_d, ref.x_d, atol=1e-12)
        acc = np.array(acc)
        self.assertAlmostEqual(min(spd), 0.52, places=2)
        self.assertAlmostEqual(max(spd), 2.73, places=2)
        self.assertLess(np.abs(acc[:, 2]).max(), 4.5)


class TestWallPushAndSlide(unittest.TestCase):
    def test_phases(self):
        traj = trajectory.WallPushAndSlide(wall_x=-0.5, tip_offset_x=0.5, standoff=0.4, t_approach=3.0,
                                           approach_duration=2.0, force=5.0, force_ramp=1.0, t_slide=6.5,
                                           touch_gap=0.03)
        np.testing.assert_allclose(traj.init_x, [0.43, 0.0, 0.0])
        np.testing.assert_allclose(traj.init_v, np.zeros(3))
        traj.step_reference_state(2.0)
        self.assertEqual(traj.f_contact_d, 0.0)
        traj.step_reference_state(4.0)                        # half way: cosine profile
        self.assertAlmostEqual(traj.x_d[0], 0.23)
        self.assertEqual(traj.f_contact_d, 0.0)
        traj.step_reference_state(5.5)
        self.assertAlmostEqual(traj.x_d[0], 0.03)             # approach ends 3 cm short of the wall
        self.assertAlmostEqual(traj.f_contact_d, 2.5)
        traj.step_reference_state(8.5)                        # half a slide period: lowest point
        self.assertAlmostEqual(traj.f_contact_d, 5.0)
        self.assertAlmostEqual(traj.x_d[2], -0.6)
        np.testing.assert_allclose(traj.contact_normal, [1.0, 0.0, 0.0])
        self.assertEqual(traj.get_log_data()["f_contact_d"], 5.0)

    def test_derivatives_consistent_by_finite_difference(self):
        traj = trajectory.WallPushAndSlide()
        h = 1e-6
        for t in [1.0, 3.4, 4.2, 6.1, 9.3]:
            traj.step_reference_state(t + h)
            plus = [traj.x_d, traj.v_d, traj.x_d_dot2, traj.x_d_dot3]
            traj.step_reference_state(t - h)
            minus = [traj.x_d, traj.v_d, traj.x_d_dot2, traj.x_d_dot3]
            traj.step_reference_state(t)
            derivs = [traj.v_d, traj.x_d_dot2, traj.x_d_dot3, traj.x_d_dot4]
            for p, m, d in zip(plus, minus, derivs):
                np.testing.assert_allclose((p - m)/(2*h), d, atol=1e-4)


if __name__ == '__main__':
    unittest.main()
