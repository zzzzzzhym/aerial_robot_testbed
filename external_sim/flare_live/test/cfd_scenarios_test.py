import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import external_sim.flare_live.cfd_scenarios as cs


class TestFans(unittest.TestCase):
    def test_throttle_follows_the_schedule(self):
        fans = cs.Fans([(4.0, 0.0, 1.5708)], [(7.0, 0.0), (4.0, 0.6)])
        self.assertEqual(fans.schedule, [(4.0, 0.6), (7.0, 0.0)])
        self.assertEqual([fans.throttle(t) for t in (0.0, 3.99, 4.0, 6.5, 7.0, 11.0)], [0.0, 0.0, 0.6, 0.6, 0.0, 0.0])

    def test_fans_are_added_before_start_and_driven_with_the_rotor_inputs(self):
        class FakeP600:
            def configure_sim_environment(self, *a): self.configured = True
            def resolve_io_handles(self): self.resolved = True
            def set_motor_throttles(self, speeds): return {"m0": 0.1}
        api = MagicMock(); api.find.side_effect = lambda path: f"h:{path}"
        api.ws.clone_object.side_effect = ["fanh0", "fanh1"]
        cs.install_fans(cs.Fans([(4.0, 0.2, 1.5708), (4.0, -0.3, 1.5708)], [(0.02, 0.6)]), FakeP600)
        d = FakeP600(); d.main_api = api; d.dt = 0.01
        d.configure_sim_environment(None, None, None)
        self.assertEqual([c.args for c in api.ws.clone_object.call_args_list], [("h:p600/fr", None)] * 2)
        for h, name, z in (("fanh0", "fan0", 0.2), ("fanh1", "fan1", -0.3)):
            props = {c.args[1]: c.args[2] for c in api.set_property.call_args_list if c.args[0] == h}
            self.assertEqual((props["name"], props["position.x"], props["position.z"], props["rotation.y"]),
                             (name, 4.0, z, 1.5708))
        d.resolve_io_handles()
        self.assertEqual(d.fan_motors, ["h:fan0/motor", "h:fan1/motor"])
        d.i = 1; self.assertEqual(d.set_motor_throttles(None), {"m0": 0.1, "h:fan0/motor": 0.0, "h:fan1/motor": 0.0})
        d.i = 2; self.assertEqual(d.set_motor_throttles(None), {"m0": 0.1, "h:fan0/motor": 0.6, "h:fan1/motor": 0.6})


class TestSetUp(unittest.TestCase):
    def set_up(self, scenario, estimator, output_prior=300.0, omega=1.0, **kw):
        sim = MagicMock()
        with patch.object(cs.manager, "Manager", return_value=sim), \
                patch.object(cs.de, "WIBADisturbanceEstimator") as wiba, \
                patch.object(cs.de, "DaimlDisturbanceEstimator") as daiml, \
                patch.object(cs, "install_fans") as install, \
                patch.object(cs.drone.disturbance_model, "WindEffectNearWall") as wind:
            out = cs.set_up(scenario, estimator, "m", output_prior, omega=omega, **kw)
        self.wind = wind.call_args.kwargs
        return sim, out[1], wiba, daiml, install

    def test_wall_scene_trajectory_and_wind(self):
        sim, *_ = self.set_up("wall", "daiml")
        kw = sim.set_up.call_args.kwargs
        self.assertEqual(kw["dynamics"], "cfd_wall_contact")
        self.assertEqual(kw["trajectory"].x_offset, 0.5)
        self.assertEqual(kw["trajectory"].omega, 1.0)
        np.testing.assert_array_equal(self.wind["wall_origin"], [-0.5, 0.0, 0.0])
        np.testing.assert_array_equal(self.wind["u_free"], [-7.0, 0.0, -1.0])

    def test_lap_rate(self):
        sim, *_ = self.set_up("free", "daiml", omega=2.0)
        self.assertEqual(sim.set_up.call_args.kwargs["trajectory"].lap_period, np.pi)

    def test_surging_figure8(self):
        sim, *_ = self.set_up("free", "daiml", surge=0.4)
        traj = sim.set_up.call_args.kwargs["trajectory"]
        self.assertIsInstance(traj, cs.drone.trajectory.SurgingFigure8)
        self.assertEqual((traj.beta, traj.n_surges), (0.4, 4))
        sim, *_ = self.set_up("free", "daiml")
        self.assertNotIsInstance(sim.set_up.call_args.kwargs["trajectory"], cs.drone.trajectory.SurgingFigure8)

    def test_free_scene_has_no_wall_and_no_fans(self):
        sim, _, _, _, install = self.set_up("free", "wiba")
        self.assertLess(self.wind["wall_origin"][0], -10)
        np.testing.assert_array_equal(self.wind["u_free"], [-3.0, 0.0, 0.0])
        install.assert_not_called()

    def test_fan_scene_installs_the_fans(self):
        *_, install = self.set_up("fan_gust", "wiba")
        fans = install.call_args.args[0]
        self.assertEqual(fans.mounts, cs.FAN_MOUNTS)
        self.assertEqual([fans.throttle(t) for t in (3.9, 5.0, 7.0, 9.0, 11.5)], [0.0, 0.9, 0.0, 0.9, 0.0])

    def test_estimator_is_selected_with_the_output_space_observer(self):
        sim, est, wiba, daiml, _ = self.set_up("free", "wiba")
        ctrl = sim.scenario.controller
        self.assertIs(est, wiba.return_value)
        self.assertIs(ctrl.wiba_disturbance_estimator, est)
        self.assertEqual(ctrl.disturbance_estimator_choice, cs.drone.controller.DisturbanceEstimatorChoice.WIBA)
        est.use_output_space_observer.assert_called_once_with(300.0)
        self.assertTrue(ctrl.is_measuring_applied_wrench)
        sim, est, wiba, daiml, _ = self.set_up("free", "daiml", output_prior=0)
        self.assertIs(est, daiml.return_value)
        est.use_output_space_observer.assert_not_called()

    def test_baseline_uses_the_controllers_phi_one_estimator(self):
        unit = MagicMock(mean=-1.5, scale=0.4)
        with patch.object(cs.de, "BaselineDisturbanceEstimator") as base:
            sim, est, wiba, daiml, _ = self.set_up("fan_gust", "baseline")
        ctrl = sim.scenario.controller
        self.assertIs(est, base.return_value)
        self.assertIs(ctrl.baseline_disturbance_estimator, est)
        daiml.assert_called_once_with("m", 0.01)   # the label normalization comes from the DAIML checkpoint
        mean, scale = base.call_args.args[1:]
        self.assertEqual(len(mean), len(daiml.return_value.axes))
        self.assertEqual(ctrl.disturbance_estimator_choice, cs.drone.controller.DisturbanceEstimatorChoice.BASELINE)
        est.use_output_space_observer.assert_called_once_with(300.0)
        wiba.assert_not_called()

    def test_wind_and_wall_overrides(self):
        sim, *_ = self.set_up("free", "daiml", wind=(-2.0, 0.0, -5.0), wall=-0.5)
        np.testing.assert_array_equal(self.wind["u_free"], [-2.0, 0.0, -5.0])
        np.testing.assert_array_equal(self.wind["wall_origin"], [-0.5, 0.0, 0.0])
        self.assertEqual(sim.set_up.call_args.kwargs["trajectory"].x_offset, cs.WALL_X_OFFSET)
        sim, *_ = self.set_up("wall", "daiml", wall=None)
        self.assertLess(self.wind["wall_origin"][0], -10)
        self.assertEqual(sim.set_up.call_args.kwargs["trajectory"].x_offset, 0.0)


class TestContact(unittest.TestCase):
    def test_contact_scene_flies_the_wall_task_with_contact_sensing(self):
        sim = MagicMock()
        with patch.object(cs.manager, "Manager", return_value=sim), \
                patch.object(cs.de, "DaimlDisturbanceEstimator"), \
                patch.object(cs.drone.disturbance_model, "WindEffectNearWall") as wind:
            cs.set_up("contact", "daiml", "m", contact_force=4.0, k_force=0.5)
        traj = sim.set_up.call_args.kwargs["trajectory"]
        self.assertIsInstance(traj, cs.drone.trajectory.WallPushAndSlide)
        self.assertEqual((traj.wall_x, traj.force), (-0.5, 4.0))
        np.testing.assert_array_equal(wind.call_args.kwargs["wall_origin"], [-0.5, 0.0, 0.0])
        ctrl = sim.scenario.controller
        self.assertEqual(ctrl.k_contact_force, 0.5)
        self.assertTrue(callable(ctrl.contact_wrench_source))

    def test_contact_wrench_only_in_contact(self):
        traj = cs.drone.trajectory.WallPushAndSlide(wall_x=-0.5)
        dyn = MagicMock()
        dyn.get_extended_world_perception.return_value.contact_force = np.array([2.0, 0.0, 1.0])
        dyn.get_dynamics_output.return_value = MagicMock(position=np.array([0.4, 0.0, 0.0]), pose=np.eye(3))
        traj.step_reference_state(1.0)                                    # hovering, tip 0.4 m off the wall (0.5 m rod)
        f, lever = cs.contact_wrench(dyn, traj, -1.0)
        np.testing.assert_array_equal(f, np.zeros(3))
        np.testing.assert_array_equal(lever, cs.TIP_BODY)
        dyn.get_dynamics_output.return_value.position = np.array([0.01, 0.0, 0.0])   # tip at the wall
        np.testing.assert_array_equal(cs.contact_wrench(dyn, traj, -1.0)[0], [-2.0, 0.0, -1.0])
        dyn.get_dynamics_output.return_value.position = np.array([0.4, 0.0, 0.0])
        traj.step_reference_state(6.0)                                    # pushing
        np.testing.assert_array_equal(cs.contact_wrench(dyn, traj, 1.0)[0], [2.0, 0.0, 1.0])

    def test_contact_summary(self):
        n = 1000
        L = {"f_contact_normal": [[5.0, 0.0, 0.0]] * n, "f_contact_d": [5.0] * n, "e_x": [[0.0, 0.0, 0.1]] * n}
        L["f_contact_normal"][-100:] = [[0.0, 0.0, 0.0]] * 100
        out = cs.contact_summary(L, 1.0)
        self.assertIn("lost 0.23", out)          # 0.5 s mean below 0.5 N on the last ~75 of the 350 samples after 6.5 s
        self.assertIn("z rmse 0.100", out)
        L["f_contact_normal"] = [[10.0 if i % 5 == 0 else 0.0, 0.0, 0.0] for i in range(n)]   # impulses, 2 N average
        L["f_contact_d"] = [2.0] * n
        self.assertIn("mean 1.96 N, lost 0.00", cs.contact_summary(L, 1.0))


class TestFieldSubstitutes(unittest.TestCase):
    def test_missing_wall_field_is_a_scaled_collected_field(self):
        import external_sim.flare_live.cfd_wind_field_lookup.vtk_reader as vr
        calls = []

        def fake_load(self, wind, wall_distance=None):
            calls.append((tuple(wind), wall_distance))
            self.mesh = MagicMock(point_data={"velocity": np.array([[-7.0, 0.0, -1.0]])})
            self.free_stream_velocity = np.array(wind, float)
        with patch.object(vr.VtkReader, "load_mesh_by_wind_velocity", fake_load):
            cs.install_field_substitutes({(-9.0, 0.0, -1.0): ((-7.0, 0.0, -1.0), 9.0 / 7.0)})
            r = vr.VtkReader("lib")
            r.load_mesh_by_wind_velocity(np.array([-9.0, 0.0, -1.0]), -0.5)
            np.testing.assert_allclose(r.mesh.point_data["velocity"], [[-9.0, 0.0, -9.0 / 7.0]])
            np.testing.assert_array_equal(r.free_stream_velocity, [-9.0, 0.0, -1.0])
            r.load_mesh_by_wind_velocity(np.array([-5.0, 0.0, 3.0]), -0.5)
        self.assertEqual(calls, [((-7.0, 0.0, -1.0), -0.5), ((-5.0, 0.0, 3.0), -0.5)])


if __name__ == "__main__":
    unittest.main()
