import sys
import types
import unittest
from unittest.mock import MagicMock, patch
import numpy as np


_inserted_stubs = []


def _stub_module(name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    if name not in sys.modules:
        sys.modules[name] = mod
        _inserted_stubs.append(name)
    return mod


# Stub all external dependencies before importing main_process
_flarelive_session = types.ModuleType("external_sim.flare_live.flarelive_session")
_flarelive_session.FlareLiveSession = MagicMock
_flarelive_session.SCENE_P600_WALL_CONTACT = "p600_wall_contact.fll"
_flarelive_session.FLUID_SYSTEM = "simexp.blocks_fluid.solver"
_flarelive_session.WIND_FIELD_VTK_DIR = "wind_field_vtk"
_real_flarelive_session = sys.modules.get("external_sim.flare_live.flarelive_session")
sys.modules["external_sim.flare_live.flarelive_session"] = _flarelive_session   # no simulator in unit tests
_sim_iface = _stub_module("simulation.interface",
                           DynamicsOutput=MagicMock,
                           ExtendedWorldPerception=MagicMock,
                           ControllerOutput=MagicMock)
_sim_scenario = _stub_module("simulation.scenario", Dynamics=object)
_stub_module("simulation", interface=_sim_iface, scenario=_sim_scenario)
_stub_module("drone.utils", convert_quaternion_to_rotation_matrix=MagicMock(return_value=np.eye(3)))
_stub_module("drone.propeller", Propeller=MagicMock)
_stub_module("drone.parameters", Multicopter=MagicMock)
_stub_module("drone.dynamics_state", State=MagicMock)
_stub_module("drone.disturbance_model", WindEffectNearWall=MagicMock)
_stub_module("drone.rotor", RotorSet=MagicMock)
_drone = _stub_module("drone")
for _attr in ("parameters", "propeller", "dynamics_state", "disturbance_model", "rotor", "utils"):
    setattr(_drone, _attr, sys.modules[f"drone.{_attr}"])
_stub_module("external_sim.flare_live.cfd_wind_field_lookup.vtk_reader")
_stub_module("external_sim.flare_live.cfd_wind_field_lookup")

import external_sim.flare_live.main_process as _mp  # noqa: E402

# later imports get the real modules
del sys.modules["external_sim.flare_live.main_process"]
for _name in _inserted_stubs:
    del sys.modules[_name]
if _real_flarelive_session is not None:
    sys.modules["external_sim.flare_live.flarelive_session"] = _real_flarelive_session
else:
    del sys.modules["external_sim.flare_live.flarelive_session"]

# Unbound references to the methods under test — works regardless of how P600 was resolved
_get_rotor_forces_body_frame = _mp.P600.get_rotor_forces_body_frame
_save_dynamics_state = _mp.P600.save_dynamics_state


def _make_self(extra_attrs=None):
    """Minimal namespace that stands in for `self` when calling unbound P600 methods."""
    import types
    ns = types.SimpleNamespace(
        rotor_force_getters=[object(), object(), object(), object()],
    )
    if extra_attrs:
        for k, v in extra_attrs.items():
            setattr(ns, k, v)
    return ns


class TestGetRotorForcesBodyFrame(unittest.TestCase):

    def test_returns_3d_slice_per_getter(self):
        self_ = _make_self()
        full_output = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        reply = MagicMock()
        reply.get_output_of.return_value = full_output

        forces = _get_rotor_forces_body_frame(self_, reply)

        self.assertEqual(len(forces), 4)
        for f in forces:
            np.testing.assert_array_equal(f, [1.0, 2.0, 3.0])

    def test_each_getter_queried_once(self):
        self_ = _make_self()
        reply = MagicMock()
        reply.get_output_of.return_value = [0.0, 0.0, 5.0]

        _get_rotor_forces_body_frame(self_, reply)

        self.assertEqual(reply.get_output_of.call_count, 4)
        for getter, call in zip(self_.rotor_force_getters, reply.get_output_of.call_args_list):
            self.assertIs(call.args[0], getter)


class TestSaveDynamicsStateRotorForce(unittest.TestCase):

    def _make_body_state(self):
        # 19-element body state: pos(0:3) quat(3:7) vel(7:10) omega(10:13) acc(13:16) alpha(16:19)
        data = np.zeros(19)
        data[3] = 1.0  # quaternion w=1 (identity)
        return data

    def test_set_force_from_body_frame_called_for_each_rotor(self):
        mock_rotor_set = MagicMock()
        mock_rotor_set.rotors = [MagicMock(), MagicMock(), MagicMock(), MagicMock()]
        self_ = _make_self({
            "rotors": mock_rotor_set,
            "background_wind_reader": MagicMock(**{"get_velocity_at.return_value": np.zeros(3)}),
        })

        body_state_data = self._make_body_state()
        flow_speeds = [np.zeros(3)] * 4
        rotation_speed = np.zeros(4)
        f_bodies = [np.array([0.1, 0.2, float(i)]) for i in range(4)]

        _save_dynamics_state(self_, body_state_data, flow_speeds, rotation_speed, f_bodies)

        for rotor, f_body in zip(mock_rotor_set.rotors, f_bodies):
            rotor.set_force_from_body_frame.assert_called_once()
            np.testing.assert_array_equal(
                rotor.set_force_from_body_frame.call_args.args[0], f_body
            )


class TestSceneConfigurationAndHandles(unittest.TestCase):
    """Scene edits happen before start(); actuator/sensor handles are resolved after it."""

    def _p600_with_api(self):
        p600 = _mp.P600.__new__(_mp.P600)   # skip __init__ (connects)
        p600.main_api = MagicMock()
        p600.main_api.find.side_effect = lambda path: f"handle:{path}"
        p600.main_api.find_system.side_effect = lambda name: f"system:{name}"
        p600.main_api.world.return_value = "world"
        return p600

    def _set_calls(self, api):
        return [(c.args[0], c.args[1], c.args[2]) for c in api.set_property.call_args_list]

    def test_configure_sets_wind_position_and_wall(self):
        p600 = self._p600_with_api()
        p600.configure_sim_environment(np.array([-3.0, 0.0, 5.0]), -0.5, np.array([1.0, 2.0, 3.0]))
        calls = self._set_calls(p600.main_api)
        fluid = "system:simexp.blocks_fluid.solver"
        self.assertIn(("world", "export.auto_export", False), calls)
        self.assertIn((fluid, "export.enabled", False), calls)
        self.assertIn((fluid, "fluid.initial_velocity.x", -3.0), calls)
        self.assertIn((fluid, "fluid.initial_velocity.z", 5.0), calls)
        self.assertIn(("handle:p600", "position.x", 1.1), [(o, p, round(v, 9) if isinstance(v, float) else v)
                                                           for o, p, v in calls])
        self.assertIn(("handle:floor", "position.x", -0.5), calls)
        self.assertNotIn(("handle:floor", "enabled", False), calls)
        for _, _, value in calls:   # RPC needs plain Python types
            self.assertIn(type(value), (bool, float))

    def test_configure_disables_far_wall(self):
        p600 = self._p600_with_api()
        p600.configure_sim_environment(np.zeros(3), -100.0, np.zeros(3))
        self.assertIn(("handle:floor", "enabled", False), self._set_calls(p600.main_api))

    def test_block_need_criteria_kept_unless_set(self):
        fluid = "system:simexp.blocks_fluid.solver"
        p600 = self._p600_with_api()
        p600.configure_sim_environment(np.zeros(3), -100.0, np.zeros(3))
        self.assertFalse([c for c in self._set_calls(p600.main_api) if c[1].startswith("blocks.")])
        p600 = self._p600_with_api()
        with patch.object(_mp, "BLOCK_NEED_CRITERIA", (0.01, 0.02)):
            p600.configure_sim_environment(np.zeros(3), -100.0, np.zeros(3))
        calls = self._set_calls(p600.main_api)
        self.assertIn((fluid, "blocks.low_demand_need_criteria", 0.01), calls)
        self.assertIn((fluid, "blocks.high_demand_need_criteria", 0.02), calls)
        p600 = self._p600_with_api()
        with patch.object(_mp, "BLOCK_MAX_COUNT", 4000):
            p600.configure_sim_environment(np.zeros(3), -100.0, np.zeros(3))
        self.assertIn((fluid, "blocks.max_block_count", 4000), self._set_calls(p600.main_api))

    def test_configure_does_not_resolve_io_handles(self):
        p600 = self._p600_with_api()
        p600.configure_sim_environment(np.zeros(3), -100.0, np.zeros(3))
        self.assertFalse(hasattr(p600, "motor_throttle_setters"))

    def test_resolve_io_handles_uses_scene_paths(self):
        p600 = self._p600_with_api()
        p600.resolve_io_handles()
        self.assertEqual(p600.sensor, "handle:p600/core/info")
        self.assertEqual(p600.motor_throttle_setters,
                         [f"handle:p600/{r}/motor" for r in ("fl", "bl", "br", "fr")])
        self.assertEqual(p600.end_effector_force_getters, "handle:p600/end_effector/force_sensor")

    def test_shutdown_closes_session(self):
        p600 = self._p600_with_api()
        p600.shutdown()
        p600.main_api.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
