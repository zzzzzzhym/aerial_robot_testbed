import importlib.util
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # for bare imports
import scenario_factory  # noqa: E402
import drone.dynamics  # noqa: E402


class TestDynamicsBackends(unittest.TestCase):
    def test_default_is_a_registered_backend(self):
        self.assertIn(scenario_factory.DEFAULT_DYNAMICS, scenario_factory.DYNAMICS_BACKENDS)

    def test_every_backend_module_exists(self):
        for name, (module_name, _) in scenario_factory.DYNAMICS_BACKENDS.items():
            self.assertIsNotNone(importlib.util.find_spec(module_name), name)

    def test_in_house_backend_is_drone_dynamics(self):
        module_name, class_name = scenario_factory.DYNAMICS_BACKENDS["in_house"]
        self.assertIs(getattr(importlib.import_module(module_name), class_name), drone.dynamics.DroneDynamics)

    def test_unknown_backend_raises(self):
        with self.assertRaises(ValueError):
            scenario_factory.Factory.make_dynamics_assembly(None, None, None, None, 0.01, dynamics="nope")

    def test_selected_backend_is_imported_lazily_and_built(self):
        built = MagicMock()
        fake_module = SimpleNamespace(PropellerTestStand=built)
        with patch.object(scenario_factory.importlib, "import_module", return_value=fake_module) as import_module:
            out = scenario_factory.Factory.make_dynamics_assembly(
                "params", "prop", "dist", "state", 0.005, dynamics="cfd_propeller_test_stand")
        import_module.assert_called_once_with("external_sim.flare_live.propeller_test_stand")
        built.assert_called_once_with("params", "prop", "dist", "state", 0.005)
        self.assertIs(out, built.return_value)

    def test_make_scenario_passes_backend_through(self):
        trajectory = MagicMock(init_x=np.zeros(3), init_v=np.zeros(3), init_pose=np.eye(3), init_omega=np.zeros(3))
        with patch.object(scenario_factory.Factory, "make_dynamics_assembly") as make_dynamics, \
             patch.object(scenario_factory.Factory, "make_controller_assembly"):
            scenario_factory.Factory.make_scenario(trajectory, "params", "prop", "dist", 0.005, dynamics="in_house")
        self.assertEqual(make_dynamics.call_args.args[-1], "in_house")


class TestManagerPassesBackend(unittest.TestCase):
    def test_set_up_forwards_dynamics(self):
        import manager
        with patch.object(manager.scenario_factory.Factory, "make_scenario") as make_scenario, \
             patch.object(manager.engine, "Engine"):
            manager.Manager().set_up(trajectory=MagicMock(), disturbance_model=MagicMock(), dynamics="in_house")
        self.assertEqual(make_scenario.call_args.args[-1], "in_house")


if __name__ == "__main__":
    unittest.main()
