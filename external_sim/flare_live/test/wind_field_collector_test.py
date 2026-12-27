import unittest
from unittest.mock import MagicMock, patch
import numpy as np

import drone.parameters
import drone.propeller
import drone.dynamics_state
import drone.disturbance_model
import external_sim.flare_live.flarelive_session as flarelive_session
import external_sim.flare_live.wind_field_collector as wind_field_collector
import external_sim.flare_live.cfd_wind_field_lookup.vtk_reader as vtk_reader


class TestWindFieldCollectorSceneSetup(unittest.TestCase):
    """Scene edits made by WindFieldCollector before the simulation starts (simulator mocked)."""

    def setUp(self):
        self.session = MagicMock()
        self.session.find.side_effect = lambda path: f"handle:{path}"
        self.session.find_system.return_value = "handle:fluid"
        self.session.world.return_value = "handle:world"
        self.wind = np.array([-2.0, 0.0, 1.0])
        self.wall_x = -0.3
        disturbance = drone.disturbance_model.WindEffectNearWall(
            wall_origin=np.array([self.wall_x, 0.0, 0.0]), u_free=self.wind)
        with patch.object(wind_field_collector.flarelive_session, "FlareLiveSession",
                          return_value=self.session) as session_class:
            wind_field_collector.WindFieldCollector(
                drone.parameters.P600(), drone.propeller.apc_8x6, disturbance, drone.dynamics_state.State())
        self.session_class = session_class
        self.edits = {(c.args[0], c.args[1]): c.args[2] for c in self.session.set_property.call_args_list}

    def test_opens_wall_contact_scene(self):
        self.session_class.assert_called_once_with(flarelive_session.SCENE_P600_WALL_CONTACT)

    def test_drone_disabled(self):
        self.assertIs(self.edits[("handle:p600", "enabled")], False)

    def test_wall_placed_by_floor_position(self):
        self.assertEqual(self.edits[("handle:floor", "position.x")], self.wall_x)
        self.assertNotIn("plane_origin.x", [key for _, key in self.edits])   # the scene's tracker is disabled

    def test_wind_and_fluid_export(self):
        self.assertIs(self.edits[("handle:fluid", "export.enabled")], True)
        for axis, value in zip("xyz", self.wind):
            self.assertEqual(self.edits[("handle:fluid", f"fluid.initial_velocity.{axis}")], value)

    def test_export_into_wind_field_library(self):
        folder = vtk_reader.get_wind_velocity_folder_name(self.wind, self.wall_x)
        self.assertEqual(self.edits[("handle:world", "export.folder_name")],
                         str(flarelive_session.WIND_FIELD_VTK_DIR / folder))
        self.assertIs(self.edits[("handle:world", "export.auto_export")], True)

    def test_scene_edits_happen_before_start(self):
        names = [c[0] for c in self.session.method_calls]
        self.assertEqual(names.count("start"), 1)
        self.assertGreater(names.index("start"), max(i for i, n in enumerate(names) if n == "set_property"))


if __name__ == '__main__':
    unittest.main()
