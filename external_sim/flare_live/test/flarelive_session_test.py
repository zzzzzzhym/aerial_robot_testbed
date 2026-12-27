"""Tests for external_sim.flare_live.flarelive_session, with a fake workspace.
The live test needs FLARELIVE_LIVE_TEST=1 and the activated app.
"""
import io
import os
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import external_sim.flare_live.flarelive_session as fs


class FakeWorkspace:
    """Records calls; mimics flarelive_client.Workspace."""
    def __init__(self, document_file=None, has_experiment=False):
        self.state = SimpleNamespace(document_file=document_file, has_experiment=has_experiment)
        self.calls = []
        self.exchange_result = None

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            if name == "begin_experiment":
                self.state.has_experiment = True
            if name == "end_experiment":
                self.state.has_experiment = False
            if name == "open_world":
                self.state.document_file = str(args[0])
            if name == "exchange_simulation_io":
                return self.exchange_result
            return f"handle:{name}:{args[0] if args else ''}"
        return record

    def names(self):
        return [c[0] for c in self.calls]


def make_session(ws, workdir, scene=Path("/scenes/a.fll")):
    client = MagicMock(workspace=ws)
    with patch.object(fs._Server, "instance_id_for_session", return_value="iid"), \
         patch.object(fs.flarelive_client, "connect", return_value=client) as connect:
        session = fs.FlareLiveSession(scene, working_directory=workdir)
    return session, client, connect


class TestSessionOpen(unittest.TestCase):
    def setUp(self):
        self.workdir = Path(__file__).resolve().parent / "_tmp_workdir"

    def tearDown(self):
        if self.workdir.exists():
            self.workdir.rmdir()

    def test_opens_scene_then_begins_experiment_and_sets_working_directory(self):
        ws = FakeWorkspace(document_file=None)
        _, _, connect = make_session(ws, workdir=self.workdir)
        connect.assert_called_once_with(instance_id="iid")
        self.assertEqual(ws.names()[:2], ["open_world", "begin_experiment"])
        name, args, _ = ws.calls[ws.names().index("set_property")]
        self.assertEqual(args[1:], ("working_directory", str(self.workdir)))
        self.assertTrue(self.workdir.is_dir())

    def test_does_not_reopen_scene_already_loaded(self):
        scene = Path("/scenes/a.fll").resolve()
        ws = FakeWorkspace(document_file=str(scene))
        make_session(ws, scene=scene, workdir=self.workdir)
        self.assertNotIn("open_world", ws.names())
        self.assertIn("begin_experiment", ws.names())

    def test_refuses_when_an_experiment_is_already_active(self):
        ws = FakeWorkspace(has_experiment=True)
        with self.assertRaises(RuntimeError):
            make_session(ws, workdir=self.workdir)
        self.assertNotIn("begin_experiment", ws.names())


class TestSessionIo(unittest.TestCase):
    def setUp(self):
        self.workdir = Path(__file__).resolve().parent / "_tmp_workdir"
        self.ws = FakeWorkspace()
        self.session, self.client, _ = make_session(self.ws, workdir=self.workdir)
        self.ws.calls.clear()

    def tearDown(self):
        if self.workdir.exists():
            self.workdir.rmdir()

    def test_simulate_until_converts_inputs_and_maps_outputs_by_handle(self):
        motor_a, motor_b, sensor_a, sensor_b = "m_a", "m_b", "s_a", "s_b"
        self.ws.exchange_result = SimpleNamespace(
            simulated_time=0.01,
            outputs=[{"object": sensor_a, "values": [1.0, 2.0]}, {"object": sensor_b, "values": [3.0]}])
        reply = self.session.simulate_until(0.01, {motor_a: np.float64(0.5), motor_b: [0.1, 0.2]},
                                            [sensor_a, sensor_b])
        name, _, kwargs = self.ws.calls[-1]
        self.assertEqual(name, "exchange_simulation_io")
        self.assertEqual(kwargs["inputs"], [{"object": motor_a, "values": [0.5]},
                                            {"object": motor_b, "values": [0.1, 0.2]}])
        self.assertEqual(kwargs["outputs"], [sensor_a, sensor_b])
        self.assertEqual(kwargs["until_time"], 0.01)
        self.assertEqual(reply.get_output_of(sensor_a), (1.0, 2.0))
        self.assertEqual(reply.get_output_of(sensor_b), (3.0,))
        self.assertFalse(reply.is_failed())
        self.assertEqual(reply.simulated_time, 0.01)

    def test_input_values_are_plain_floats(self):
        self.ws.exchange_result = SimpleNamespace(simulated_time=0.0, outputs=[])
        self.session.simulate_until(0.01, {"m": np.float32(0.25)}, [])
        values = self.ws.calls[-1][2]["inputs"][0]["values"]
        self.assertIs(type(values[0]), float)

    def test_close_clears_ends_experiment_and_closes_client(self):
        self.session.close()
        self.assertEqual(self.ws.names(), ["clear_simulation", "end_experiment"])
        self.client.close.assert_called_once()

    def test_close_ends_experiment_when_world_was_replaced(self):
        """After "Runtime simulation stopped" the handle is stale: refresh the generation, clear, end the Experiment."""
        def stale_once(*args, **kwargs):
            self.ws.calls.append(("clear_simulation", args, kwargs))
            if "refresh" not in self.ws.names():
                raise fs.flarelive_client.StaleHandleError("stale_handle", "The active World changed before execution.")
        self.ws.clear_simulation = stale_once
        self.session.close()
        self.assertEqual(self.ws.names(), ["clear_simulation", "refresh", "clear_simulation", "end_experiment"])
        self.assertFalse(self.ws.state.has_experiment)
        self.client.close.assert_called_once()

    def test_find_system_defaults_to_fluid_solver(self):
        self.session.find_system()
        self.assertEqual(self.ws.calls[-1][1], (fs.FLUID_SYSTEM,))


class TestSimulateTimeout(unittest.TestCase):
    def setUp(self):
        self.workdir = Path(__file__).resolve().parent / "_tmp_workdir"
        self.ws = FakeWorkspace()
        self.session, self.client, _ = make_session(self.ws, workdir=self.workdir)

    def tearDown(self):
        if self.workdir.exists():
            self.workdir.rmdir()

    def test_stuck_exchange_raises_and_kills_own_instance(self):
        release = threading.Event()
        self.ws.exchange_simulation_io = lambda **kwargs: release.wait(5)   # never answers in time
        with patch.object(fs, "SIMULATE_TIMEOUT_S", 0.05), patch.object(fs, "ATTACH_INSTANCE_ID", None), \
             patch.object(fs._Server, "stop") as stop:
            with self.assertRaises(fs.SimulationTimeout):
                self.session.simulate_until(0.01, {}, [])
        release.set()
        stop.assert_called_once_with(graceful=False)
        self.assertTrue(self.session.timed_out)

    def test_attached_instance_is_not_killed(self):
        release = threading.Event()
        self.ws.exchange_simulation_io = lambda **kwargs: release.wait(5)
        with patch.object(fs, "SIMULATE_TIMEOUT_S", 0.05), patch.object(fs, "ATTACH_INSTANCE_ID", "gui"), \
             patch.object(fs._Server, "stop") as stop:
            with self.assertRaises(fs.SimulationTimeout):
                self.session.simulate_until(0.01, {}, [])
        release.set()
        stop.assert_not_called()

    def test_close_after_timeout_only_closes_client(self):
        self.session.timed_out = True
        self.session.close()
        self.client.close.assert_called_once()
        self.assertNotIn("clear_simulation", self.ws.names())

    def test_errors_inside_the_call_are_raised_unchanged(self):
        def fail(**kwargs):
            raise ValueError("bad input")
        self.ws.exchange_simulation_io = fail
        with self.assertRaisesRegex(ValueError, "bad input"):
            self.session.simulate_until(0.01, {}, [])
        self.assertFalse(self.session.timed_out)

    def test_fast_reply_is_returned(self):
        self.ws.exchange_result = SimpleNamespace(simulated_time=0.01, outputs=[])
        reply = self.session.simulate_until(0.01, {}, [])
        self.assertEqual(reply.simulated_time, 0.01)


class TestServer(unittest.TestCase):
    def tearDown(self):
        fs._Server.process = None
        fs._Server.instance_id = None

    def test_explicit_instance_skips_starting_a_server(self):
        with patch.object(fs, "ATTACH_INSTANCE_ID", "abc"), \
             patch.object(fs._Server, "_start") as start:
            self.assertEqual(fs._Server.instance_id_for_session(), "abc")
        start.assert_not_called()

    def test_wait_until_ready_parses_instance_id(self):
        process = MagicMock(stdout=io.StringIO("loading\nHeadless instance ready: 0123abcd (Ctrl+C to stop)\n"))
        self.assertEqual(fs._Server._wait_until_ready(process), "0123abcd")

    def test_wait_until_ready_reports_log_when_server_exits(self):
        process = MagicMock(stdout=io.StringIO("[Error] Invalid licence state\n"))
        with self.assertRaisesRegex(RuntimeError, "Invalid licence state"):
            fs._Server._wait_until_ready(process)

    def test_running_server_is_reused(self):
        fs._Server.process = MagicMock(**{"poll.return_value": None})
        fs._Server.instance_id = "running"
        with patch.object(fs, "ATTACH_INSTANCE_ID", None), patch.object(fs._Server, "_start") as start:
            self.assertEqual(fs._Server.instance_id_for_session(), "running")
        start.assert_not_called()

    def test_missing_application_raises(self):
        with patch.object(fs, "APPIMAGE", Path("/nonexistent/flare-live.AppImage")):
            with self.assertRaises(FileNotFoundError):
                fs._Server._start()


@unittest.skipUnless(os.environ.get("FLARELIVE_LIVE_TEST") == "1",
                     "live Flare Live test: set FLARELIVE_LIVE_TEST=1 (starts a headless instance)")
class TestLiveP600(unittest.TestCase):
    """A few P600 ticks in the real simulator."""
    def test_p600_hover_ticks(self):
        import drone.parameters
        import drone.propeller
        import drone.dynamics_state
        import drone.disturbance_model
        import simulation.interface
        import external_sim.flare_live.main_process as main_process

        disturbance = drone.disturbance_model.WindEffectNearWall(
            wall_origin=np.array([-100.0, 0.0, 0.0]), u_free=np.array([0.0, 0.0, 0.0]))   # no wall, no VTK
        init_state = drone.dynamics_state.State(position=np.array([0.0, 0.0, 1.0]))
        dt = 0.01
        p600 = main_process.P600(drone.parameters.P600(), drone.propeller.apc_8x6, disturbance, init_state, dt)
        try:
            command = MagicMock(rotation_speed=np.full(4, 380.0))
            for i in range(5):
                p600.step(i * dt, command)
            out = p600.get_dynamics_output()
            self.assertTrue(np.all(np.isfinite(out.position)))
            self.assertAlmostEqual(out.position[2], 1.0, delta=0.05)
            for rotor in out.rotors.rotors:   # rotors spin
                self.assertGreater(rotor.rotation_speed, 100.0)
        finally:
            p600.shutdown()
        # scene untouched after the Experiment
        session = fs.FlareLiveSession(fs.SCENE_P600_WALL_CONTACT)
        try:
            self.assertTrue(session.ws.get_property(session.find("floor"), "enabled"))
        finally:
            session.close()


if __name__ == "__main__":
    unittest.main()
