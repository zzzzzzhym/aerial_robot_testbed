import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # for bare imports
import engine  # noqa: E402


@patch.multiple(engine.log_adapter, log_data_from_sensor=lambda *_: {}, log_data_from_dynamics=lambda *_: {},
                log_data_from_perception=lambda *_: {})
class TestSubStepTimes(unittest.TestCase):
    """Each controller / dynamics sub-step gets t + i*dt (the times used to accumulate i*dt: t, t+dt, t+3dt, ...)."""

    def make_engine(self, dt_dynamics, dt_log, dt_controller=0.01):
        dynamics = MagicMock(dt=dt_dynamics)
        sensor = MagicMock()
        scenario = SimpleNamespace(dynamics=dynamics, sensor=sensor, controller=MagicMock(), trajectory=MagicMock())
        e = engine.Engine(scenario)
        e.dt_log, e.dt_controller = dt_log, dt_controller
        e.cl_ratio = round(e.dt_log / e.dt_controller)
        e.dc_ratio = round(e.dt_controller / e.dt_dynamics)
        return e, dynamics, sensor

    def test_dynamics_sub_step_times(self):
        e, dynamics, _ = self.make_engine(dt_dynamics=0.0025, dt_log=0.01)
        e.step_simulation(1.0, MagicMock(buffer={}))
        times = [c.args[0] for c in dynamics.step.call_args_list]
        for got, want in zip(times, [1.0, 1.0025, 1.005, 1.0075]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(len(times), 4)

    def test_controller_sub_step_times(self):
        e, dynamics, sensor = self.make_engine(dt_dynamics=0.01, dt_log=0.03)
        e.step_simulation(2.0, MagicMock(buffer={}))
        for got, want in zip([c.args[0] for c in dynamics.step.call_args_list], [2.0, 2.01, 2.02]):
            self.assertAlmostEqual(got, want)
        for got, want in zip([c.args[1] for c in sensor.get_sensor_data.call_args_list], [2.0, 2.01, 2.02]):
            self.assertAlmostEqual(got, want)


if __name__ == "__main__":
    unittest.main()
