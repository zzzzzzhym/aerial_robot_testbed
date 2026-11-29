import unittest
from unittest.mock import MagicMock
import numpy as np

import drone.parameters as params
from drone.controller import DroneController, DisturbanceEstimatorChoice


class DummySensorData:
    def __init__(self):
        self.pose = np.eye(3)                 # body -> world, FLU
        self.position = np.zeros(3)
        self.v = np.zeros(3)
        self.v_dot = np.zeros(3)
        self.omega = np.zeros(3)              # body frame
        self.omega_dot = np.zeros(3)


class DummyReference:
    def __init__(self):
        self.x_d = np.zeros(3)
        self.v_d = np.zeros(3)
        self.x_d_dot2 = np.zeros(3)
        self.x_d_dot3 = np.zeros(3)
        self.x_d_dot4 = np.zeros(3)
        self.b_1d = np.array([1.0, 0.0, 0.0])
        self.b_1d_dot = np.zeros(3)
        self.b_1d_dot2 = np.zeros(3)


class TestDroneControllerMath(unittest.TestCase):

    @staticmethod
    def compute_equivalent_body_thrust_derivative(
        f_d,
        f_d_dot,
        pose,
        omega_body,
    ):
        b3 = pose[:, 2]
        omega_world = pose @ omega_body
        b3_dot = np.cross(omega_world, b3)

        f_world_dot = (
            (f_d_dot @ b3) * b3
            + (f_d @ b3_dot) * b3
            + (f_d @ b3) * b3_dot
        )

        return pose.T @ f_world_dot

    def test_project_desired_force_to_body_thrust_equivalent_world_derivative(self):
        pose = np.eye(3)
        omega_body = np.array([0.2, -0.3, 0.4])

        f_d = np.array([1.0, 2.0, 10.0])
        f_d_dot = np.array([0.5, -0.2, 1.5])

        f, f_dot = DroneController.project_desired_force_to_body_thrust(
            f_d=f_d,
            f_d_dot=f_d_dot,
            pose=pose,
            omega_body=omega_body,
        )

        f_dot_equivalent = self.compute_equivalent_body_thrust_derivative(
            f_d=f_d,
            f_d_dot=f_d_dot,
            pose=pose,
            omega_body=omega_body,
        )

        np.testing.assert_allclose(f_dot, f_dot_equivalent, atol=1e-12)
        np.testing.assert_allclose(f, np.array([0.0, 0.0, f_d @ pose[:, 2]]), atol=1e-12)



class TestTorqueDisturbanceCompensation(unittest.TestCase):
    """Controller built without __init__ (which loads the learned models); only the needed fields are set."""

    ESTIMATORS = ["disturbance_estimator", "baseline_disturbance_estimator", "bemt_disturbance_estimator",
                  "sequence_disturbance_estimator", "wiba_disturbance_estimator"]

    def make_controller(self, choice=DisturbanceEstimatorChoice.PURE_DAIML):
        controller = DroneController.__new__(DroneController)
        controller.disturbance_estimator_choice = choice
        controller.is_compensating_torque_disturbance = True
        controller.max_torque_disturb_compensation = 3.0
        controller.torque_disturb_compensation_time_constant = 0.3
        controller.torque_disturb_compensation_dt = 0.01
        controller.torque_disturb_compensation = np.zeros(3)
        controller.f_disturb, controller.torque_disturb = np.array([1.0, 0, 0]), np.array([0.1, -2.0, 0.0])
        controller.f_disturb_base, controller.torque_disturb_base = np.array([2.0, 0, 0]), np.array([0.0, 0.5, 0.0])
        controller.f_disturb_bemt, controller.torque_disturb_bemt = np.array([3.0, 0, 0]), np.zeros(3)
        controller.f_disturb_seq, controller.torque_disturb_seq = np.array([4.0, 0, 0]), np.array([0.0, 0.0, 1.0])
        controller.f_disturb_wiba, controller.torque_disturb_wiba = np.array([5.0, 0, 0]), np.array([0.3, 0.0, 0.0])
        return controller

    def test_selection_covers_every_estimator(self):
        controller = self.make_controller()
        expected = {DisturbanceEstimatorChoice.BASELINE: (2.0, [0.0, -0.5, 0.0]),
                    DisturbanceEstimatorChoice.PURE_DAIML: (1.0, [-0.1, 2.0, 0.0]),
                    DisturbanceEstimatorChoice.BEMT: (3.0, [0.0, 0.0, 0.0]),
                    DisturbanceEstimatorChoice.SEQUENCE: (4.0, [0.0, 0.0, -1.0]),
                    DisturbanceEstimatorChoice.WIBA: (5.0, [-0.3, 0.0, 0.0])}
        self.assertEqual(set(expected), set(DisturbanceEstimatorChoice))
        for choice, (force_x, compensation) in expected.items():
            controller.disturbance_estimator_choice = choice
            self.assertEqual(controller.get_selected_disturbance()[0][0], force_x)
            np.testing.assert_allclose(controller.get_torque_disturb_compensation(), compensation)

    def test_compensation_saturates(self):
        controller = self.make_controller()
        controller.torque_disturb = np.array([0.0, -8.0, 0.0])
        np.testing.assert_allclose(controller.get_torque_disturb_compensation(), [0.0, 3.0, 0.0])

    def test_flag_off_gives_zero_compensation(self):
        controller = self.make_controller()
        controller.is_compensating_torque_disturbance = False
        np.testing.assert_array_equal(controller.get_torque_disturb_compensation(), np.zeros(3))
        for _ in range(50):
            controller.step_torque_disturb_compensation()
        np.testing.assert_array_equal(controller.torque_disturb_compensation, np.zeros(3))

    def test_compensation_low_pass(self):
        controller = self.make_controller()
        first = controller.step_torque_disturb_compensation().copy()
        np.testing.assert_allclose(first, np.array([-0.1, 2.0, 0.0])*0.01/0.31)
        for _ in range(30 - 1):     # one time constant -> ~63 % of the target
            controller.step_torque_disturb_compensation()
        np.testing.assert_allclose(controller.torque_disturb_compensation[1], 2.0*(1 - (0.3/0.31)**30), rtol=1e-12)
        for _ in range(1000):
            controller.step_torque_disturb_compensation()
        np.testing.assert_allclose(controller.torque_disturb_compensation, [-0.1, 2.0, 0.0], atol=1e-9)

    def make_controller_with_mock_estimators(self):
        controller = self.make_controller()
        controller._log_data = {}
        controller.e_v = np.array([1.0, 2.0, 3.0])
        controller.e_omega = np.array([0.4, 0.5, 0.6])
        controller.f = np.zeros(3)
        controller.torque = np.array([0.7, 0.8, 0.9])
        controller.get_sensed_disturbance = lambda sensor_data: np.array([1.0, 2.0, 3.0, 0.1, 0.2, 0.3])
        controller.get_predicted_air_force = lambda sensor_data: (np.zeros(3), np.zeros(3))
        for name in self.ESTIMATORS:
            estimator = MagicMock()
            estimator.get_disturbance_force.return_value = np.zeros(3)
            estimator.get_disturbance_torque.return_value = np.zeros(3)
            setattr(controller, name, estimator)
        sensor_data = MagicMock()
        sensor_data.omega_dot = np.array([5.0, 6.0, 7.0])
        sensor_data.rotors.rotors = [MagicMock(rotation_speed=100.0 + i) for i in range(4)]
        return controller, sensor_data

    def test_torque_tracking_error_follows_flag_and_estimators_still_run(self):
        controller, sensor_data = self.make_controller_with_mock_estimators()
        controller.step_disturbance_estimator(sensor_data)
        for name in ["disturbance_estimator", "baseline_disturbance_estimator", "wiba_disturbance_estimator"]:
            tracking_error = getattr(controller, name).step_disturbance.call_args.args[-1] \
                if name != "disturbance_estimator" else controller.disturbance_estimator.step_disturbance.call_args.args[8]
            np.testing.assert_array_equal(tracking_error, [1.0, 2.0, 3.0, 0.4, 0.5, 0.6])

        controller.is_compensating_torque_disturbance = False
        controller.step_disturbance_estimator(sensor_data)
        for name in self.ESTIMATORS:
            self.assertEqual(getattr(controller, name).step_disturbance.call_count, 2)   # still run when off
        np.testing.assert_array_equal(
            controller.baseline_disturbance_estimator.step_disturbance.call_args.args[-1], [1.0, 2.0, 3.0, 0, 0, 0])

    def test_sensed_torque_logged_and_daiml_gets_omega_dot(self):
        controller, sensor_data = self.make_controller_with_mock_estimators()
        controller.step_disturbance_estimator(sensor_data)
        np.testing.assert_array_equal(controller._log_data["torque_disturb_sensed_raw"], [0.1, 0.2, 0.3])
        np.testing.assert_array_equal(controller.disturbance_estimator.step_disturbance.call_args.args[-1],
                                      sensor_data.omega_dot)

    def test_wiba_gets_basis_and_torque_fields(self):
        controller, sensor_data = self.make_controller_with_mock_estimators()
        controller.wiba_disturbance_estimator.get_disturbance_torque.return_value = np.array([0.4, 0.5, 0.6])
        controller.step_disturbance_estimator(sensor_data)
        fields, measured, _ = controller.wiba_disturbance_estimator.step_disturbance.call_args.args
        np.testing.assert_array_equal(measured, [1.0, 2.0, 3.0, 0.1, 0.2, 0.3])
        self.assertEqual(fields["rotor_3_rotation_spd"], 103.0)
        self.assertIs(fields["rotor_0_velocity"], sensor_data.rotors.rotors[0].velocity_inertial_frame)
        np.testing.assert_array_equal(fields["omega_dot_body"], sensor_data.omega_dot)
        np.testing.assert_array_equal(fields["torque_ctrl_input_prev"], [0.7, 0.8, 0.9])
        np.testing.assert_array_equal(controller.torque_disturb_wiba, [0.4, 0.5, 0.6])


if __name__ == '__main__':
    unittest.main()