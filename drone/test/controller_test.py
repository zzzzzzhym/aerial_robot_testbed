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

    def test_compensation_has_no_extra_filter(self):
        """Like the force path: the compensation is -estimate (saturated) on the same tick, no lag."""
        controller = self.make_controller()
        np.testing.assert_allclose(controller.get_torque_disturb_compensation(), [-0.1, 2.0, 0.0])
        controller.torque_disturb = np.array([0.0, 1.0, 0.0])
        np.testing.assert_allclose(controller.get_torque_disturb_compensation(), [0.0, -1.0, 0.0])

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
        sensor_data.pose = np.eye(3)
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

    def test_velocity_error_in_composite_term_is_in_body_frame(self):
        """The force estimate is body-frame, so the composite term gets R^T e_v (e_v is world-frame)."""
        controller, sensor_data = self.make_controller_with_mock_estimators()
        c, s = np.cos(0.5), np.sin(0.5)
        sensor_data.pose = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])   # pitched 0.5 rad
        controller.step_disturbance_estimator(sensor_data)
        expected = np.hstack((sensor_data.pose.T @ controller.e_v, controller.e_omega))
        for name in ["baseline_disturbance_estimator", "wiba_disturbance_estimator"]:
            np.testing.assert_allclose(getattr(controller, name).step_disturbance.call_args.args[-1], expected)
        np.testing.assert_allclose(controller.disturbance_estimator.step_disturbance.call_args.args[8], expected)

    def test_sensed_torque_logged_and_daiml_gets_omega_dot(self):
        controller, sensor_data = self.make_controller_with_mock_estimators()
        controller.step_disturbance_estimator(sensor_data)
        np.testing.assert_array_equal(controller._log_data["torque_disturb_sensed_raw"], [0.1, 0.2, 0.3])
        np.testing.assert_array_equal(controller.disturbance_estimator.step_disturbance.call_args.args[-1],
                                      sensor_data.omega_dot)

    def test_wiba_gets_basis_fields_but_no_torque_label_terms(self):
        controller, sensor_data = self.make_controller_with_mock_estimators()
        controller.wiba_disturbance_estimator.get_disturbance_torque.return_value = np.array([0.4, 0.5, 0.6])
        controller.step_disturbance_estimator(sensor_data)
        fields, measured, _ = controller.wiba_disturbance_estimator.step_disturbance.call_args.args
        np.testing.assert_array_equal(measured, [1.0, 2.0, 3.0, 0.1, 0.2, 0.3])
        self.assertEqual(fields["rotor_3_rotation_spd"], 103.0)
        self.assertIs(fields["rotor_0_velocity"], sensor_data.rotors.rotors[0].velocity_inertial_frame)
        # omega_dot and the control torque are terms of the measured torque: never basis inputs
        self.assertNotIn("omega_dot_body", fields)
        self.assertNotIn("torque_ctrl_input_prev", fields)
        np.testing.assert_array_equal(controller.torque_disturb_wiba, [0.4, 0.5, 0.6])


class TestSensedDisturbanceAppliedWrench(unittest.TestCase):
    """Measured disturbance with the applied rotor wrench (rotor table at the sensed rotor speeds)."""

    @classmethod
    def setUpClass(cls):
        import inflow_model.propeller_lookup_table as propeller_lookup_table
        cls.table = propeller_lookup_table.PropellerLookupTable.Reader("p600_single_rotor_after_bemt_fit")

    def make(self, measure_applied=True):
        controller = DroneController.__new__(DroneController)
        controller.params = params.P600()
        controller.propeller_force_table = self.table
        controller.is_measuring_applied_wrench = measure_applied
        controller.is_using_inflow_model = True
        return controller

    def sensor_data(self, controller, rotor_thrust, wind=np.array([-5.0, 0.0, 1.0])):
        """Hover-like state; rotor speeds set so the table gives rotor_thrust at the local wind."""
        sensor_data = DummySensorData()
        sensor_data.v_dot = np.array([0.3, -0.2, 0.1])
        sensor_data.omega = np.array([0.2, -0.1, 0.05])
        sensor_data.omega_dot = np.array([1.0, -2.0, 0.5])
        rotors = []
        for thrust, ccw in zip(rotor_thrust, controller.params.is_ccw_blade):
            speed = self.table.get_rotation_speed(wind, np.zeros(3), np.eye(3), 400.0, thrust) if thrust > 0 else 0.0
            rotors.append(MagicMock(local_wind_velocity=wind, velocity_inertial_frame=np.zeros(3), pose=np.eye(3),
                                    rotation_speed=speed, is_ccw_blade=ccw))
        sensor_data.rotors = MagicMock()
        sensor_data.rotors.rotors = rotors
        return sensor_data

    def test_applied_equals_commanded_when_rotors_follow(self):
        controller = self.make()
        thrust = np.array([7.0, 8.0, 7.5, 6.5])
        wrench = controller.params.m_thrust_to_wrench @ thrust
        controller.f, controller.torque = np.array([0.0, 0.0, wrench[0]]), wrench[1:]
        sensor_data = self.sensor_data(controller, thrust)
        f_applied, torque_applied = controller.get_applied_wrench(sensor_data)
        np.testing.assert_allclose(f_applied, controller.f, atol=0.05)
        np.testing.assert_allclose(torque_applied, controller.torque, atol=0.01)
        applied = controller.get_sensed_disturbance(sensor_data)
        controller.is_measuring_applied_wrench = False
        np.testing.assert_allclose(applied, controller.get_sensed_disturbance(sensor_data), atol=0.05)

    def test_commanded_flag_keeps_the_original_formula(self):
        controller = self.make(measure_applied=False)
        controller.f, controller.torque = np.array([0.0, 0.0, 25.0]), np.array([0.1, -0.3, 0.02])
        sensor_data = self.sensor_data(controller, np.array([7.0, 7.0, 7.0, 7.0]))
        p = controller.params
        expected_f = -controller.f + sensor_data.pose.T @ (sensor_data.v_dot*p.m - p.m*params.Environment.g*np.array([0.0, 0.0, -1.0]))
        expected_tq = (p.inertia @ sensor_data.omega_dot + np.cross(sensor_data.omega, p.inertia @ sensor_data.omega)
                       - controller.torque)
        np.testing.assert_allclose(controller.get_sensed_disturbance(sensor_data), np.hstack((expected_f, expected_tq)))

    def test_saturated_rotor_is_not_a_disturbance(self):
        """A rotor commanded to a thrust it cannot give (speed stuck at 0): the commanded measurement counts the
        missing torque as disturbance, the applied measurement does not."""
        controller = self.make()
        commanded = np.array([7.0, 8.0, 7.5, 6.5])
        wrench = controller.params.m_thrust_to_wrench @ commanded
        controller.f, controller.torque = np.array([0.0, 0.0, wrench[0]]), wrench[1:]
        actual = commanded.copy(); actual[1] = 0.0
        sensor_data = self.sensor_data(controller, actual)
        applied = controller.get_sensed_disturbance(sensor_data)
        controller.is_measuring_applied_wrench = False
        commanded_meas = controller.get_sensed_disturbance(sensor_data)
        missing = controller.params.m_thrust_to_wrench @ (actual - commanded)   # what the rotors failed to give
        self.assertLess(np.abs(commanded_meas[3:] - applied[3:] - missing[1:]).max(), 0.05)
        self.assertGreater(np.abs(missing[1:]).max(), 1.0)

    def test_without_inflow_model_measures_against_the_hover_table(self):
        """is_using_inflow_model False: the applied wrench is the table at zero relative wind (the model the
        allocation inverts then), so the inflow thrust change appears in the measured disturbance."""
        controller = self.make()
        thrust = np.array([7.0, 8.0, 7.5, 6.5])   # what the rotors give at the local wind
        sensor_data = self.sensor_data(controller, thrust, wind=np.array([0.0, 0.0, -5.0]))
        with_inflow = controller.get_sensed_disturbance(sensor_data)
        controller.is_using_inflow_model = False
        no_inflow = controller.get_sensed_disturbance(sensor_data)
        hover = np.array([(self.table.get_rotor_forces(np.zeros(3), np.zeros(3), np.eye(3), r.rotation_speed,
                                                       r.is_ccw_blade)[0])[2] for r in sensor_data.rotors.rotors])
        shift = controller.params.m_thrust_to_wrench @ (thrust - hover)   # rotor wrench the hover model mis-predicts
        np.testing.assert_allclose(no_inflow[2], with_inflow[2] + shift[0], atol=0.05)
        np.testing.assert_allclose(no_inflow[3:], with_inflow[3:] + shift[1:], atol=0.01)
        np.testing.assert_allclose(no_inflow[:2], with_inflow[:2])
        self.assertLess(shift[0], -1.0)   # downward wind through the disk: the hover model over-predicts thrust



class TestAccelerationErrorWithDisturbance(unittest.TestCase):
    """e_a counts the estimated disturbance: when the thrust exactly balances it, e_a and the f_d_dot bias are zero."""

    def test_compensated_steady_wind_gives_zero_acceleration_error(self):
        controller = DroneController.__new__(DroneController)
        controller.params = params.P600()
        controller.max_f_feedback = 30.0
        controller.max_f_disturb_compensation = 30.0
        controller._log = MagicMock()
        controller.e_x, controller.e_v = np.zeros(3), np.zeros(3)
        d_hat = np.array([-8.0, 0.0, -2.0])           # estimated disturbance force (body = world here)
        controller.get_selected_disturbance = MagicMock(return_value=(d_hat, np.zeros(3)))
        sensor_data, ref = DummySensorData(), DummyReference()
        m, g = controller.params.m, params.Environment.g
        controller.f = np.array([0.0, 0.0, 0.0]) + (m*g*np.array([0.0, 0.0, 1.0]) - d_hat)  # thrust cancels gravity + d_hat
        controller.step_desired_force(sensor_data, ref)
        np.testing.assert_allclose(controller.e_a, np.zeros(3), atol=1e-9)
        np.testing.assert_allclose(controller.f_d_dot, np.zeros(3), atol=1e-9)
        np.testing.assert_allclose(controller.f_d, controller.f, atol=1e-9)



class TestWallContact(unittest.TestCase):
    """Hybrid force / position control along the wall normal and the contact wrench taken out of the measurement."""

    def make(self):
        controller = DroneController.__new__(DroneController)
        controller.params = params.P600()
        controller._log = MagicMock()
        controller.k_contact_force = 1.0
        controller.k_contact_damping = 25.0
        controller.contact_force, controller.contact_lever = np.zeros(3), np.zeros(3)
        return controller

    def test_position_feedback_kept_without_a_contact_request(self):
        controller, ref = self.make(), DummyReference()
        f_fb = np.array([1.0, 2.0, 3.0])
        np.testing.assert_array_equal(controller.contact_force_feedback(DummySensorData(), ref, f_fb), f_fb)
        ref.f_contact_d = 0.0
        np.testing.assert_array_equal(controller.contact_force_feedback(DummySensorData(), ref, f_fb), f_fb)

    def test_normal_axis_pushes_with_force_feedback_and_damping(self):
        controller, ref, sensor_data = self.make(), DummyReference(), DummySensorData()
        ref.f_contact_d, ref.contact_normal = 5.0, np.array([1.0, 0.0, 0.0])
        controller.contact_force = np.array([3.0, 0.0, 0.4])     # wall pushes the drone +x with 3 N (2 N short)
        sensor_data.v = np.array([-0.1, 0.0, 0.2])
        out = controller.contact_force_feedback(sensor_data, ref, np.array([7.0, 2.0, 3.0]))
        np.testing.assert_allclose(out, [-5.0 - 1.0*2.0 + 25.0*0.1, 2.0, 3.0])
        controller.k_contact_force = 0.0
        sensor_data.v = np.zeros(3)
        np.testing.assert_allclose(controller.contact_force_feedback(sensor_data, ref, np.zeros(3)), [-5.0, 0.0, 0.0])

    def test_contact_wrench_is_taken_out_of_the_measured_disturbance(self):
        controller = self.make()
        controller.is_measuring_applied_wrench = False
        controller.f, controller.torque = np.array([0.0, 0.0, 40.0]), np.zeros(3)
        sensor_data = DummySensorData()
        yaw = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        sensor_data.pose = yaw
        without = controller.get_sensed_disturbance(sensor_data)
        controller.contact_wrench_source = lambda: (np.array([4.0, 0.0, 1.0]), np.array([-0.5, 0.0, 0.2]))
        controller.step_contact_wrench()
        with_contact = controller.get_sensed_disturbance(sensor_data)
        f_body = yaw.T @ np.array([4.0, 0.0, 1.0])
        np.testing.assert_allclose(with_contact[:3], without[:3] - f_body)
        np.testing.assert_allclose(with_contact[3:], without[3:] - np.cross([-0.5, 0.0, 0.2], f_body))
        controller._log.assert_called_with("f_contact_measured", controller.contact_force)

    def test_steady_contact_force_error_is_the_estimate_error_over_one_plus_gain(self):
        """F_n = F_d + (d_hat_n - d_n) / (1 + k_F) when the drone rests on the wall (net normal force 0)."""
        controller, ref, sensor_data = self.make(), DummyReference(), DummySensorData()
        ref.f_contact_d, ref.contact_normal = 5.0, np.array([1.0, 0.0, 0.0])
        d, d_hat = -3.0, -2.0                       # true / estimated aerodynamic force along n
        F = 5.0 + (d_hat - d)/(1 + controller.k_contact_force)
        controller.contact_force = np.array([F, 0.0, 0.0])
        f_n = controller.contact_force_feedback(sensor_data, ref, np.zeros(3))[0] - d_hat   # push + compensation
        self.assertAlmostEqual(f_n + d + F, 0.0)


if __name__ == '__main__':
    unittest.main()
