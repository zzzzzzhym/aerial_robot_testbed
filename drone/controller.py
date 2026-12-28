import enum
import numpy as np
import warnings

import inflow_model.propeller_lookup_table as propeller_lookup_table
import simulation.interface
import simulation.scenario

from drone import utils
from drone import parameters as params
from drone import trajectory
from drone import disturbance_estimator
from drone import propeller


class DisturbanceEstimatorChoice(enum.Enum):
    """Which disturbance estimator feeds the closed-loop force and torque compensation.
    All estimators are still stepped and logged every tick (shadow mode); only the selected
    one is used for control in step_desired_force / step_attitude_control."""
    BASELINE = enum.auto()      # pure-adaptive baseline (kernel = 1)
    PURE_DAIML = enum.auto()    # DAIML phi-net + adaptive a_hat
    BEMT = enum.auto()          # BEMT/SimpleNet fitted residual
    SEQUENCE = enum.auto()      # windowed sequence net (GRU / TCN / ResMLP)
    WIBA = enum.auto()          # Wind-magnitude-Invariant Bilinear Adaptation (WIBANet basis + online RLS)


class DroneController(simulation.scenario.Controller):
    def __init__(self, drone: params.Multicopter) -> None:
        # config
        # DAIML force-only phi (closed-loop validated in the external sim); its torque axes reuse this phi.
        # v1 = one shared phi trained on force + torque labels (better offline, not yet flown in closed loop;
        # retrained DAIML phis vary a lot in closed loop -- see claude/neural_fly/WORKLOG.md)
        disturbance_model_name = "wind_free_space_training_cfd_daiml"
        # disturbance_model_name = "wind_free_space_training_cfd_daiml_shared"  # v1
        bemt_disturbance_model_name = "wind_free_space_training_cfd_our_proposal_simplenet"
        # bemt_disturbance_model_name = "wind_free_space_training_in_house_sim_bemt"
        # bemt_disturbance_model_name = "wind_near_wall_bemt_fitting"
        # windowed sequence model (GRU/TCN/ResMLP) used by the sequence disturbance estimator
        sequence_disturbance_model_name = "wind_free_space_training_cfd_our_proposal_gru"
        # sequence_disturbance_model_name = "wind_free_space_training_cfd_our_proposal_gru_force_torque"  # force + torque labels
        # disturbance torque: v1 = the model above trained with force + torque labels (one shared phi);
        # v2 = a separate torque model, named here (None: torque from the model above), with the same inputs as the
        # force phi (the old v2 models took omega_dot and the control torque, every term of the measured torque, and
        # only reconstructed the measurement -- see claude/neural_fly/WORKLOG.md; removed).
        daiml_torque_model_name = None
        # WIBA (Wind-magnitude-Invariant Bilinear Adaptation): v1 (default) = one shared WIBANet basis for
        # force + torque; v2 = force-only basis + separate torque basis
        wiba_disturbance_model_name = "wind_free_space_our_proposal_wiba_shared"
        wiba_torque_model_name = None
        # wiba_disturbance_model_name = "wind_free_space_our_proposal_wiba_force"  # v2 force basis
        # propeller_lookup_table_name = "apc_8x6_with_trail"
        # propeller_lookup_table_name = "apc_8x6_fitted_in_noise_and_vibration"
        # propeller_lookup_table_name = "p600"
        propeller_lookup_table_name = "p600_single_rotor_after_bemt_fit"
        # propeller_lookup_table_name = "p600_single_rotor_quadratic"
        # select the closed-loop estimator here; the rest run in shadow (stepped + logged)
        self.disturbance_estimator_choice = DisturbanceEstimatorChoice.SEQUENCE
        # torque compensation: subtract the selected estimator's disturbance torque in attitude control.
        # False -> the torque compensation is 0, but every estimator (incl. its torque) still runs and logs.
        self.is_compensating_torque_disturbance = True
        self.is_using_inflow_model = True
        # measured disturbance = rigid-body wrench minus the rotor wrench. True: the wrench the rotors APPLY (rotor
        # table at the sensed rotor speeds and local wind); False: the wrench COMMANDED at the last step, which also
        # counts rotor lag and saturation (commands the rotors cannot follow) as disturbance.
        self.is_measuring_applied_wrench = True
        # wall contact (force-control tasks, e.g. drone.trajectory.WallPushAndSlide): contact_wrench_source() gives
        # the measured contact force on the drone (inertial frame [N]) and its lever arm (body frame [m]), or None
        # (no contact sensing). With a source the contact wrench is taken out of the measured disturbance, so the
        # estimators see the aerodynamics only, and a reference with f_contact_d > 0 switches the axis along its
        # contact_normal from position to force control (contact_force_feedback).
        self.contact_wrench_source = None
        self.contact_force = np.zeros(3)
        self.contact_lever = np.zeros(3)
        self.k_contact_force = 1.0     # contact-force feedback gain [-]; 0: feedforward of the desired force only
        # velocity damping along the wall normal in force control [N/(m/s)]: the closing speed under the push F_d is
        # about F_d / k_contact_damping (0.2 m/s at 5 N), so the rod does not bounce off a rigid wall
        self.k_contact_damping = 25.0
        print("DroneController: using inflow model: ", self.is_using_inflow_model)
        print("DroneController: closed-loop disturbance estimator: ", self.disturbance_estimator_choice.name)

        self.params = drone
        self.e_x = np.array([0.0, 0.0, 0.0])
        self.e_v = np.array([0.0, 0.0, 0.0])
        self.e_a = np.array([0.0, 0.0, 0.0])
        self.e_j = np.array([0.0, 0.0, 0.0])
        self.e_r = np.array([0.0, 0.0, 0.0])
        self.e_omega = np.array([0.0, 0.0, 0.0])
        self.pose_desired = np.eye(3)  # intertial frame
        self.pose_desired_dot = np.eye(3)  # intertial frame
        self.pose_desired_dot2 = np.eye(3) # intertial frame
        self.omega_desired = np.array([0.0, 0.0, 0.0])
        self.omega_desired_dot = np.array([0.0, 0.0, 0.0])
        self.b_3d = np.array([0.0, 0.0, 0.0])
        self.b_2d = np.array([0.0, 0.0, 0.0])
        self.f = np.array([0.0, 0.0, 0.0])  # propulsion force, positive in +z direction of body frame.
        self.f_dot = np.array([0.0, 0.0, 0.0])
        self.torque = np.array([0.0, 0.0, 0.0])
        self.f_d = np.array([0.0, 0.0, 0.0])    # desired force in inertial frame
        self.f_d_dot = np.array([0.0, 0.0, 0.0])
        self.psi_r_rd = 0.0 # debug use only
        self.force_motor_desired = np.array([0.0, 0.0, 0.0, 0.0])   # motor thrust in body frame, positive in z direction of body frame
        self.force_motor_available = np.array([0.0, 0.0, 0.0, 0.0])
        self.rotation_speed = np.array([0.0, 0.0, 0.0, 0.0])
        self.disturbance_estimator = disturbance_estimator.DaimlDisturbanceEstimator(disturbance_model_name, 0.01, daiml_torque_model_name)
        self.f_disturb = np.array([0.0, 0.0, 0.0])
        self.torque_disturb = np.array([0.0, 0.0, 0.0])        
        self.baseline_disturbance_estimator = disturbance_estimator.BaselineDisturbanceEstimator(0.01)
        self.f_disturb_base = np.array([0.0, 0.0, 0.0])
        self.torque_disturb_base = np.array([0.0, 0.0, 0.0])
        self.bemt_disturbance_estimator = disturbance_estimator.SimpleNetDisturbanceEstimator(bemt_disturbance_model_name, 0.01)
        self.f_disturb_bemt = np.array([0.0, 0.0, 0.0])
        self.torque_disturb_bemt = np.array([0.0, 0.0, 0.0])
        self.sequence_disturbance_estimator = disturbance_estimator.SequenceNetDisturbanceEstimator(sequence_disturbance_model_name, 0.01)
        self.f_disturb_seq = np.array([0.0, 0.0, 0.0])
        self.torque_disturb_seq = np.array([0.0, 0.0, 0.0])
        self.wiba_disturbance_estimator = disturbance_estimator.WIBADisturbanceEstimator(wiba_disturbance_model_name, 0.01, wiba_torque_model_name)
        self.f_disturb_wiba = np.array([0.0, 0.0, 0.0])
        self.torque_disturb_wiba = np.array([0.0, 0.0, 0.0])
        self.propeller_force_table = propeller_lookup_table.PropellerLookupTable.Reader(propeller_lookup_table_name)
        self.propeller = propeller.apc_8x6
        self.is_warmed_up = False
        self.warm_up_count = 0
        self.warm_up_count_max = 0

        # saturation parameters
        self.max_f_feedback = 30.0  # feedback force saturation
        self.max_f_disturb_compensation = 30.0  # disturbance compensation force saturation
        self.b_2d_norm_min = 1e-3   # minimum norm to avoid singularity
        self.max_torque = 10.0  # maximum torque
        # disturbance compensation torque saturation; 3.0 until 2026-12-20, which clamped the CFD (-9,0,-1) wind's pitch
        # moment (mean -2.6 N m, above 3 N m 18 % of the time)
        self.max_torque_disturb_compensation = 5.0
        # torque compensation is applied like the force compensation: -estimate, saturated, no extra filter.
        # Its bandwidth comes from the estimator (R, Q, lambda and the composite tracking error e_omega).
        self.torque_disturb_compensation = np.array([0.0, 0.0, 0.0])

        self._log_data = {
            "e_x":                     None,
            "e_v":                     None,
            "e_a":                     None,
            "e_j":                     None,
            "e_r":                     None,
            "e_omega":                 None,
            "psi_r_rd":                None,
            "f_ctrl_input":            None,
            "f_ctrl_input_dot":        None,
            "f_d":                     None,
            "f_d_dot":                 None,
            "f_d_dot2":                None,
            "f_feedback":              None,
            "f_feedforward":           None,
            "f_disturb_compensation":  None,
            "f_disturb_est":           None,
            "f_disturb_est_base":      None,
            "f_disturb_est_bemt":      None,
            "f_disturb_est_seq":       None,
            "f_disturb_est_wiba":      None,
            "f_disturb_sensed_raw":    None,
            "torque_disturb_sensed_raw": None,
            "torque_ctrl_input":       None,
            "torque_feedback":         None,
            "torque_coriolis":         None,
            "torque_feedforward":      None,
            "torque_disturb_compensation": None,
            "torque_disturb_est":      None,
            "torque_disturb_est_base": None,
            "torque_disturb_est_bemt": None,
            "torque_disturb_est_seq":  None,
            "torque_disturb_est_wiba": None,
            "omega_desired":           None,
            "pose_desired":            None,
            "pose_desired_dot":        None,
            "pose_desired_dot2":       None,
            "f_motor_desired":                  None,
            "rotor_speeds_desired":             None,
            "rotor_speeds_desired_with_inflow": None,
            "rotor_speeds_desired_no_inflow":   None,
        }

    def _log(self, name: str, value) -> None:
        self._log_data[name] = value.copy() if hasattr(value, 'copy') else value

    def step(self, sensor_data: simulation.interface.SensorData, ref: trajectory.TrajectoryReference):
        self.step_contact_wrench()
        self.step_tracking_error(sensor_data, ref)
        self.step_disturbance_estimator(sensor_data)
        # if not self.is_warmed_up:
        #     self.warm_up_count += 1
        #     # skip disturbance estimator at the first cycle to prevent large initial deviation
        #     self.f_disturb = np.array([0.0, 0.0, 0.0])
        #     self.torque_disturb = np.array([0.0, 0.0, 0.0]) 
        #     if self.warm_up_count > self.warm_up_count_max:
        #         self.is_warmed_up = True
      
        self.step_desired_force(sensor_data, ref)
        self.step_tracking_control(sensor_data)
        self._log("f_ctrl_input", sensor_data.pose @ self.f)
        self._log("f_ctrl_input_dot", sensor_data.pose @ self.f_dot)
        self.step_desired_pose(ref)
        self.step_attitude_error(sensor_data)
        self.step_attitude_control(sensor_data)
        self.step_error_function_so3(sensor_data)
        self.step_motor_output(sensor_data)

    def step_disturbance_estimator(self, sensor_data: simulation.interface.SensorData):
        # tracking_error = np.zeros(6)  # assume no tracking error term in disturbance estimator
        # composite tracking error: e_v for force; e_omega (previous step) for torque, only when the
        # torque estimate is fed back (otherwise the torque axes adapt on the measurement alone)
        e_omega = self.e_omega if self.is_compensating_torque_disturbance else np.zeros(3)
        # the estimated disturbance force is in the body frame (like the measurement), so the velocity error is
        # rotated into the body frame too; e_omega is already in the body frame
        tracking_error = np.hstack((sensor_data.pose.T @ self.e_v, e_omega))
        sensed_disturbance = self.get_sensed_disturbance(sensor_data)
        self._log("f_disturb_sensed_raw", sensed_disturbance[0:3])
        self._log("torque_disturb_sensed_raw", sensed_disturbance[3:6])
        self.disturbance_estimator.step_disturbance(
            sensor_data.position,
            sensor_data.v,
            sensor_data.q,
            sensor_data.omega,
            self.f[2],
            self.torque,
            np.array([sensor_data.rotors.rotors[0].rotation_speed,
                      sensor_data.rotors.rotors[1].rotation_speed,
                      sensor_data.rotors.rotors[2].rotation_speed,
                      sensor_data.rotors.rotors[3].rotation_speed]),
            sensed_disturbance,
            tracking_error,
            sensor_data.omega_dot,
        )
        self.f_disturb = self.disturbance_estimator.get_disturbance_force()
        self.torque_disturb = self.disturbance_estimator.get_disturbance_torque()
        self._log("f_disturb_est", self.f_disturb)
        self._log("torque_disturb_est", self.torque_disturb)

        self.baseline_disturbance_estimator.step_disturbance(
            sensed_disturbance,
            tracking_error
        )
        self.f_disturb_base = self.baseline_disturbance_estimator.get_disturbance_force()
        self.torque_disturb_base = self.baseline_disturbance_estimator.get_disturbance_torque()
        self._log("f_disturb_est_base", self.f_disturb_base)
        self._log("torque_disturb_est_base", self.torque_disturb_base)

        predicted_force, predicted_torque = self.get_predicted_air_force(sensor_data)
        # predicted_force = predicted_force + self.f  # f_predicted = f_control + f_disturb; f_control = -self.f
        predicted_force = predicted_force*np.array([1.0, 1.0, 0.0]) # z contains rotor thrust, is not part of disturbance
        predicted_torque = predicted_torque - self.torque  # t_predicted = t_control + t_disturb; t_control = self.torque
        self.bemt_disturbance_estimator.step_disturbance(
            sensor_data.v,
            sensor_data.q,
            sensor_data.omega,
            sensor_data.rotors.rotors[0].local_wind_velocity,
            sensor_data.rotors.rotors[1].local_wind_velocity,
            sensor_data.rotors.rotors[2].local_wind_velocity,
            sensor_data.rotors.rotors[3].local_wind_velocity,
            np.array([sensor_data.rotors.rotors[0].rotation_speed,
                      sensor_data.rotors.rotors[1].rotation_speed,
                      sensor_data.rotors.rotors[2].rotation_speed,
                      sensor_data.rotors.rotors[3].rotation_speed]),
            sensed_disturbance,
            tracking_error,
            predicted_force,
            predicted_torque
        )
        self.f_disturb_bemt = self.bemt_disturbance_estimator.get_disturbance_force()
        self.torque_disturb_bemt = self.bemt_disturbance_estimator.get_disturbance_torque()*0.0 # assume no angular acceleration available to estimate torque disturbance
        self._log("f_disturb_est_bemt", self.f_disturb_bemt)
        self._log("torque_disturb_est_bemt", self.torque_disturb_bemt)

        # windowed sequence model (GRU/TCN/ResMLP) + adaptive residual observer. Inputs match
        # the bemt_infused schema (incl. rotor-level local wind velocity) flattened over the
        # window; the net predicts disturbance FORCE in body frame and the adaptive filters fit
        # the measured-minus-predicted residual. Feed keys must match config/sequence_net/input_label_map.yaml.
        self.sequence_disturbance_estimator.step_disturbance(
            {
                "q":                          sensor_data.q,
                "v":                          sensor_data.v,
                "sensed_omega":               sensor_data.omega,
                "rotor_0_local_wind_velocity": sensor_data.rotors.rotors[0].local_wind_velocity,
                "rotor_1_local_wind_velocity": sensor_data.rotors.rotors[1].local_wind_velocity,
                "rotor_2_local_wind_velocity": sensor_data.rotors.rotors[2].local_wind_velocity,
                "rotor_3_local_wind_velocity": sensor_data.rotors.rotors[3].local_wind_velocity,
                "rotor_0_rotation_spd":       sensor_data.rotors.rotors[0].rotation_speed,
                "rotor_1_rotation_spd":       sensor_data.rotors.rotors[1].rotation_speed,
                "rotor_2_rotation_spd":       sensor_data.rotors.rotors[2].rotation_speed,
                "rotor_3_rotation_spd":       sensor_data.rotors.rotors[3].rotation_speed,
            },
            sensed_disturbance,
            tracking_error
        )
        self.f_disturb_seq = self.sequence_disturbance_estimator.get_disturbance_force()
        self.torque_disturb_seq = self.sequence_disturbance_estimator.get_disturbance_torque()
        self._log("f_disturb_est_seq", self.f_disturb_seq)
        self._log("torque_disturb_est_seq", self.torque_disturb_seq)

        # WIBA: basis from a window of magnitude-free features (learning.wiba_model.basis_frame_from_fields);
        # coefficients by the estimator's law (default: DAIML's observer)
        wiba_fields = {"q": sensor_data.q, "v": sensor_data.v, "sensed_omega": sensor_data.omega}
        for i, rotor in enumerate(sensor_data.rotors.rotors):
            wiba_fields[f"rotor_{i}_rotation_spd"] = rotor.rotation_speed
            wiba_fields[f"rotor_{i}_sensed_wind_velocity"] = rotor.sensed_wind_velocity
            wiba_fields[f"rotor_{i}_local_wind_velocity"] = rotor.local_wind_velocity
            wiba_fields[f"rotor_{i}_velocity"] = rotor.velocity_inertial_frame
        self.wiba_disturbance_estimator.step_disturbance(wiba_fields, sensed_disturbance, tracking_error)
        self.f_disturb_wiba = self.wiba_disturbance_estimator.get_disturbance_force()
        self.torque_disturb_wiba = self.wiba_disturbance_estimator.get_disturbance_torque()
        self._log("f_disturb_est_wiba", self.f_disturb_wiba)
        self._log("torque_disturb_est_wiba", self.torque_disturb_wiba)

    def get_selected_disturbance(self) -> tuple[np.ndarray, np.ndarray]:
        """(force, torque) disturbance estimate of the closed-loop estimator, body frame."""
        match self.disturbance_estimator_choice:
            case DisturbanceEstimatorChoice.BASELINE:   return self.f_disturb_base, self.torque_disturb_base
            case DisturbanceEstimatorChoice.PURE_DAIML: return self.f_disturb, self.torque_disturb
            case DisturbanceEstimatorChoice.BEMT:       return self.f_disturb_bemt, self.torque_disturb_bemt
            case DisturbanceEstimatorChoice.SEQUENCE:   return self.f_disturb_seq, self.torque_disturb_seq
            case DisturbanceEstimatorChoice.WIBA:       return self.f_disturb_wiba, self.torque_disturb_wiba
            case _: raise ValueError(f"unhandled estimator choice: {self.disturbance_estimator_choice}")

    def get_predicted_air_force(self, sensor_data: simulation.interface.SensorData):
        """Get predicted air force and torque on drone from propeller lookup table.

        Args:
            sensor_data (simulation.interface.SensorData): Current sensor measurements including rotor states

        Returns:
            tuple: (f_propeller, t_propeller) - Predicted force and torque in body frame
        """
        forces = []
        torques = []
        for rotor in sensor_data.rotors.rotors:
            force, v_i = self.propeller_force_table.get_rotor_forces(
                rotor.local_wind_velocity,
                rotor.velocity_inertial_frame,
                rotor.pose,
                rotor.rotation_speed,
                rotor.is_ccw_blade
            )
            forces.append(force)
            torques.append(np.cross(rotor.relative_position_inertial_frame, force))
        f_propeller = sum(forces)
        t_propeller = sum(torques)
        f_propeller = sensor_data.pose.T@f_propeller  # convert to body frame
        t_propeller = sensor_data.pose.T@t_propeller  # convert to body frame
        
        return f_propeller, t_propeller

    def get_applied_wrench(self, sensor_data: simulation.interface.SensorData) -> tuple[np.ndarray, np.ndarray]:
        """Body thrust [0, 0, f_z] and torque that the rotors apply at their sensed speeds: the rotor table at each
        rotor's local wind (the table step_motor_output inverts), thrust = body-z component of each rotor force.
        Without the inflow model the controller's rotor model is the same table at zero relative wind (the one
        step_motor_output inverts then), so the inflow effect is measured as part of the disturbance."""
        thrust = np.zeros(len(sensor_data.rotors.rotors))
        for i, rotor in enumerate(sensor_data.rotors.rotors):
            force, _ = self.propeller_force_table.get_rotor_forces(
                rotor.local_wind_velocity if self.is_using_inflow_model else np.zeros(3),
                rotor.velocity_inertial_frame if self.is_using_inflow_model else np.zeros(3),
                rotor.pose,
                rotor.rotation_speed,
                rotor.is_ccw_blade
            )
            thrust[i] = (rotor.pose.T @ force)[2]
        wrench = self.params.m_thrust_to_wrench @ thrust
        return np.array([0.0, 0.0, wrench[0]]), wrench[1:]

    def step_contact_wrench(self) -> None:
        """Read the measured contact wrench (contact_wrench_source) for this tick."""
        if self.contact_wrench_source is not None:
            force, lever = self.contact_wrench_source()
            self.contact_force, self.contact_lever = np.asarray(force, float), np.asarray(lever, float)
            self._log("f_contact_measured", self.contact_force)

    def contact_force_feedback(self, sensor_data: simulation.interface.SensorData,
                               ref: trajectory.TrajectoryReference, f_feedback: np.ndarray) -> np.ndarray:
        """Hybrid force / position control at a wall. While the reference asks for a contact force
        (ref.f_contact_d = F_d > 0), the feedback along the wall normal n (ref.contact_normal, pointing from the wall to
        the drone) is replaced by the push
            f_n = -F_d - k_F (F_d - F_n) - k_c (v - v_d) . n,      F_n = (measured contact force on the drone) . n
        and the tangential feedback is kept. The gravity / acceleration feedforward and the disturbance compensation
        act on every axis as usual, so in steady contact F_n - F_d = (estimated - true aerodynamic force along n) /
        (1 + k_F): the force error measures the disturbance estimate along the wall normal."""
        f_d_n = float(getattr(ref, "f_contact_d", 0.0))
        if f_d_n <= 0.0:
            return f_feedback
        n = np.asarray(ref.contact_normal, float)
        f_n = (-f_d_n - self.k_contact_force*(f_d_n - self.contact_force @ n)
               - self.k_contact_damping*((sensor_data.v - ref.v_d) @ n))
        return f_feedback - (f_feedback @ n)*n + f_n*n

    def get_sensed_disturbance(self, sensor_data: simulation.interface.SensorData):
        """Disturbance force and torque in body frame: rigid-body wrench minus the rotor wrench, applied
        (is_measuring_applied_wrench) or commanded at the last step"""
        if self.is_measuring_applied_wrench:
            f_rotor, torque_rotor = self.get_applied_wrench(sensor_data)
        else:
            f_rotor, torque_rotor = self.f, self.torque
        f_disturb = (
            -f_rotor
            + sensor_data.pose.T @ (
            sensor_data.v_dot * self.params.m
            - self.params.m * params.Environment.g * np.array([0.0, 0.0, -1.0])
            )
        )

        tq_disturbance = (
            self.params.inertia @ sensor_data.omega_dot
            + utils.get_hat_map(sensor_data.omega) @ self.params.inertia @ sensor_data.omega
            - torque_rotor
        )
        if getattr(self, "contact_wrench_source", None) is not None:     # aerodynamics only: remove the contact
            f_contact_body = sensor_data.pose.T @ self.contact_force
            f_disturb = f_disturb - f_contact_body
            tq_disturbance = tq_disturbance - np.cross(self.contact_lever, f_contact_body)

        return np.hstack((f_disturb, tq_disturbance))

    def step_desired_force(self, sensor_data: simulation.interface.SensorData, ref: trajectory.TrajectoryReference, can_sense_jerk: bool=False, can_plan_jerk: bool=False):
        f_feedback = -params.Control.k_x*self.e_x - params.Control.k_v*self.e_v
        f_feedback = self.contact_force_feedback(sensor_data, ref, f_feedback)
        f_feedback = utils.saturate_vector_norm(f_feedback, self.max_f_feedback)

        f_disturb_compensation = np.array([0.0, 0.0, 0.0])
        f_disturb_selected, _ = self.get_selected_disturbance()
        f_disturb_compensation = -sensor_data.pose@f_disturb_selected # add disturbance force

        f_disturb_compensation = utils.saturate_vector_norm(f_disturb_compensation, self.max_f_disturb_compensation)

        e3_negative = np.array([0.0, 0.0, -1.0])
        f_feedforward = -self.params.m*params.Environment.g*e3_negative + self.params.m*ref.x_d_dot2
        self.f_d = f_feedback + f_feedforward + f_disturb_compensation
        self._log("f_feedback", f_feedback)
        self._log("f_feedforward", f_feedforward)
        self._log("f_disturb_compensation", f_disturb_compensation)
        if np.abs(self.f_d@self.f_d) < 0.0001:
            warnings.warn("DroneController: f_d too close to 0")
            self.f_d = -0.0001*e3_negative    # small upward force direction
        self.e_a = (sensor_data.pose@self.f + self.params.m*params.Environment.g*e3_negative
                    - f_disturb_compensation)/self.params.m - ref.x_d_dot2
        if can_plan_jerk:
            self.f_d_dot = (-params.Control.k_x*self.e_v - params.Control.k_v *
                            self.e_a + self.params.m*ref.x_d_dot3)
        else:
            self.f_d_dot = (-params.Control.k_x*self.e_v - params.Control.k_v *
                            self.e_a)
        if can_sense_jerk:
            self.e_j = sensor_data.pose@self.f_dot/self.params.m - ref.x_d_dot3
        else:
            self.e_j = np.array([0.0, 0.0, 0.0])
        if can_plan_jerk:
            self.f_d_dot2 = (-params.Control.k_x*self.e_a - params.Control.k_v *
                            self.e_j + self.params.m*ref.x_d_dot4)
        else:
            self.f_d_dot2 = (-params.Control.k_x*self.e_a - params.Control.k_v *
                            self.e_j)
        self._log("f_d", self.f_d)
        self._log("f_d_dot", self.f_d_dot)
        self._log("f_d_dot2", self.f_d_dot2)
        self._log("e_a", self.e_a)
        self._log("e_j", self.e_j)

    def step_tracking_control(self, sensor_data: simulation.interface.SensorData):
        self.f, self.f_dot = DroneController.project_desired_force_to_body_thrust(
            self.f_d,
            self.f_d_dot,
            sensor_data.pose,
            sensor_data.omega,
        )

    @staticmethod
    def project_desired_force_to_body_thrust(f_d, f_d_dot, pose, omega_body):
        """
        project desired force on b3 to generate control input force
        """        
        e3 = np.array([0.0, 0.0, 1.0])
        b3 = pose[:, 2]
        b3_dot = np.cross(pose @ omega_body, b3)

        f = (f_d @ b3) * e3
        f_dot = (
            (f_d_dot @ b3) * e3
            + (f_d @ b3_dot) * e3
            + (f_d @ b3) * np.cross(omega_body, e3)
        )
        
        """
        Or equivalently, convert self.f into world frame first: self.f_world = sensor_data.pose @ self.f, then take derivative in world frame, and convert back to body frame:
        self.f_dot = sensor_data.pose.T @ (
            (self.f_d_dot @ b3) * b3
            + (self.f_d @ b3_dot) * b3
            + (self.f_d @ b3) * ((sensor_data.pose @ sensor_data.omega) @ b3)
        )
        """
        return f, f_dot

    def step_attitude_control(self, sensor_data: simulation.interface.SensorData, can_use_omega_desired_dot: bool=False):
        yaw_weight = 0.2
        w = np.diag([1.0, 1.0, yaw_weight]) # Mz is weaker
        torque_feedback = -params.Control.k_r*self.e_r - params.Control.k_omega*self.e_omega
        torque_feedback = w@torque_feedback
        torque_coriolis = np.cross(sensor_data.omega, self.params.inertia@sensor_data.omega)
        if can_use_omega_desired_dot:
            torque_feedforward = - self.params.inertia@(
                utils.get_hat_map(sensor_data.omega)@sensor_data.pose.T@self.omega_desired - sensor_data.pose.T@self.omega_desired_dot)
        else:
            torque_feedforward = - self.params.inertia@(
                utils.get_hat_map(sensor_data.omega)@sensor_data.pose.T@self.omega_desired)
        torque_feedback = utils.saturate_vector_norm(torque_feedback, self.max_torque)
        torque_feedforward = utils.saturate_vector_norm(torque_feedforward, self.max_torque)
        self._log("torque_feedback", torque_feedback)
        self._log("torque_coriolis", torque_coriolis)
        self._log("torque_feedforward", torque_feedforward)
        self.torque_disturb_compensation = self.get_torque_disturb_compensation()
        self._log("torque_disturb_compensation", self.torque_disturb_compensation)
        self.torque = torque_feedback + torque_coriolis + torque_feedforward + self.torque_disturb_compensation

        # torque saturation
        self.torque = utils.saturate_vector_norm(self.torque, self.max_torque)
        self._log("torque_ctrl_input", self.torque)


    def get_torque_disturb_compensation(self) -> np.ndarray:
        """Body-frame torque cancelling the selected estimator's disturbance torque, saturated; zero if
        torque compensation is off. Sensed disturbance torque = J*omega_dot + omega x J*omega - torque,
        so the compensation is -estimate."""
        if not self.is_compensating_torque_disturbance:
            return np.zeros(3)
        _, torque_disturb_selected = self.get_selected_disturbance()
        return utils.saturate_vector_norm(-torque_disturb_selected, self.max_torque_disturb_compensation)

    def step_desired_pose(self, ref: trajectory.TrajectoryReference):
        b_3d, b_3d_dot, b_3d_dot2 = utils.get_unit_vector_derivatives(self.f_d,
                                                                      self.f_d_dot, self.f_d_dot2)
        self.b_3d = b_3d
        b_2d_unnormalized = np.cross(self.b_3d, ref.b_1d)
        norm_proj = np.linalg.norm(b_2d_unnormalized)
        if norm_proj < self.b_2d_norm_min:
            print('Warning: DroneController: b_2d_unnormalized too close to 0, use previous value')
            b_2d = self.b_2d
            b_2d_dot = np.zeros(3)
            b_2d_dot2 = np.zeros(3)
        else:
            b_2d_unnormalized_dot = np.cross(
                b_3d_dot, ref.b_1d) + np.cross(self.b_3d, ref.b_1d_dot)
            b_2d_unnormalized_dot2 = np.cross(b_3d_dot2, ref.b_1d) + 2*np.cross(
                b_3d_dot, ref.b_1d_dot) + np.cross(self.b_3d, ref.b_1d_dot2)
            (b_2d, b_2d_dot, b_2d_dot2) = utils.get_unit_vector_derivatives(
                b_2d_unnormalized, b_2d_unnormalized_dot, b_2d_unnormalized_dot2)
        self.b_2d = b_2d
        b2d_x_b3d_unnormalized = np.cross(self.b_2d, self.b_3d)
        b2d_x_b3d_unnormalized_dot = np.cross(
            b_2d_dot, self.b_3d) + np.cross(self.b_2d, b_3d_dot)
        b2d_x_b3d_unnormalized_dot2 = np.cross(b_2d_dot2, self.b_3d) + 2*np.cross(
            b_2d_dot, b_3d_dot) + np.cross(self.b_2d, b_3d_dot2)
        (b2d_x_b3d, b2d_x_b3d_dot, b2d_x_b3d_dot2) = utils.get_unit_vector_derivatives(
            b2d_x_b3d_unnormalized, b2d_x_b3d_unnormalized_dot, b2d_x_b3d_unnormalized_dot2)

        self.pose_desired = np.array([b2d_x_b3d,
                                      self.b_2d,
                                      self.b_3d]).T
        self.pose_desired_dot = np.array([b2d_x_b3d_dot,
                                          b_2d_dot,
                                          b_3d_dot]).T
        self.pose_desired_dot2 = np.array([b2d_x_b3d_dot2,
                                           b_2d_dot2,
                                           b_3d_dot2]).T
        omega_desired_hat = self.pose_desired_dot@self.pose_desired.T
        self.omega_desired = utils.get_vee_map(omega_desired_hat)
        omega_desired_dot_hat = self.pose_desired_dot2@self.pose_desired.T + \
            self.pose_desired_dot@self.pose_desired_dot.T
        self.omega_desired_dot = utils.get_vee_map(omega_desired_dot_hat)
        self._log("pose_desired", self.pose_desired)
        self._log("pose_desired_dot", self.pose_desired_dot)
        self._log("pose_desired_dot2", self.pose_desired_dot2)
        self._log("omega_desired", self.omega_desired)

    def step_tracking_error(self, sensor_data: simulation.interface.SensorData, ref: trajectory.TrajectoryReference):
        self.e_x = sensor_data.position - ref.x_d
        self.e_v = sensor_data.v - ref.v_d
        self._log("e_x", self.e_x)
        self._log("e_v", self.e_v)

    def step_attitude_error(self, sensor_data: simulation.interface.SensorData):
        self.e_r = utils.get_vee_map(
            0.5*(self.pose_desired.T@sensor_data.pose - sensor_data.pose.T@self.pose_desired))
        self.e_omega = sensor_data.omega - sensor_data.pose.T@self.omega_desired
        self._log("e_r", self.e_r)
        self._log("e_omega", self.e_omega)

    def step_error_function_so3(self, sensor_data: simulation.interface.SensorData):
        '''The error function on SO(3) is defined as the angle between the desired and actual rotation matrix.
        debug purpose only, does not need to use in controller
        '''
        self.psi_r_rd = 0.5*(1 - self.pose_desired[:,0]@sensor_data.pose[:,0] +
                        1 - self.pose_desired[:,1]@sensor_data.pose[:,1] +
                        1 - self.pose_desired[:,2]@sensor_data.pose[:,2])
        self._log("psi_r_rd", self.psi_r_rd)
    
    def step_motor_output(self, sensor_data: simulation.interface.SensorData):
        self.force_motor_desired = self.params.m_wrench_to_thrust@np.hstack((self.f[2], self.torque))

        rotation_speed_with_inflow = np.zeros(4)
        rotation_speed_no_inflow = np.zeros(4)

        # with inflow model: use background wind speed
        # # alternatively, use sensed wind speed:
        # for i, thrust in enumerate(self.force_motor_desired):
        #     rotation_speed_with_inflow[i] = self.propeller_force_table.get_rotation_speed_sensed_wind(
        #         sensor_data.rotors.rotors[i].sensed_wind_velocity,
        #         sensor_data.rotors.rotors[i].velocity_inertial_frame,
        #         sensor_data.rotors.rotors[i].pose,
        #         sensor_data.rotors.rotors[i].rotation_speed,
        #         thrust
        #     )
        for i, thrust in enumerate(self.force_motor_desired):
            rotation_speed_with_inflow[i] = self.propeller_force_table.get_rotation_speed(
                sensor_data.rotors.rotors[i].local_wind_velocity,
                sensor_data.rotors.rotors[i].velocity_inertial_frame,
                sensor_data.rotors.rotors[i].pose,
                sensor_data.rotors.rotors[i].rotation_speed,
                thrust
            )

        # without inflow model: zero wind
        for i, thrust in enumerate(self.force_motor_desired):
            rotation_speed_no_inflow[i] = self.propeller_force_table.get_rotation_speed(
                np.zeros(3),
                np.zeros(3),
                sensor_data.rotors.rotors[i].pose,
                sensor_data.rotors.rotors[i].rotation_speed,
                thrust
            )

        if self.is_using_inflow_model:
            self.rotation_speed = rotation_speed_with_inflow.copy()
        else:
            self.rotation_speed = rotation_speed_no_inflow.copy()

        self._log("f_motor_desired", self.force_motor_desired)
        self._log("rotor_speeds_desired", self.rotation_speed)
        self._log("rotor_speeds_desired_with_inflow", rotation_speed_with_inflow)
        self._log("rotor_speeds_desired_no_inflow", rotation_speed_no_inflow)

    def get_control_output(self):
        """controller provides yaw torque and rotation speed because rotor yaw torque is not modeled"""
        return simulation.interface.ControllerOutput(self.rotation_speed, np.array([0.0, 0.0, self.f[2]]), self.torque)

    def get_log_data(self) -> dict:
        return self._log_data

