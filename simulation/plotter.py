import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import Normalize

import plot_utils
import drone.utils as utils

class Plotter:
    def __init__(self, t_span, dt):
        self.t_span = t_span
        self.dt = dt

    @classmethod
    def from_output(cls, output: dict, dt: float = 0.01):
        """Build a Plotter from a logged output dict alone -- no simulation Manager/Engine needed.
        t_span is reconstructed from the number of logged rows and dt (engine default 0.01), so a
        saved dump can be loaded and plotted standalone:

            output = sim_logger.Logger.load_full_log()   # latest dump
            plotter.Plotter.from_output(output).plot_disturbance_force(output)
        """
        n = len(next(iter(output.values())))
        return cls(np.arange(n) * dt, dt)

    def make_plots(self, logger_output: np.ndarray, has_animation=False):
        # plot
        self.plot_3d_trace(logger_output)
        self.plot_trajectory_tracking(logger_output)
        self.plot_rotor(logger_output)
        # self.plot_position_and_derivatives(logger_output)
        # self.plot_omega_and_derivatives(logger_output)
        # self.plot_pose_and_derivatives(logger_output)
        # self.plot_quaternion(logger_output)
        self.plot_force_and_torque(logger_output)
        self.plot_position_tracking_error(logger_output)
        self.plot_pose_tracking_error(logger_output)
        # self.plot_desired_force(logger_output)
        # self.plot_control_input_force(logger_output)
        self.plot_pose_desired(logger_output)
        self.plot_omega_desired(logger_output)
        self.plot_disturbance_force(logger_output)
        self.plot_2d_xz_yz_trace(logger_output)
        self.plot_contact_force(logger_output)
        self.plot_task_trajectory(logger_output)
        if has_animation:
            self.ani = self.animate_pose(logger_output)

    def plot_trajectory_tracking(self, logger: np.ndarray):
        fig, axs = plt.subplots(3, 3, sharex=True, figsize=(14, 9))
        fig.suptitle('position_tracking')

        state_labels = ['x', 'y', 'z']

        # ===== position =====
        for i in range(3):
            actual_line = axs[i, 0].plot(
                self.t_span,
                logger["position"][:, i],
                linestyle='-',
                label='actual'
            )[0]

            axs[i, 0].plot(
                self.t_span,
                logger["x_d"][:, i],
                linestyle='--',
                color=actual_line.get_color(),
                label='planned'
            )

            axs[i, 0].set_ylabel(state_labels[i])

        # ===== velocity =====
        for i in range(3):
            actual_line = axs[i, 1].plot(
                self.t_span,
                logger["v"][:, i],
                linestyle='-',
                label='actual'
            )[0]

            axs[i, 1].plot(
                self.t_span,
                logger["v_d"][:, i],
                linestyle='--',
                color=actual_line.get_color(),
                label='planned'
            )

            axs[i, 1].set_ylabel(f'v_{state_labels[i]}')

        # ===== acceleration =====
        for i in range(3):
            actual_line = axs[i, 2].plot(
                self.t_span,
                logger["dv"][:, i],
                linestyle='-',
                label='actual'
            )[0]

            axs[i, 2].plot(
                self.t_span,
                logger["x_d_dot2"][:, i],
                linestyle='--',
                color=actual_line.get_color(),
                label='planned'
            )

            axs[i, 2].set_ylabel(f'a_{state_labels[i]}')

        # ===== titles =====
        axs[0, 0].set_title('position')
        axs[0, 1].set_title('velocity')
        axs[0, 2].set_title('acceleration')

        # ===== legends =====
        for j in range(3):
            axs[0, j].legend()

        # ===== x labels =====
        for ax in axs[-1, :]:
            ax.set_xlabel('time [s]')

        plt.tight_layout()

    def plot_position_and_derivatives(self, logger: np.ndarray):
        """This plot checks the consistency of dynamics ODE"""
        fig, axs = plt.subplots(3, 4, sharex=True)
        fig.suptitle('position_and_derivatives')
        axs[0, 0].plot(self.t_span, logger["position"][:, 0], marker='x')
        axs[1, 0].plot(self.t_span, logger["position"][:, 1], marker='x')
        axs[2, 0].plot(self.t_span, logger["position"][:, 2], marker='x')
        axs[0, 0].set_ylabel('x')
        axs[1, 0].set_ylabel('y')
        axs[2, 0].set_ylabel('z')
        axs[0, 1].plot(self.t_span, logger["v"][:, 0], marker='x')
        axs[1, 1].plot(self.t_span, logger["v"][:, 1], marker='x')
        axs[2, 1].plot(self.t_span, logger["v"][:, 2], marker='x')
        t_diff, position_diff = utils.get_signal_derivative(self.t_span, logger["position"], self.dt)
        axs[0, 1].plot(t_diff, position_diff[:, 0], marker='.')
        axs[1, 1].plot(t_diff, position_diff[:, 1], marker='.')
        axs[2, 1].plot(t_diff, position_diff[:, 2], marker='.')
        axs[0, 1].set_ylabel('v_x')
        axs[1, 1].set_ylabel('v_y')
        axs[2, 1].set_ylabel('v_z')
        axs[0, 2].plot(self.t_span, logger["dv"][:, 0], marker='x')
        axs[1, 2].plot(self.t_span, logger["dv"][:, 1], marker='x')
        axs[2, 2].plot(self.t_span, logger["dv"][:, 2], marker='x')
        t_diff, v_diff = utils.get_signal_derivative(self.t_span, logger["v"], self.dt)
        axs[0, 2].plot(t_diff, v_diff[:, 0], marker='.')
        axs[1, 2].plot(t_diff, v_diff[:, 1], marker='.')
        axs[2, 2].plot(t_diff, v_diff[:, 2], marker='.')
        axs[0, 2].set_ylabel('a_x')
        axs[1, 2].set_ylabel('a_y')
        axs[2, 2].set_ylabel('a_z')        
        axs[0, 2].legend(['accel from dynamics', 'v_diff as accel to check numerical precision'])
        t_diff, a_diff = utils.get_signal_derivative(self.t_span, logger["dv"], self.dt)
        axs[0, 3].plot(t_diff, a_diff[:, 0], marker='.')
        axs[1, 3].plot(t_diff, a_diff[:, 1], marker='.')
        axs[2, 3].plot(t_diff, a_diff[:, 2], marker='.')
        axs[0, 3].legend(['a_diff as jerk'])
        axs[0, 2].set_ylabel('j_x')
        axs[1, 2].set_ylabel('j_y')
        axs[2, 2].set_ylabel('j_z')  

    def plot_quaternion(self, logger: np.ndarray):
        fig, axs = plt.subplots(5, 1, sharex=True)
        fig.suptitle('quaternion')
        axs[0].plot(self.t_span, logger["q"][:, 0], marker='x')
        axs[1].plot(self.t_span, logger["q"][:, 1], marker='x')
        axs[2].plot(self.t_span, logger["q"][:, 2], marker='x')
        axs[3].plot(self.t_span, logger["q"][:, 3], marker='x')
        axs[0].set_ylabel('q0')
        axs[1].set_ylabel('q1')
        axs[2].set_ylabel('q2')
        axs[3].set_ylabel('q3')
        axs[4].plot(self.t_span, logger["q"][:, 0]**2 +
                    logger["q"][:, 1]**2 +
                    logger["q"][:, 2]**2 +
                    logger["q"][:, 3]**2, marker='x')
        axs[4].set_ylabel('norm of q (should be 1)')

    def plot_omega_and_derivatives(self, logger: np.ndarray):
        fig, axs = plt.subplots(3, 2, sharex=True)
        fig.suptitle('omega_and_derivatives')
        axs[0, 0].plot(self.t_span, logger["omega"][:, 0], marker='x')
        axs[1, 0].plot(self.t_span, logger["omega"][:, 1], marker='x')
        axs[2, 0].plot(self.t_span, logger["omega"][:, 2], marker='x')
        axs[0, 0].set_ylabel("omega x")
        axs[1, 0].set_ylabel("omega y")
        axs[2, 0].set_ylabel("omega z")
        axs[0, 1].plot(self.t_span, logger["omega_dot"][:, 0], marker='x')
        axs[1, 1].plot(self.t_span, logger["omega_dot"][:, 1], marker='x')
        axs[2, 1].plot(self.t_span, logger["omega_dot"][:, 2], marker='x')
        t_diff, omega_diff = utils.get_signal_derivative(self.t_span, logger["omega"], self.dt)
        axs[0, 1].plot(t_diff, omega_diff[:, 0], marker='.')
        axs[1, 1].plot(t_diff, omega_diff[:, 1], marker='.')
        axs[2, 1].plot(t_diff, omega_diff[:, 2], marker='.')
        axs[0, 1].set_ylabel("omega dot x")
        axs[1, 1].set_ylabel("omega dot y")
        axs[2, 1].set_ylabel("omega dot z")

    def plot_pose_and_derivatives(self, logger: np.ndarray):
        fig1, axs1 = plt.subplots(3, 6, sharex=True)
        fig1.suptitle('pose (left) and pose_dot (right)')
        axs1[0, 0].plot(self.t_span, logger["pose"][:, 0, 0], marker='x')
        axs1[1, 0].plot(self.t_span, logger["pose"][:, 1, 0], marker='x')
        axs1[2, 0].plot(self.t_span, logger["pose"][:, 2, 0], marker='x')
        axs1[0, 1].plot(self.t_span, logger["pose"][:, 0, 1], marker='x')
        axs1[1, 1].plot(self.t_span, logger["pose"][:, 1, 1], marker='x')
        axs1[2, 1].plot(self.t_span, logger["pose"][:, 2, 1], marker='x')
        axs1[0, 2].plot(self.t_span, logger["pose"][:, 0, 2], marker='x')
        axs1[1, 2].plot(self.t_span, logger["pose"][:, 1, 2], marker='x')
        axs1[2, 2].plot(self.t_span, logger["pose"][:, 2, 2], marker='x')
        for i in range(3):
            for j in range(3):
                axs1[i, j].set_ylim(-1, 1)

        axs1[0, 3].plot(self.t_span, logger["pose_dot"][:, 0, 0], marker='x')
        axs1[1, 3].plot(self.t_span, logger["pose_dot"][:, 1, 0], marker='x')
        axs1[2, 3].plot(self.t_span, logger["pose_dot"][:, 2, 0], marker='x')
        axs1[0, 4].plot(self.t_span, logger["pose_dot"][:, 0, 1], marker='x')
        axs1[1, 4].plot(self.t_span, logger["pose_dot"][:, 1, 1], marker='x')
        axs1[2, 4].plot(self.t_span, logger["pose_dot"][:, 2, 1], marker='x')
        axs1[0, 5].plot(self.t_span, logger["pose_dot"][:, 0, 2], marker='x')
        axs1[1, 5].plot(self.t_span, logger["pose_dot"][:, 1, 2], marker='x')
        axs1[2, 5].plot(self.t_span, logger["pose_dot"][:, 2, 2], marker='x')

    def plot_trajectory(self, logger: np.ndarray):
        """Trajectory only, includes planned jerk"""
        fig, axs = plt.subplots(3, 4, sharex=True)
        fig.suptitle('trajectory')
        axs[0, 0].plot(self.t_span, logger["x_d"][:, 0], marker='.')
        axs[0, 0].set_ylabel('x')
        axs[1, 0].plot(self.t_span, logger["x_d"][:, 1], marker='.')
        axs[1, 0].set_ylabel('y')
        axs[2, 0].plot(self.t_span, logger["x_d"][:, 2], marker='.')
        axs[2, 0].set_ylabel('z')
        axs[0, 1].plot(self.t_span, logger["v_d"][:, 0], marker='.')
        axs[0, 1].set_ylabel('v_x')
        axs[1, 1].plot(self.t_span, logger["v_d"][:, 1], marker='.')
        axs[1, 1].set_ylabel('v_y')
        axs[2, 1].plot(self.t_span, logger["v_d"][:, 2], marker='.')
        axs[2, 1].set_ylabel('v_z')

        axs[0, 2].plot(self.t_span, logger["x_d_dot2"][:, 0], marker='.')
        axs[1, 2].plot(self.t_span, logger["x_d_dot2"][:, 1], marker='.')
        axs[2, 2].plot(self.t_span, logger["x_d_dot2"][:, 2], marker='.')
        axs[0, 2].set_ylabel('x_ddot')
        axs[1, 2].set_ylabel('y_ddot')
        axs[2, 2].set_ylabel('z_ddot')

        axs[0, 3].plot(self.t_span, logger["x_d_dot3"][:, 0], marker='.')
        axs[1, 3].plot(self.t_span, logger["x_d_dot3"][:, 1], marker='.')
        axs[2, 3].plot(self.t_span, logger["x_d_dot3"][:, 2], marker='.')
        axs[0, 3].set_ylabel('x_dddot')
        axs[1, 3].set_ylabel('y_dddot')
        axs[2, 3].set_ylabel('z_dddot')

    def plot_force_and_torque(self, logger: np.ndarray):
        fig, axs = plt.subplots(4, 2, sharex=True)
        fig.suptitle('force_and_torque')
        axs[0, 0].plot(self.t_span, logger["f_d"][:, 0], marker='x', label="f_d_x")
        axs[0, 0].plot(self.t_span, logger["f_ctrl_input"][:, 0], marker='.', label="f_ctrl_input_x")
        axs[0, 0].plot(self.t_span, logger["f_feedback"][:, 0], label="f_feedback_x")
        axs[0, 0].plot(self.t_span, logger["f_feedforward"][:, 0], label="f_feedforward_x")
        axs[0, 0].plot(self.t_span, logger["f_disturb_compensation"][:, 0], label="f_disturb_compensation_x")
        axs[1, 0].plot(self.t_span, logger["f_d"][:, 1], marker='x', label="f_d_y")
        axs[1, 0].plot(self.t_span, logger["f_ctrl_input"][:, 1], marker='.', label="f_ctrl_input_y")
        axs[1, 0].plot(self.t_span, logger["f_feedback"][:, 1], label="f_feedback_y")
        axs[1, 0].plot(self.t_span, logger["f_feedforward"][:, 1], label="f_feedforward_y")
        axs[1, 0].plot(self.t_span, logger["f_disturb_compensation"][:, 1], label="f_disturb_compensation_y")        
        axs[2, 0].plot(self.t_span, logger["f_d"][:, 2], marker='x', label="f_d_z")
        axs[2, 0].plot(self.t_span, logger["f_ctrl_input"][:, 2], marker='.', label="f_ctrl_input_z")
        axs[2, 0].plot(self.t_span, logger["f_feedback"][:, 2], label="f_feedback_z")
        axs[2, 0].plot(self.t_span, logger["f_feedforward"][:, 2], label="f_feedforward_z")
        axs[2, 0].plot(self.t_span, logger["f_disturb_compensation"][:, 2], label="f_disturb_compensation_z")
        axs[0, 0].legend()
        axs[1, 0].legend()
        axs[2, 0].legend()
        axs[3, 0].plot(self.t_span, np.sqrt(logger["f_d"][:, 0]**2 + 
            logger["f_d"][:, 1]**2 +
            logger["f_d"][:, 2]**2), marker='x', label="f_d_norm")
        axs[3, 0].plot(self.t_span, np.sqrt(logger["f_ctrl_input"][:, 0]**2 + 
            logger["f_ctrl_input"][:, 1]**2 +
            logger["f_ctrl_input"][:, 2]**2), marker='.', label="f_ctrl_input_norm")
        axs[3, 0].plot(self.t_span, np.sqrt(logger["f_feedback"][:, 0]**2 + 
            logger["f_feedback"][:, 1]**2 +
            logger["f_feedback"][:, 2]**2), label="f_feedback_norm")
        axs[3, 0].plot(self.t_span, np.sqrt(logger["f_feedforward"][:, 0]**2 + 
            logger["f_feedforward"][:, 1]**2 +
            logger["f_feedforward"][:, 2]**2), label="f_feedforward_norm")
        axs[3, 0].plot(self.t_span, np.sqrt(logger["f_disturb_compensation"][:, 0]**2 + 
            logger["f_disturb_compensation"][:, 1]**2 +
            logger["f_disturb_compensation"][:, 2]**2), label="f_disturb_compensation_norm")
        axs[3, 0].legend()
        axs[0, 0].set_ylabel('f_x')
        axs[1, 0].set_ylabel('f_y')
        axs[2, 0].set_ylabel('f_z')
        axs[3, 0].set_ylabel('f_norm')

        axs[0, 1].plot(self.t_span, logger["torque_ctrl_input"][:, 0], marker='x', label="torque_ctrl_input_x")
        axs[0, 1].plot(self.t_span, logger["torque_feedback"][:, 0], label="torque_feedback_x")
        axs[0, 1].plot(self.t_span, logger["torque_coriolis"][:, 0], label="torque_coriolis_x")
        axs[0, 1].plot(self.t_span, logger["torque_feedforward"][:, 0], label="torque_feedforward_x")
        axs[1, 1].plot(self.t_span, logger["torque_ctrl_input"][:, 1], marker='x', label="torque_ctrl_input_y")
        axs[1, 1].plot(self.t_span, logger["torque_feedback"][:, 1], label="torque_feedback_y")
        axs[1, 1].plot(self.t_span, logger["torque_coriolis"][:, 1], label="torque_coriolis_y")
        axs[1, 1].plot(self.t_span, logger["torque_feedforward"][:, 1], label="torque_feedforward_y")
        axs[2, 1].plot(self.t_span, logger["torque_ctrl_input"][:, 2], marker='x', label="torque_ctrl_input_z")
        axs[2, 1].plot(self.t_span, logger["torque_feedback"][:, 2], label="torque_feedback_z")
        axs[2, 1].plot(self.t_span, logger["torque_coriolis"][:, 2], label="torque_coriolis_z")
        axs[2, 1].plot(self.t_span, logger["torque_feedforward"][:, 2], label="torque_feedforward_z")
        axs[0, 1].legend()
        axs[1, 1].legend()
        axs[2, 1].legend()
        axs[3, 1].plot(self.t_span, np.sqrt(logger["torque_ctrl_input"][:, 0]**2 + 
            logger["torque_ctrl_input"][:, 1]**2 +
            logger["torque_ctrl_input"][:, 2]**2), marker='x', label="torque_ctrl_input_norm")
        axs[3, 1].plot(self.t_span, np.sqrt(logger["torque_feedback"][:, 0]**2 + 
            logger["torque_feedback"][:, 1]**2 +
            logger["torque_feedback"][:, 2]**2), label="torque_feedback_norm")
        axs[3, 1].plot(self.t_span, np.sqrt(logger["torque_coriolis"][:, 0]**2 + 
            logger["torque_coriolis"][:, 1]**2 +
            logger["torque_coriolis"][:, 2]**2), label="torque_coriolis_norm")
        axs[3, 1].plot(self.t_span, np.sqrt(logger["torque_feedforward"][:, 0]**2 + 
            logger["torque_feedforward"][:, 1]**2 +
            logger["torque_feedforward"][:, 2]**2), label="torque_feedforward_norm")
        axs[3, 1].legend()
        axs[0, 1].set_ylabel('M_x')
        axs[1, 1].set_ylabel('M_y')
        axs[2, 1].set_ylabel('M_z')
        axs[3, 1].set_ylabel('M_norm')

    def plot_position_tracking_error(self, logger: np.ndarray):
        fig, axs = plt.subplots(3, 4, sharex=True)
        fig.suptitle('position_tracking_error')
        axs[0, 0].set_title("position error x")
        axs[1, 0].set_title("position error y")
        axs[2, 0].set_title("position error z")
        axs[0, 0].plot(self.t_span, logger["e_x"][:, 0], marker='x')
        axs[1, 0].plot(self.t_span, logger["e_x"][:, 1], marker='x')
        axs[2, 0].plot(self.t_span, logger["e_x"][:, 2], marker='x')

        axs[0, 1].set_title("v error x")
        axs[1, 1].set_title("v error y")
        axs[2, 1].set_title("v error z")
        axs[0, 1].plot(self.t_span, logger["e_v"][:, 0], marker='x')
        axs[1, 1].plot(self.t_span, logger["e_v"][:, 1], marker='x')
        axs[2, 1].plot(self.t_span, logger["e_v"][:, 2], marker='x')
        t_diff, e_x_diff = utils.get_signal_derivative(
            self.t_span, logger["e_x"], self.dt)
        axs[0, 1].plot(t_diff, e_x_diff[:, 0], marker='.')
        axs[1, 1].plot(t_diff, e_x_diff[:, 1], marker='.')
        axs[2, 1].plot(t_diff, e_x_diff[:, 2], marker='.')
        t_diff, position_diff = utils.get_signal_derivative(self.t_span, logger["position"], self.dt)
        t_diff, x_d_diff = utils.get_signal_derivative(self.t_span, logger["x_d"], self.dt)
        axs[0, 1].plot(t_diff, position_diff[:, 0] - x_d_diff[:, 0], marker='.')
        axs[1, 1].plot(t_diff, position_diff[:, 1] - x_d_diff[:, 1], marker='.')
        axs[2, 1].plot(t_diff, position_diff[:, 2] - x_d_diff[:, 2], marker='.')
        axs[0, 1].plot(self.t_span, logger["v"][:, 0] - logger["v_d"][:, 0])
        axs[1, 1].plot(self.t_span, logger["v"][:, 1] - logger["v_d"][:, 1])
        axs[2, 1].plot(self.t_span, logger["v"][:, 2] - logger["v_d"][:, 2])

        axs[0, 2].set_title("a error x")
        axs[1, 2].set_title("a error y")
        axs[2, 2].set_title("a error z")
        axs[0, 2].plot(self.t_span, logger["e_a"][:, 0], marker='x')
        axs[1, 2].plot(self.t_span, logger["e_a"][:, 1], marker='x')
        axs[2, 2].plot(self.t_span, logger["e_a"][:, 2], marker='x')
        t_diff, e_v_diff = utils.get_signal_derivative(
            self.t_span, logger["e_v"], self.dt)
        axs[0, 2].plot(t_diff, e_v_diff[:, 0], marker='.')
        axs[1, 2].plot(t_diff, e_v_diff[:, 1], marker='.')
        axs[2, 2].plot(t_diff, e_v_diff[:, 2], marker='.')

        axs[0, 3].set_title("j error x")
        axs[1, 3].set_title("j error y")
        axs[2, 3].set_title("j error z")
        axs[0, 3].plot(self.t_span, logger["e_j"][:, 0], marker='x')
        axs[1, 3].plot(self.t_span, logger["e_j"][:, 1], marker='x')
        axs[2, 3].plot(self.t_span, logger["e_j"][:, 2], marker='x')
        t_diff, e_a_diff = utils.get_signal_derivative(
            self.t_span, logger["e_a"], self.dt)
        axs[0, 3].plot(t_diff, e_a_diff[:, 0], marker='.')
        axs[1, 3].plot(t_diff, e_a_diff[:, 1], marker='.')
        axs[2, 3].plot(t_diff, e_a_diff[:, 2], marker='.')

    def plot_pose_tracking_error(self, logger: np.ndarray):
        fig, axs = plt.subplots(3, 3, sharex=True)
        fig.suptitle('pose_tracking_error')
        axs[0, 0].plot(self.t_span, logger["e_r"][:, 0], marker='x')
        axs[1, 0].plot(self.t_span, logger["e_r"][:, 1], marker='x')
        axs[2, 0].plot(self.t_span, logger["e_r"][:, 2], marker='x')
        axs[0, 0].set_ylabel("e_r_x")
        axs[1, 0].set_ylabel("e_r_y")
        axs[2, 0].set_ylabel("e_r_z")        
        axs[0, 1].plot(self.t_span, logger["e_omega"][:, 0], marker='x')
        axs[1, 1].plot(self.t_span, logger["e_omega"][:, 1], marker='x')
        axs[2, 1].plot(self.t_span, logger["e_omega"][:, 2], marker='x')
        axs[0, 1].set_ylabel("e_omega_x")
        axs[1, 1].set_ylabel("e_omega_y")
        axs[2, 1].set_ylabel("e_omega_z")
        axs[0, 2].plot(self.t_span, logger["psi_r_rd"], marker='x')
        axs[0, 2].set_ylabel("psi_r_rd")

    def plot_desired_force(self, logger: np.ndarray):
        fig, axs = plt.subplots(3, 3, sharex=True)
        fig.suptitle('f_desired, f_desired_dot, f_desired_dot2')
        axs[0, 0].plot(self.t_span, logger["f_d"][:, 0], marker='x')
        axs[1, 0].plot(self.t_span, logger["f_d"][:, 1], marker='x')
        axs[2, 0].plot(self.t_span, logger["f_d"][:, 2], marker='x')
        axs[0, 0].set_ylabel("f_d_x")
        axs[1, 0].set_ylabel("f_d_y")
        axs[2, 0].set_ylabel("f_d_z")
        axs[0, 1].plot(self.t_span, logger["f_d_dot"][:, 0], marker='x')
        axs[1, 1].plot(self.t_span, logger["f_d_dot"][:, 1], marker='x')
        axs[2, 1].plot(self.t_span, logger["f_d_dot"][:, 2], marker='x')
        axs[0, 1].set_ylabel("f_d_dot_x")
        axs[1, 1].set_ylabel("f_d_dot_y")
        axs[2, 1].set_ylabel("f_d_dot_z")
        axs[0, 2].plot(self.t_span, logger["f_d_dot2"][:, 0], marker='x')
        axs[1, 2].plot(self.t_span, logger["f_d_dot2"][:, 1], marker='x')
        axs[2, 2].plot(self.t_span, logger["f_d_dot2"][:, 2], marker='x')
        axs[0, 2].set_ylabel("f_d_dot2_x")
        axs[1, 2].set_ylabel("f_d_dot2_y")
        axs[2, 2].set_ylabel("f_d_dot2_z")        

    def plot_control_input_force(self, logger: np.ndarray):
        fig, axs = plt.subplots(3, 2, sharex=True)
        fig.suptitle('force, force dot')
        axs[0, 0].plot(self.t_span, logger["f_ctrl_input"][:, 0], marker='x')
        axs[1, 0].plot(self.t_span, logger["f_ctrl_input"][:, 1], marker='x')
        axs[2, 0].plot(self.t_span, logger["f_ctrl_input"][:, 2], marker='x')
        axs[0, 0].set_ylabel("f_x")
        axs[1, 0].set_ylabel("f_y")
        axs[2, 0].set_ylabel("f_z")
        axs[0, 1].plot(self.t_span, logger["f_ctrl_input_dot"][:, 0], marker='x')
        axs[1, 1].plot(self.t_span, logger["f_ctrl_input_dot"][:, 1], marker='x')
        axs[2, 1].plot(self.t_span, logger["f_ctrl_input_dot"][:, 2], marker='x')
        axs[0, 1].set_ylabel("f_dot_x")
        axs[1, 1].set_ylabel("f_dot_y")
        axs[2, 1].set_ylabel("f_dot_z")        

    def plot_pose_desired(self, logger: np.ndarray):
        fig1, axs1 = plt.subplots(3, 9, sharex=True)
        fig1.suptitle('pose_desired, pose_desired_dot, pose_desired_dot2')
        axs1[0, 0].plot(self.t_span, logger["pose_desired"][:, 0, 0], marker='x', label="pose_desired[0, 0]")
        axs1[1, 0].plot(self.t_span, logger["pose_desired"][:, 1, 0], marker='x', label="pose_desired[1, 0]")
        axs1[2, 0].plot(self.t_span, logger["pose_desired"][:, 2, 0], marker='x', label="pose_desired[2, 0]")
        axs1[0, 1].plot(self.t_span, logger["pose_desired"][:, 0, 1], marker='x', label="pose_desired[0, 1]")
        axs1[1, 1].plot(self.t_span, logger["pose_desired"][:, 1, 1], marker='x', label="pose_desired[1, 1]")
        axs1[2, 1].plot(self.t_span, logger["pose_desired"][:, 2, 1], marker='x', label="pose_desired[2, 1]")
        axs1[0, 2].plot(self.t_span, logger["pose_desired"][:, 0, 2], marker='x', label="pose_desired[0, 2]")
        axs1[1, 2].plot(self.t_span, logger["pose_desired"][:, 1, 2], marker='x', label="pose_desired[1, 2]")
        axs1[2, 2].plot(self.t_span, logger["pose_desired"][:, 2, 2], marker='x', label="pose_desired[2, 2]")
        axs1[0, 0].plot(self.t_span, logger["pose"][:, 0, 0], label="pose[0, 0]")
        axs1[1, 0].plot(self.t_span, logger["pose"][:, 1, 0], label="pose[1, 0]")
        axs1[2, 0].plot(self.t_span, logger["pose"][:, 2, 0], label="pose[2, 0]")
        axs1[0, 1].plot(self.t_span, logger["pose"][:, 0, 1], label="pose[0, 1]")
        axs1[1, 1].plot(self.t_span, logger["pose"][:, 1, 1], label="pose[1, 1]")
        axs1[2, 1].plot(self.t_span, logger["pose"][:, 2, 1], label="pose[2, 1]")
        axs1[0, 2].plot(self.t_span, logger["pose"][:, 0, 2], label="pose[0, 2]")
        axs1[1, 2].plot(self.t_span, logger["pose"][:, 1, 2], label="pose[1, 2]")
        axs1[2, 2].plot(self.t_span, logger["pose"][:, 2, 2], label="pose[2, 2]")
        axs1[0, 0].legend()
        axs1[1, 0].legend()
        axs1[2, 0].legend()
        axs1[0, 1].legend()
        axs1[1, 1].legend()
        axs1[2, 1].legend()
        axs1[0, 2].legend()
        axs1[1, 2].legend()
        axs1[2, 2].legend()
        for i in range(3):
            for j in range(3):
                axs1[i, j].set_ylim(-1, 1)
        
        axs1[0, 3].plot(self.t_span, logger["pose_desired_dot"][:, 0, 0], marker='x', label="pose_desired_dot[0, 0]")
        axs1[1, 3].plot(self.t_span, logger["pose_desired_dot"][:, 1, 0], marker='x', label="pose_desired_dot[1, 0]")
        axs1[2, 3].plot(self.t_span, logger["pose_desired_dot"][:, 2, 0], marker='x', label="pose_desired_dot[2, 0]")
        axs1[0, 4].plot(self.t_span, logger["pose_desired_dot"][:, 0, 1], marker='x', label="pose_desired_dot[0, 1]")
        axs1[1, 4].plot(self.t_span, logger["pose_desired_dot"][:, 1, 1], marker='x', label="pose_desired_dot[1, 1]")
        axs1[2, 4].plot(self.t_span, logger["pose_desired_dot"][:, 2, 1], marker='x', label="pose_desired_dot[2, 1]")
        axs1[0, 5].plot(self.t_span, logger["pose_desired_dot"][:, 0, 2], marker='x', label="pose_desired_dot[0, 2]")
        axs1[1, 5].plot(self.t_span, logger["pose_desired_dot"][:, 1, 2], marker='x', label="pose_desired_dot[1, 2]")
        axs1[2, 5].plot(self.t_span, logger["pose_desired_dot"][:, 2, 2], marker='x', label="pose_desired_dot[2, 2]")
        axs1[0, 3].plot(self.t_span, logger["pose_dot"][:, 0, 0], label="pose_dot[0, 0]")
        axs1[1, 3].plot(self.t_span, logger["pose_dot"][:, 1, 0], label="pose_dot[1, 0]")
        axs1[2, 3].plot(self.t_span, logger["pose_dot"][:, 2, 0], label="pose_dot[2, 0]")
        axs1[0, 4].plot(self.t_span, logger["pose_dot"][:, 0, 1], label="pose_dot[0, 1]")
        axs1[1, 4].plot(self.t_span, logger["pose_dot"][:, 1, 1], label="pose_dot[1, 1]")
        axs1[2, 4].plot(self.t_span, logger["pose_dot"][:, 2, 1], label="pose_dot[2, 1]")
        axs1[0, 5].plot(self.t_span, logger["pose_dot"][:, 0, 2], label="pose_dot[0, 2]")
        axs1[1, 5].plot(self.t_span, logger["pose_dot"][:, 1, 2], label="pose_dot[1, 2]")
        axs1[2, 5].plot(self.t_span, logger["pose_dot"][:, 2, 2], label="pose_dot[2, 2]")
        axs1[0, 3].legend()
        axs1[1, 3].legend()
        axs1[2, 3].legend()
        axs1[0, 4].legend()
        axs1[1, 4].legend()
        axs1[2, 4].legend()
        axs1[0, 5].legend()
        axs1[1, 5].legend()
        axs1[2, 5].legend()

        axs1[0, 6].plot(self.t_span, logger["pose_desired_dot2"][:, 0, 0], marker='x', label="pose_desired_dot2[0, 0]")
        axs1[1, 6].plot(self.t_span, logger["pose_desired_dot2"][:, 1, 0], marker='x', label="pose_desired_dot2[1, 0]")
        axs1[2, 6].plot(self.t_span, logger["pose_desired_dot2"][:, 2, 0], marker='x', label="pose_desired_dot2[2, 0]")
        axs1[0, 7].plot(self.t_span, logger["pose_desired_dot2"][:, 0, 1], marker='x', label="pose_desired_dot2[0, 1]")
        axs1[1, 7].plot(self.t_span, logger["pose_desired_dot2"][:, 1, 1], marker='x', label="pose_desired_dot2[1, 1]")
        axs1[2, 7].plot(self.t_span, logger["pose_desired_dot2"][:, 2, 1], marker='x', label="pose_desired_dot2[2, 1]")
        axs1[0, 8].plot(self.t_span, logger["pose_desired_dot2"][:, 0, 2], marker='x', label="pose_desired_dot2[0, 2]")
        axs1[1, 8].plot(self.t_span, logger["pose_desired_dot2"][:, 1, 2], marker='x', label="pose_desired_dot2[1, 2]")
        axs1[2, 8].plot(self.t_span, logger["pose_desired_dot2"][:, 2, 2], marker='x', label="pose_desired_dot2[2, 2]")

    def _plot_optional(self, ax, logger: np.ndarray, key: str, col: int, **kwargs):
        """Plot logger[key][:, col] only if the signal was logged. Some disturbance
        models (e.g. Free, AirDrag) don't log f_propeller/f_body, so reading them
        unconditionally would raise KeyError and abort make_plots."""
        if key in logger and logger[key].size:
            ax.plot(self.t_span, logger[key][:, col], **kwargs)

    @staticmethod
    def _safe_norm(logger: np.ndarray, key: str):
        """3-axis norm of logger[key], or None if the signal was not logged."""
        if key in logger and logger[key].size:
            return np.linalg.norm(logger[key][:, 0:3], axis=1)
        return None

    def plot_disturbance_force(self, logger: np.ndarray):
        # Groundtruth for the 4 estimators is the raw sensed disturbance, always logged
        # by the controller. f_disturb (true applied) is optional and only present for
        # some disturbance models, so don't gate the plot on it.
        if "f_disturb_sensed_raw" not in logger or logger["f_disturb_sensed_raw"].size == 0:
            return
        fig, axs = plt.subplots(4, 2, sharex=True)
        fig.suptitle('disturbance')
        f_sensed_norm = self._safe_norm(logger, "f_disturb_sensed_raw")
        f_norm = self._safe_norm(logger, "f_disturb")
        f_est_norm = self._safe_norm(logger, "f_disturb_est")
        f_base_norm = self._safe_norm(logger, "f_disturb_est_base")
        f_bemt_norm = self._safe_norm(logger, "f_disturb_est_bemt")
        f_seq_norm = self._safe_norm(logger, "f_disturb_est_seq")
        torque_norm = self._safe_norm(logger, "torque_disturb")
        torque_est_norm = self._safe_norm(logger, "torque_disturb_est")
        torque_base_norm = self._safe_norm(logger, "torque_disturb_est_base")
        torque_bemt_norm = self._safe_norm(logger, "torque_disturb_est_bemt")

        self._plot_optional(axs[0, 0], logger, "f_disturb", 0, marker='.', markersize=9, linewidth=1.5, label='f_disturb')
        axs[0, 0].plot(self.t_span, logger["f_disturb_est"][:, 0], marker='.', markersize=7, linewidth=1, label='f_disturb_est')
        axs[0, 0].plot(self.t_span, logger["f_disturb_est_base"][:, 0], marker='.', markersize=5, linewidth=0.5, label='f_disturb_est_base')
        axs[0, 0].plot(self.t_span, logger["f_disturb_est_bemt"][:, 0], marker='.', markersize=5, linewidth=0.5, label='f_disturb_est_bemt')
        axs[0, 0].plot(self.t_span, logger["f_disturb_est_seq"][:, 0], marker='.', markersize=6, linewidth=1, label='f_disturb_est_seq')
        axs[0, 0].plot(self.t_span, logger["f_disturb_sensed_raw"][:, 0], marker='.', markersize=3, linewidth=0.2, alpha = 0.3, label='f_disturb_sensed_raw')
        self._plot_optional(axs[0, 0], logger, "f_propeller", 0, marker='.', markersize=5, linewidth=0.2, label='f_propeller')
        self._plot_optional(axs[0, 0], logger, "f_body", 0, marker='.', markersize=5, linewidth=0.1, label='f_body')
        axs[0, 0].set_ylabel("f_x")
        axs[0, 0].legend()
        
        self._plot_optional(axs[1, 0], logger, "f_disturb", 1, marker='.', markersize=9, linewidth=1.5, label='f_disturb')
        axs[1, 0].plot(self.t_span, logger["f_disturb_est"][:, 1], marker='.', markersize=7, linewidth=1, label='f_disturb_est')
        axs[1, 0].plot(self.t_span, logger["f_disturb_est_base"][:, 1], marker='.', markersize=5, linewidth=0.5, label='f_disturb_est_base')
        axs[1, 0].plot(self.t_span, logger["f_disturb_est_bemt"][:, 1], marker='.', markersize=5, linewidth=0.5, label='f_disturb_est_bemt')
        axs[1, 0].plot(self.t_span, logger["f_disturb_est_seq"][:, 1], marker='.', markersize=6, linewidth=1, label='f_disturb_est_seq')
        axs[1, 0].plot(self.t_span, logger["f_disturb_sensed_raw"][:, 1], marker='.', markersize=3, linewidth=0.2, alpha = 0.3, label='f_disturb_sensed_raw')
        self._plot_optional(axs[1, 0], logger, "f_propeller", 1, marker='.', markersize=5, linewidth=0.2, label='f_propeller')
        self._plot_optional(axs[1, 0], logger, "f_body", 1, marker='.', markersize=5, linewidth=0.1, label='f_body')
        axs[1, 0].set_ylabel("f_y")
        axs[1, 0].legend()
        
        self._plot_optional(axs[2, 0], logger, "f_disturb", 2, marker='.', markersize=9, linewidth=1.5, label='f_disturb')
        axs[2, 0].plot(self.t_span, logger["f_disturb_est"][:, 2], marker='.', markersize=7, linewidth=1, label='f_disturb_est')
        axs[2, 0].plot(self.t_span, logger["f_disturb_est_base"][:, 2], marker='.', markersize=5, linewidth=0.5, label='f_disturb_est_base')
        axs[2, 0].plot(self.t_span, logger["f_disturb_est_bemt"][:, 2], marker='.', markersize=5, linewidth=0.5, label='f_disturb_est_bemt')
        axs[2, 0].plot(self.t_span, logger["f_disturb_est_seq"][:, 2], marker='.', markersize=6, linewidth=1, label='f_disturb_est_seq')
        axs[2, 0].plot(self.t_span, logger["f_disturb_sensed_raw"][:, 2], marker='.', markersize=3, linewidth=0.2, alpha = 0.3, label='f_disturb_sensed_raw')
        self._plot_optional(axs[2, 0], logger, "f_propeller", 2, marker='.', markersize=5, linewidth=0.2, label='f_propeller')
        self._plot_optional(axs[2, 0], logger, "f_body", 2, marker='.', markersize=5, linewidth=0.1, label='f_body')
        axs[2, 0].set_ylabel("f_z")
        axs[2, 0].legend()
        
        for series, kw in (
            (f_norm,        dict(marker='.', markersize=9, linewidth=1.5, label='f_norm')),
            (f_sensed_norm, dict(marker='.', markersize=3, linewidth=0.2, alpha=0.3, label='f_sensed_norm')),
            (f_est_norm,    dict(marker='.', markersize=7, linewidth=1, label='f_est_norm')),
            (f_base_norm,   dict(marker='.', markersize=5, linewidth=0.5, label='f_base_norm')),
            (f_bemt_norm,   dict(marker='.', markersize=5, linewidth=0.5, label='f_bemt_norm')),
            (f_seq_norm,    dict(marker='.', markersize=6, linewidth=1, label='f_seq_norm')),
        ):
            if series is not None:
                axs[3, 0].plot(self.t_span, series, **kw)
        axs[3, 0].set_ylabel("f_norm")
        axs[3, 0].legend()

        for col, name in ((0, "torque_x"), (1, "torque_y"), (2, "torque_z")):
            self._plot_optional(axs[col, 1], logger, "torque_disturb", col, marker='.')
            self._plot_optional(axs[col, 1], logger, "torque_disturb_est", col, marker='.')
            self._plot_optional(axs[col, 1], logger, "torque_disturb_est_base", col, marker='.')
            self._plot_optional(axs[col, 1], logger, "torque_disturb_est_bemt", col, marker='.')
            axs[col, 1].set_ylabel(name)

        for series in (torque_norm, torque_est_norm, torque_base_norm, torque_bemt_norm):
            if series is not None:
                axs[3, 1].plot(self.t_span, series, marker='.')
        axs[3, 1].set_ylabel("torque_norm")

    def plot_rotor(self, logger: np.ndarray):
        fig, axs = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
        fig.suptitle('Rotor Force & Rotor Speed')

        # === Rotor Force Plot ===
        force_colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
        line_width_base = 1.5
        line_width_gap = 0.8
        force_line_width = [line_width_base + (4-i) * line_width_gap for i in range(4)]
        for i in range(4):
            axs[0].plot(
                self.t_span,
                logger["f_motor_desired"][:, i],
                label=f"Rotor {i} desired thrust",
                linestyle='--',
                linewidth=force_line_width[i],
                color=force_colors[i],
                zorder=3+i
            )
            axs[0].plot(
                self.t_span,
                logger[f"rotor_{i}_thrust"],
                label=f"Rotor {i} actual thrust",
                linestyle='-',
                linewidth=force_line_width[i],
                color=force_colors[i],
                zorder=3+i
            )
        axs[0].set_ylabel("Rotor Forces")
        axs[0].legend(loc='upper right')

        # === Rotor Speed Plot ===
        speed_colors = force_colors
        speed_line_width = force_line_width
        for i in range(4):
            axs[1].plot(
                self.t_span,
                logger[f"rotor_{i}_rotation_spd"],
                label=f"Rotor {i} Speed",
                color=speed_colors[i],
                linestyle='-',
                linewidth=speed_line_width[i],
                zorder=3*i
            )
            if f"rotor_{i}_rotation_spd_delayed" in logger and logger[f"rotor_{i}_rotation_spd_delayed"].size > 0:
                axs[1].plot(
                    self.t_span,
                    logger[f"rotor_{i}_rotation_spd_delayed"],
                    label=f"Rotor {i} Speed delayed",
                    color=speed_colors[i],
                    linestyle=':',
                    linewidth=speed_line_width[i],
                    zorder=3*i + 1
                )
            axs[1].plot(
                self.t_span,
                logger[f"rotor_speeds_desired"][:, i],
                label=f"Desired Rotor {i} Speed",
                color=speed_colors[i],
                linestyle='--',
                linewidth=speed_line_width[i],
                zorder=3*i + 2
            )
            if "rotor_speeds_desired_with_inflow" in logger and logger["rotor_speeds_desired_with_inflow"].size > 0:
                axs[1].plot(
                    self.t_span,
                    logger["rotor_speeds_desired_with_inflow"][:, i],
                    label=f"Desired Rotor {i} Speed (with inflow)",
                    color=speed_colors[i],
                    linestyle='-.',
                    linewidth=speed_line_width[i] * 0.6,
                    zorder=3*i + 3
                )
            if "rotor_speeds_desired_no_inflow" in logger and logger["rotor_speeds_desired_no_inflow"].size > 0:
                axs[1].plot(
                    self.t_span,
                    logger["rotor_speeds_desired_no_inflow"][:, i],
                    label=f"Desired Rotor {i} Speed (no inflow)",
                    color=speed_colors[i],
                    linestyle=':',
                    linewidth=speed_line_width[i] * 0.6,
                    zorder=3*i + 4
                )

        axs[1].set_ylabel("Rotor Speed [rad/s]")
        axs[1].legend(loc='upper right')

        # Optional: Grid and layout
        for ax in axs:
            ax.grid(True)
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    def plot_omega_desired(self, logger: np.ndarray):
        fig, axs = plt.subplots(3, 1, sharex=True)
        fig.suptitle('omega_desired vs omega')
        axs[0].plot(self.t_span, logger["omega_desired"][:, 0], marker='x')
        axs[0].plot(self.t_span, logger["omega"][:, 0], marker='.')
        axs[1].plot(self.t_span, logger["omega_desired"][:, 1], marker='x')
        axs[1].plot(self.t_span, logger["omega"][:, 1], marker='.')
        axs[2].plot(self.t_span, logger["omega_desired"][:, 2], marker='x')
        axs[2].plot(self.t_span, logger["omega"][:, 2], marker='.')
        axs[0].legend(['omega desired', 'omega'])

    def plot_3d_trace(self, logger: np.ndarray, t: float=None):
        if t is None:
            t = self.t_span[-1]
        idx = int(t/self.dt)
        idx = np.clip(idx, 0, len(self.t_span)-1)
        fig9, axs9 = plt.subplots(1, 1, sharex=True)
        axs9 = fig9.add_subplot(111, projection='3d')
        axs9.plot3D(logger["x_d"][:idx, 0],
                    logger["x_d"][:idx, 1],
                    logger["x_d"][:idx, 2], '.', c='blue', label='Points')
        axs9.plot3D(logger["position"][:idx, 0],
                    logger["position"][:idx, 1],
                    logger["position"][:idx, 2], 'green')
        b1b2, b3 = plot_utils.generate_drone_profile(
            logger["position"][idx, :], logger["pose"][idx, :, :])
        axs9.plot3D(b1b2[:, 0],
                    b1b2[:, 1],
                    b1b2[:, 2], 'red')
        axs9.plot3D(b3[:, 0],
                    b3[:, 1],
                    b3[:, 2], 'red')
        b1b2, b3 = plot_utils.generate_drone_profile(
             logger["position"][idx, :], logger["pose_desired"][idx, :, :])
        axs9.plot3D(b1b2[:, 0],
                    b1b2[:, 1],
                    b1b2[:, 2], 'orange')
        axs9.plot3D(b3[:, 0],
                    b3[:, 1],
                    b3[:, 2], 'orange')
        b1 = np.vstack((logger["x_d"][idx, :],
                        logger["x_d"][idx, :] + 0.5*logger["b_1d"][idx, :]))
        axs9.plot3D(b1[:, 0],
                    b1[:, 1],
                    b1[:, 2], 'purple')
        b1 = np.vstack(( logger["position"][idx, :],
                         logger["position"][idx, :] + 0.5*logger["b_1d"][idx, :]))
        axs9.plot3D(b1[:, 0],
                    b1[:, 1],
                    b1[:, 2], 'purple')
        axs9.set_title('3D Plot')
        axs9.set_xlabel('X')
        axs9.set_ylabel('Y')
        axs9.set_zlabel('Z')
        axs9.axis('equal')

    def plot_2d_xz_yz_trace(self, logger: np.ndarray, wall_x: float = 0.0, is_figure8=True):
        if "tip_position" not in logger or logger["tip_position"].size == 0 or "f_contact_normal" not in logger or logger["f_contact_normal"].size == 0:
            return

        plt.rcParams["font.family"] = "serif"
        plt.rcParams["font.serif"] = ["Times New Roman"]
        plt.rcParams["mathtext.fontset"] = "stix"

        rms_normal_force = np.sqrt(np.mean(logger["f_contact_normal"][:, 2]**2 + logger["f_contact_normal"][:, 1]**2 + logger["f_contact_normal"][:, 0]**2))
        print(f"RMS normal contact force: {rms_normal_force:.3f} N")

        fig = plt.figure(figsize=(10, 6))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0])

        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1], sharey=ax0)

        ax0.plot(logger["x_d"][:, 0], logger["x_d"][:, 2], 'b-')
        ax0.plot(logger["position"][:, 0], logger["position"][:, 2], 'g-')
        ax0.axvline(x=wall_x, color='k', linewidth=4.0)
        ax0.set_xlabel(r"$x$ [m]", fontsize=22)
        ax0.set_ylabel(r"$z$ [m]", fontsize=22)
        ax0.grid(True)

        ax1.plot(logger["x_d"][:, 1], logger["x_d"][:, 2], 'b-')
        ax1.plot(logger["position"][:, 1], logger["position"][:, 2], 'g-')
        ax1.set_xlabel(r"$y$ [m]", fontsize=22)
        ax1.grid(True)

        from matplotlib.collections import LineCollection
        import matplotlib.cm as cm

        tip_y = logger["tip_position"][:, 1]
        tip_z = logger["tip_position"][:, 2]

        f_normal = logger["f_contact_normal"]
        if f_normal.ndim == 1:
            f_mag = np.abs(f_normal)
        else:
            f_mag = np.linalg.norm(f_normal, axis=1)

        points = np.column_stack((tip_y, tip_z)).reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        norm = Normalize(vmin=np.min(f_mag), vmax=np.max(f_mag))
        lc = LineCollection(segments, cmap=cm.Reds, norm=norm)
        lc.set_array(f_mag)
        lc.set_linewidth(2.0)
        ax1.add_collection(lc)

        ax1.yaxis.set_ticks_position('left')
        ax1.yaxis.set_label_position('left')
        ax1.tick_params(labelright=False)

        ax0.set_ylim(-1.0, 0.4)
        ax1.set_ylim(-1.0, 0.4)
        ax0.set_aspect('equal', adjustable='box')
        ax1.set_aspect('equal', adjustable='box')

    def plot_contact_force(self, logger: np.ndarray):
        if "f_contact_normal" not in logger or logger["f_contact_normal"].size == 0:
            return
        f = logger["f_contact_normal"]
        f_mag = np.linalg.norm(f, axis=1)

        fig, axs = plt.subplots(4, 1, sharex=True, figsize=(10, 8))
        fig.suptitle('Contact Force (inertial frame)')

        labels = ['x', 'y', 'z']
        for i in range(3):
            axs[i].plot(self.t_span, f[:, i])
            axs[i].set_ylabel(rf"$f_{{{labels[i]}}}$ [N]")
            axs[i].grid(True)

        axs[3].plot(self.t_span, f_mag)
        axs[3].set_ylabel(r"$\|f\|$ [N]")
        axs[3].set_xlabel('time [s]')
        axs[3].grid(True)

    def plot_task_trajectory(self, logger: np.ndarray):
        fig10, axs10 = plt.subplots(1, 1, sharex=True)
        axs10 = fig10.add_subplot(111, projection='3d')
        axs10.plot3D(logger["x_d"][:, 0],
                     logger["x_d"][:, 1],
                     logger["x_d"][:, 2], '.', c='blue', label='Points')
        # Wall parameters (for paper result)
        wall_origin = np.array([-0.5, 0, 0])
        wall_norm = np.array([1, 0, 0])
        wall_length = 4.0
        wx, wy, wz = generate_wall_surface(wall_origin, wall_norm, wall_length)
        # Plot wall
        axs10.plot_surface(wx, wy, wz, color='orange', alpha=0.2)
        # Plot vertical edges of the wall
        # Extract vertical edge points from wall surface mesh
        corner_bottom_left  = [wx[0, 0], wy[0, 0], wz[0, 0]]
        corner_top_left     = [wx[-1, 0], wy[-1, 0], wz[-1, 0]]
        corner_bottom_right = [wx[0, -1], wy[0, -1], wz[0, -1]]
        corner_top_right    = [wx[-1, -1], wy[-1, -1], wz[-1, -1]]
        # Draw left vertical edge
        axs10.plot(
            [corner_bottom_left[0], corner_top_left[0]],
            [corner_bottom_left[1], corner_top_left[1]],
            [corner_bottom_left[2], corner_top_left[2]],
            color='black', linewidth=2
        )

        # Draw right vertical edge
        axs10.plot(
            [corner_bottom_right[0], corner_top_right[0]],
            [corner_bottom_right[1], corner_top_right[1]],
            [corner_bottom_right[2], corner_top_right[2]],
            color='black', linewidth=2
        )
        axs10.set_xlabel('X')
        axs10.set_ylabel('Y')
        axs10.set_zlabel('Z')
        axs10.axis('equal')

    def print_wind_at_time(self, logger: np.ndarray, t: float, lookup_table=None, is_ccw_blade=None):
        """Print per-rotor wind breakdown at the given time, all vectors in disk/body frame.

        Args:
            lookup_table: optional PropellerLookupTable.Reader — if provided, also prints v_i
            is_ccw_blade: list of 4 bools required when lookup_table is provided
        """
        idx = int(t / self.dt)
        idx = np.clip(idx, 0, len(self.t_span) - 1)
        actual_t = self.t_span[idx]
        r_disk = logger["shared_r_disk"][idx]
        print(f"t = {actual_t:.3f} s  (idx = {idx})")
        for i in range(4):
            key_sensed = f"rotor_{i}_sensed_wind_velocity"
            key_bg = f"rotor_{i}_local_wind_velocity"
            if key_sensed not in logger or key_bg not in logger:
                print(f"  Rotor {i}: wind data not logged")
                continue
            sensed  = r_disk.T @ logger[key_sensed][idx]
            bg      = r_disk.T @ logger[key_bg][idx]
            rotor_v = r_disk.T @ logger[f"rotor_{i}_velocity"][idx]
            def _fv(v):
                return f"[{v[0]:+.3f}, {v[1]:+.3f}, {v[2]:+.3f}] m/s"
            print(f"  Rotor {i}:")
            print(f"    sensed wind (disk):        {_fv(sensed)}")
            print(f"    background wind (body):    {_fv(bg)}")
            print(f"    rotor velocity (body):     {_fv(rotor_v)}")
            if lookup_table is not None and is_ccw_blade is not None:
                omega   = logger[f"rotor_{i}_rotation_spd"][idx]
                background_wind_inertial = logger[key_bg][idx]
                rotor_velocity_inertial = logger[f"rotor_{i}_velocity"][idx]
                _, v_i_inertial = lookup_table.get_rotor_forces(
                    background_wind_inertial, rotor_velocity_inertial, r_disk, omega, is_ccw_blade[i]
                )
                v_i_scalar = np.dot(r_disk[:, 2], -v_i_inertial)
                print(f"    v_i from lookup table:     {v_i_scalar:+.3f} m/s (downwash)")

    def print_rotor_forces_at_time(self, logger: np.ndarray, t: float, lookup_table, is_ccw_blade: list, bet_model=None):
        """Print per-rotor force comparison at the given time.

        Columns printed per rotor:
            rotational speed, measured force, lookup-table force (with/without background wind),
            and BET integrated force (if bet_model is provided).

        Args:
            lookup_table: PropellerLookupTable.Reader instance
            is_ccw_blade: list of 4 bools, one per rotor
            bet_model: optional SingleRotorBemtModel with fitted blade params
        """
        idx = int(t / self.dt)
        idx = np.clip(idx, 0, len(self.t_span) - 1)
        actual_t = self.t_span[idx]
        r_disk = logger["shared_r_disk"][idx]

        def _fmt(f_inertial):
            thrust = (r_disk.T @ f_inertial)[2]
            return (f"[{f_inertial[0]:+.3f}, {f_inertial[1]:+.3f}, {f_inertial[2]:+.3f}] N"
                    f"  thrust={thrust:+.3f}")

        print(f"t = {actual_t:.3f} s  (idx = {idx})")
        active_rotors_id = [0, 1, 2, 3]
        for i in active_rotors_id:
            omega    = logger[f"rotor_{i}_rotation_spd"][idx]
            v_fwd    = logger[f"rotor_{i}_velocity"][idx]
            u_free   = logger[f"rotor_{i}_local_wind_velocity"][idx]
            f_meas   = logger[f"rotor_{i}_f_rotor_inertial_frame"][idx]
            is_ccw   = is_ccw_blade[i]

            f_wind, _    = lookup_table.get_rotor_forces(u_free,        v_fwd, r_disk, omega, is_ccw)
            f_no_wind, _ = lookup_table.get_rotor_forces(np.zeros(3),   v_fwd, r_disk, omega, is_ccw)

            print(f"  Rotor {i} (ccw={is_ccw}, omega={omega:.1f} rad/s):")
            print(f"    measured:           {_fmt(f_meas)}")
            print(f"    table (with wind):  {_fmt(f_wind)}")
            print(f"    table (no wind):    {_fmt(f_no_wind)}")

            # Controller replication: omega the controller would command to hit the
            # desired motor thrust, with background wind (inflow model) vs assuming no
            # wind (no-inflow path zeros both u_free and v_forward, as in controller.py).
            thrust_desired = logger["f_motor_desired"][idx][i]
            omega_cmd_wind    = lookup_table.get_rotation_speed(u_free,      v_fwd,       r_disk, omega, thrust_desired)
            omega_cmd_no_wind = lookup_table.get_rotation_speed(np.zeros(3), np.zeros(3), r_disk, omega, thrust_desired)
            print(f"    cmd omega (thrust_des={thrust_desired:+.3f} N):  "
                  f"with wind={omega_cmd_wind:.1f}  no wind={omega_cmd_no_wind:.1f} rad/s")

            if bet_model is not None:
                key = f"rotor_{i}_sensed_wind_velocity"
                if key in logger:
                    u_sensed = logger[key][idx]
                    omega_signed = omega if is_ccw else -omega
                    f_bet_disk = bet_model.bet_instance.integrate_element_force(
                        u_sensed, 0.0, np.zeros(3), r_disk, omega_signed, is_ccw_blade=is_ccw
                    )
                    f_bet = r_disk @ f_bet_disk
                    print(f"    BET (sensed wind):  {_fmt(f_bet)}")

    def plot_pose_in_given_time(self, logger: np.ndarray, t: float):
        idx = int(t/self.dt)
        idx = np.clip(idx, 0, len(self.t_span)-1)
        fig9, axs9 = plt.subplots(1, 1, sharex=True)
        axs9 = fig9.add_subplot(111, projection='3d')
        b1b2, b3 = plot_utils.generate_drone_profile(
            np.zeros(3), logger["pose"][idx, :, :])
        axs9.plot3D(b1b2[:, 0],
                b1b2[:, 1],
                b1b2[:, 2], 'red', label='Pose')
        axs9.plot3D(b3[:, 0],
                b3[:, 1],
                b3[:, 2], 'red')
        b1b2, b3 = plot_utils.generate_drone_profile(
            np.zeros(3), logger["pose_desired"][idx, :, :])
        axs9.plot3D(b1b2[:, 0],
                b1b2[:, 1],
                b1b2[:, 2], 'orange', label='Pose Desired')
        axs9.plot3D(b3[:, 0],
                b3[:, 1],
                b3[:, 2], 'orange')
        axs9.set_title('3D Plot')
        axs9.set_xlabel('X')
        axs9.set_ylabel('Y')
        axs9.set_zlabel('Z')
        axs9.axis('equal')
        axs9.legend()
        
    def animate_pose(self, logger: np.ndarray):
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot3D(logger["x_d"][:, 0],
                    logger["x_d"][:, 1],
                    logger["x_d"][:, 2], '.', c='blue', label='Points')
        ax.plot3D(logger["position"][:, 0],
                    logger["position"][:, 1],
                    logger["position"][:, 2], 'green')     
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.axis('equal')           
        text = ax.text2D(0.02, 0.95, '', transform=ax.transAxes)   
        delta_frame = 100
        pos = logger["position"][::delta_frame, :]
        pose_desire = logger["pose_desired"][::delta_frame, :, :]
        pose = logger["pose"][::delta_frame, :, :]
        t = self.t_span[::delta_frame]
        ani = FuncAnimation(fig, lambda n: update_frame(ax, text, pos[n, :], pose_desire[n, :, :], pose[n, :, :], t[n]), frames=int(len(logger["pose_desired"])/delta_frame), interval=50, blit=True, repeat=False) 
        return ani

def position_rmse(logger: dict, start_fraction: float = 0.0) -> float:
    """RMS of the position-error norm |e_x| from start_fraction of the log to its end
    (e.g. 0.5 = second half, after the start-up transient)."""
    e_norm = np.linalg.norm(logger["e_x"], axis=1)
    return float(np.sqrt(np.mean(e_norm[int(len(e_norm)*start_fraction):]**2)))


def plot_tracking_comparison(loggers: dict, title: str = None):
    """Logged flights of the same reference side by side: one x-z panel per run (inertial frame, z up),
    reference vs actual trace. loggers = {label: output dict}, e.g. from
    sim_logger.Logger.load_full_log(path). Report the errors with position_rmse."""
    n = len(loggers)
    fig, axs = plt.subplots(1, n, figsize=(4.6*n, 3.6), sharex=True, sharey=True, squeeze=False)
    for ax, (label, logger) in zip(axs[0], loggers.items()):
        ax.plot(logger["x_d"][:, 0], logger["x_d"][:, 2], "k--", linewidth=2.0, label="reference")
        ax.plot(logger["position"][:, 0], logger["position"][:, 2], color="tab:red", linewidth=1.4, label="actual")
        ax.set_title(label, fontsize=11)
        ax.set_xlabel(r"$x$ [m]")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.4)
    axs[0, 0].set_ylabel(r"$z$ [m]")
    axs[0, 0].legend(fontsize=9, loc="upper right")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def update_frame(ax: plt.Axes, text, pos: np.ndarray, pose_ref: np.ndarray, pose_meas: np.ndarray, t: float):
    b1b2, b3 = plot_utils.generate_drone_profile(pos, pose_ref)
    ax.plot(b1b2[:, 0],
            b1b2[:, 1],
            b1b2[:, 2], 'orange')
    ax.plot(b3[:, 0],
            b3[:, 1],
            b3[:, 2], 'orange')
    b1b2, b3 = plot_utils.generate_drone_profile(pos, pose_meas)
    ax.plot(b1b2[:, 0],
            b1b2[:, 1],
            b1b2[:, 2], 'red')
    ax.plot(b3[:, 0],
            b3[:, 1],
            b3[:, 2], 'red')
    text.set_text(f'timestamp: {t}')
    return ax, text

def generate_wall_surface(origin, normal, length, resolution=2):
    """
    Generate a square wall centered at 'origin' with normal 'normal'.
    Returns X, Y, Z grids for surface plotting.
    """
    normal = normal / np.linalg.norm(normal)
    # Find two orthogonal in-plane vectors
    if np.allclose(normal, [1, 0, 0]):
        tangent1 = np.array([0, 1, 0])
    else:
        tangent1 = np.cross(normal, [1, 0, 0])
        tangent1 = tangent1 / np.linalg.norm(tangent1)
    tangent2 = np.cross(normal, tangent1)

    grid = np.linspace(-length/2, length/2, resolution)
    u, v = np.meshgrid(grid, grid)
    points = (origin[:, None, None] +
              tangent1[:, None, None] * u +
              tangent2[:, None, None] * v)
    return points[0], points[1], points[2]

