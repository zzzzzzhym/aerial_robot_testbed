import collections
import os

import numpy as np
import matplotlib.pyplot as plt
import torch

from learning import model
from learning import sequence_model
from learning import wiba_model

class UnitDisturbance:
    """disturbance in a single dimension
    According to the paper, "We found that the three components of the wind-effect force, 
    fx fy fz, are highly correlated and sharing common features, 
    so we use theta as the basis function for all the component. ", this class can be applied to fx fy fz. 
    Irrationally, we're also using it to estimate torque—even though torque isn't part of the network's training.
    """
    def __init__(self, num_of_kernels, dt: float, mean=0.0, scale=1.0) -> None:
        self.disturbance = 0
        self.a_hat = np.zeros([num_of_kernels, 1])   # estimated a matrix
        self.p_cov = np.eye(num_of_kernels)     # covariance matrix, p_cov.shape = dim_of_a_hat*dim_of_a_hat
        self.lambda_reg = np.eye(num_of_kernels)*0.01
        self.dt = dt
        self.r = np.eye(1)*20  # measurement noise, r.shape = (measured disturbance dimension)^2
        self.q = np.eye(num_of_kernels)    # process noise, q.shape = p_cov.shape   
        self.scale = scale # normalization factor for the model labels, (raw - mean)*scale = normalized
        self.mean = mean # normalization factor for the model labels, (raw - mean)*scale = normalized
        if self.scale < 1e-6:
            raise ValueError("scale should be larger than 1e-6")

    @staticmethod
    def update_adaptation(a_hat: np.ndarray, 
                            p: np.ndarray, 
                            phi_vec: np.ndarray, 
                            y_vec: float, 
                            s_vec: float, 
                            r: np.ndarray, 
                            q: np.ndarray, 
                            lambda_val: np.ndarray, 
                            dt: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Updates the linear parameter estimate (a_hat) and the covariance matrix (P)
        based on the composite adaptation law.

        Args:
            a_hat (numpy.ndarray): 1D. Current estimate of the linear parameter vector.
            p (numpy.ndarray): 2D. Current covariance matrix for the parameter estimate.
            phi (numpy.ndarray): 1D. Learned basis function representing the aerodynamic effect.
            y (float): Measured aerodynamic residual force.
            s (float): Composite tracking error, defined as s = dot(q) - dot(q_r).
            r (numpy.ndarray): 2D. Positive definite gain matrix for prediction error weighting.
            q (numpy.ndarray): 2D. Positive definite gain matrix for covariance update.
            lambda_val (np.ndarray): 2D. Damping gain for regularization.
            dt (float): Time step size for discretization.

        Returns:
            tuple:
                a_hat_new (numpy.ndarray): Updated linear parameter estimate.
                P_new (numpy.ndarray): Updated covariance matrix.

        Notes:
            - The method implements Equations 8 and 9 from the composite adaptation law.
            - Equation 8 updates the parameter estimate (a_hat) based on the prediction error,
            tracking error (s), and a regularization term.
            - Equation 9 updates the covariance matrix (P), accounting for process noise (Q)
            and measurement noise (R).
        """        
        # Equation 8 - Update for a_hat
        phi = np.atleast_2d(phi_vec)    # treat this as C matrix in y = Cx + D, do not need to transpose
        s = np.atleast_2d(s_vec).T
        y = np.atleast_2d(y_vec).T
        prediction_error = phi @ a_hat - y

        # The continuous time version has a stability issue:
        # a_hat_dot = -lambda_val @ a_hat - p @ phi.T @ np.linalg.inv(r) @ prediction_error + p @ phi.T @ s
        # a_hat_new = a_hat + a_hat_dot * dt  # source of instability

        # # Equation 9 - Update for P
        # p_dot = -2 * lambda_val * p + q - p @ phi.T @ np.linalg.inv(r) @ phi @ p
        # p_new = p + p_dot * dt  # source of instability

        # use discrete Kalman filter to update a_hat and p
        s_covaraince = phi @ p @ phi.T + r  # Innovation covariance (the covariance of prediction_error, not the tracking error)
        k = p @ phi.T @ np.linalg.inv(s_covaraince)

        # Update a_hat
        prediction_error = y - phi @ a_hat
        a_hat_new = a_hat - lambda_val @ a_hat * dt + k @ prediction_error + p @ phi.T @ s * dt

        # Update p (Joseph form for stability)
        i_p = np.eye(p.shape[0])    # identity matrix of the same size as p
        p_new = (i_p - k @ phi) @ p @ (i_p - k @ phi).T + k @ r @ k.T + q * dt  # add Q over dt

        return a_hat_new, p_new     

    def step_estimator(self, kernel: np.ndarray, measured_disturbance: np.ndarray, tracking_error: np.ndarray) -> None:
        """
        Updates the disturbance estimator with the given kernel, measured disturbance, and tracking error.

        Args:
            kernel (np.ndarray): Kernel output.
            measured_disturbance (np.ndarray): The measured aerodynamic residual force.
            tracking_error (np.ndarray): The composite tracking error, defined as s = dot(q) - dot(q_r).
        """
        self.a_hat, self.p_cov = self.update_adaptation(self.a_hat, self.p_cov, kernel, self.normalize(measured_disturbance), tracking_error, self.r, self.q, self.lambda_reg, self.dt)
        self.disturbance = self.get_disturbance(kernel)

    def get_disturbance(self, kernel: np.ndarray):
        disturbance = np.atleast_2d(kernel)@self.a_hat*(1/self.scale) + self.mean
        disturbance = self.denormalize(np.atleast_2d(kernel)@self.a_hat)
        return disturbance[0, 0]
    
    def normalize(self, original: np.ndarray) -> np.ndarray:
        """normalize the disturbance"""
        return (original - self.mean) * self.scale
    
    def denormalize(self, normalized: np.ndarray) -> np.ndarray:
        """denormalize the output to get disturbance"""
        return normalized / self.scale + self.mean

TORQUE_LABEL = "torque_disturb_sensed_raw"


def assemble_input(io_input: dict, field_values: dict) -> np.ndarray:
    """Concatenate the requested dims of each input field, in the trained field order."""
    cols = []
    for name, dims in io_input.items():
        val = np.atleast_1d(np.asarray(field_values[name], dtype=float)).reshape(-1)
        cols.append(val if dims is None else val[list(dims)])
    return np.concatenate(cols)


class DisturbanceEstimator:
    """DAIML: phi-net kernel + per-axis adaptive coefficients a_hat (composite adaptation).

    Torque (body frame), depending on the trained models:
      - v1, force + torque on ONE phi (model trained with torque_disturb_sensed_raw in its labels):
        the torque axes use the same kernel and the phi's torque label normalization;
      - v2, torque_model_name given: a separate torque phi (its own inputs, e.g. omega_dot_body) gives
        the torque kernel;
      - force-only model and no torque model: the torque axes reuse the force kernel (unnormalized).
    Inputs are assembled by field name from the schema saved with each model.
    """
    def __init__(self, model_name: str, dt: float, torque_model_name: str = None) -> None:
        self.phi, h = model.load_daiml_model(model_name)
        self.phi.eval()
        self.io_fields = model.load_daiml_io_fields(model_name)
        self.num_of_kernals = self.phi.dim_of_output
        self.dof_of_disturbance = 6
        self.dt = dt
        mean, scale = self.phi.output_mean.numpy(), self.phi.output_scale.numpy()
        self.f_x = UnitDisturbance(self.num_of_kernals, self.dt, mean[0], scale[0])
        self.f_y = UnitDisturbance(self.num_of_kernals, self.dt, mean[1], scale[1])
        self.f_z = UnitDisturbance(self.num_of_kernals, self.dt, mean[2], scale[2])
        self.phi_torque, self.io_fields_torque = None, None
        if TORQUE_LABEL in self.io_fields["label"]:           # v1: shared phi
            num_torque_kernels, tq_mean, tq_scale = self.num_of_kernals, mean[3:6], scale[3:6]
        elif torque_model_name is not None:                  # v2: separate torque phi
            self.phi_torque, _ = model.load_daiml_model(torque_model_name)
            self.phi_torque.eval()
            self.io_fields_torque = model.load_daiml_io_fields(torque_model_name)
            num_torque_kernels = self.phi_torque.dim_of_output
            tq_mean, tq_scale = self.phi_torque.output_mean.numpy(), self.phi_torque.output_scale.numpy()
        else:                                                # force-only phi reused for torque
            num_torque_kernels, tq_mean, tq_scale = self.num_of_kernals, np.zeros(3), np.ones(3)
        self.tq_x = UnitDisturbance(num_torque_kernels, self.dt, tq_mean[0], tq_scale[0])
        self.tq_y = UnitDisturbance(num_torque_kernels, self.dt, tq_mean[1], tq_scale[1])
        self.tq_z = UnitDisturbance(num_torque_kernels, self.dt, tq_mean[2], tq_scale[2])
        self.kernel_torque = None

    @staticmethod
    def field_values(position, v, q, omega, f, tq, rotor_spd, omega_dot=None) -> dict:
        """Controller signals by training field name (f is the body thrust magnitude, f_ctrl_input[2])."""
        values = {"position": position, "q": q, "v": v, "sensed_omega": omega,
                  "f_ctrl_input": np.array([0.0, 0.0, float(np.asarray(f).reshape(-1)[-1])]),
                  "torque_ctrl_input": tq,
                  "omega_dot_body": np.zeros(3) if omega_dot is None else omega_dot}
        for i in range(len(rotor_spd)):
            values[f"rotor_{i}_rotation_spd"] = rotor_spd[i]
        return values

    @staticmethod
    def _kernel(phi, io_fields, values) -> np.ndarray:
        with torch.no_grad():
            return phi(torch.from_numpy(assemble_input(io_fields["input"], values))).numpy()

    def update_kernel(self, position: np.ndarray, v: np.ndarray, q: np.ndarray, omega: np.ndarray, f: np.ndarray, tq: np.ndarray, rotor_spd: np.ndarray, omega_dot: np.ndarray = None) -> np.ndarray:
        values = self.field_values(position, v, q, omega, f, tq, rotor_spd, omega_dot)
        if self.phi_torque is not None:
            self.kernel_torque = self._kernel(self.phi_torque, self.io_fields_torque, values)
        return self._kernel(self.phi, self.io_fields, values)

    def step_disturbance(self, position: np.array, v: np.ndarray, q: np.ndarray, omega: np.ndarray, f: np.ndarray, tq: np.ndarray, rotor_spd: np.ndarray, measured_disturbance: np.ndarray, tracking_error: np.ndarray, omega_dot: np.ndarray = None) -> None:
        self.kernel = self.update_kernel(position, v, q, omega, f, tq, rotor_spd, omega_dot)
        kernel_torque = self.kernel if self.phi_torque is None else self.kernel_torque
        self.f_x.step_estimator(self.kernel, measured_disturbance[0], tracking_error[0])
        self.f_y.step_estimator(self.kernel, measured_disturbance[1], tracking_error[1])
        self.f_z.step_estimator(self.kernel, measured_disturbance[2], tracking_error[2])
        self.tq_x.step_estimator(kernel_torque, measured_disturbance[3], tracking_error[3])
        self.tq_y.step_estimator(kernel_torque, measured_disturbance[4], tracking_error[4])
        self.tq_z.step_estimator(kernel_torque, measured_disturbance[5], tracking_error[5])

    def get_disturbance_force(self) -> np.ndarray:
        return np.array([self.f_x.disturbance, self.f_y.disturbance, self.f_z.disturbance])
    
    def get_disturbance_torque(self) -> np.ndarray:
        return np.array([self.tq_x.disturbance, self.tq_y.disturbance, self.tq_z.disturbance])


class BemtFittedDisturbanceEstimatorV0(DisturbanceEstimator):
    def __init__(self, model_name: str, dt: float) -> None:
        self.nn = model.load_daiml_model(model_name)
        self.nn.eval()
        self.num_of_kernals = 2
        self.dof_of_disturbance = 6
        self.dt = dt
        self.f_x = UnitDisturbance(self.num_of_kernals, self.dt, self.nn.output_mean[0].numpy(), self.nn.output_scale[0].numpy())
        self.f_y = UnitDisturbance(self.num_of_kernals, self.dt, self.nn.output_mean[1].numpy(), self.nn.output_scale[1].numpy())
        self.f_z = UnitDisturbance(self.num_of_kernals, self.dt, self.nn.output_mean[2].numpy(), self.nn.output_scale[2].numpy())
        self.tq_x = UnitDisturbance(self.num_of_kernals, self.dt)
        self.tq_y = UnitDisturbance(self.num_of_kernals, self.dt)
        self.tq_z = UnitDisturbance(self.num_of_kernals, self.dt)

    def update_kernel(
        self,
        v: np.ndarray,
        q: np.ndarray,
        omega: np.ndarray,
        rotor_0_local_wind_velocity: np.ndarray,
        rotor_1_local_wind_velocity: np.ndarray,
        rotor_2_local_wind_velocity: np.ndarray,
        rotor_3_local_wind_velocity: np.ndarray,
        rotor_spd: np.ndarray
    ) -> np.ndarray:
        nn_input = np.hstack([
            q,
            v,
            omega,
            rotor_0_local_wind_velocity,
            rotor_1_local_wind_velocity,
            rotor_2_local_wind_velocity,
            rotor_3_local_wind_velocity,
            rotor_spd
        ])
        with torch.no_grad():
            kernel = self.nn(torch.from_numpy(nn_input))
        return np.hstack([kernel.numpy(), 1.0])  # add bias term to capture any unmodeled disturbance
    

# make another baseline disturbance estimator that don't take in the kernel
class BaselineDisturbanceEstimator:
    """Baseline disturbance estimator: equivalent to using a kernel of 1, the a_hat will be the disturbance.
    This is equivalent to Neural-Fly constant example in the paper. This is a pure adaptive disturbance estimator that takes control error as estimation input and assumes disturbance is constant.
    """
    def __init__(self, dt: float) -> None:
        self.dof_of_disturbance = 6
        self.dt = dt
        # equivalent to using a kernel of 1, the a_hat will be the disturbance
        self.f_x = UnitDisturbance(1, self.dt)
        self.f_y = UnitDisturbance(1, self.dt)
        self.f_z = UnitDisturbance(1, self.dt)
        self.tq_x = UnitDisturbance(1, self.dt)
        self.tq_y = UnitDisturbance(1, self.dt)
        self.tq_z = UnitDisturbance(1, self.dt)

    def step_disturbance(self, measured_disturbance: np.ndarray, tracking_error: np.ndarray) -> None:
        self.f_x.step_estimator(np.array([[1]]), measured_disturbance[0], tracking_error[0])
        self.f_y.step_estimator(np.array([[1]]), measured_disturbance[1], tracking_error[1])
        self.f_z.step_estimator(np.array([[1]]), measured_disturbance[2], tracking_error[2])
        self.tq_x.step_estimator(np.array([[1]]), measured_disturbance[3], tracking_error[3])
        self.tq_y.step_estimator(np.array([[1]]), measured_disturbance[4], tracking_error[4])
        self.tq_z.step_estimator(np.array([[1]]), measured_disturbance[5], tracking_error[5])

    def get_disturbance_force(self) -> np.ndarray:
        return np.array([self.f_x.disturbance, self.f_y.disturbance, self.f_z.disturbance])
    
    def get_disturbance_torque(self) -> np.ndarray:
        return np.array([self.tq_x.disturbance, self.tq_y.disturbance, self.tq_z.disturbance])

    
class BemtFittedDisturbanceEstimatorV1(BaselineDisturbanceEstimator):
    def __init__(self, model_name: str, dt: float) -> None:
        self.nn = model.load_simple_model(model_name)   # TODO: make abstract factory to select the right model factory
        self.nn.eval()
        self.dof_of_disturbance = 6
        self.dt = dt
        self.f_x = UnitDisturbance(1, self.dt)
        self.f_y = UnitDisturbance(1, self.dt)
        self.f_z = UnitDisturbance(1, self.dt)
        self.tq_x = UnitDisturbance(1, self.dt)
        self.tq_y = UnitDisturbance(1, self.dt)
        self.tq_z = UnitDisturbance(1, self.dt)

        # tune down measurement noise to suppress noising simplenet output
        self.f_x.r = self.f_x.r*0.1
        self.f_y.r = self.f_y.r*0.1
        self.f_z.r = self.f_z.r*0.1
        self.tq_x.r = self.tq_x.r*0.1
        self.tq_y.r = self.tq_y.r*0.1
        self.tq_z.r = self.tq_z.r*0.1
        self.predicted_disturbance = np.zeros(3)

    def predict_disturbance(
        self,
        v: np.ndarray,
        q: np.ndarray,
        omega: np.ndarray,
        rotor_0_local_wind_velocity: np.ndarray,
        rotor_1_local_wind_velocity: np.ndarray,
        rotor_2_local_wind_velocity: np.ndarray,
        rotor_3_local_wind_velocity: np.ndarray,
        rotor_spd: np.ndarray,
        bemt_predicted_force: np.ndarray,
        bemt_predicted_torque: np.ndarray
    ) -> np.ndarray:
        nn_input = np.hstack([
            q,
            v,
            omega,
            rotor_0_local_wind_velocity,
            rotor_1_local_wind_velocity,
            rotor_2_local_wind_velocity,
            rotor_3_local_wind_velocity,
            rotor_spd
        ])
        with torch.no_grad():
            prediction = self.nn(torch.from_numpy(nn_input))
        return np.hstack([prediction.numpy() + bemt_predicted_force, bemt_predicted_torque])

    def step_disturbance(
        self,
        v: np.ndarray,
        q: np.ndarray,
        omega: np.ndarray,
        rotor_0_local_wind_velocity: np.ndarray,
        rotor_1_local_wind_velocity: np.ndarray,
        rotor_2_local_wind_velocity: np.ndarray,
        rotor_3_local_wind_velocity: np.ndarray,
        rotor_spd: np.ndarray,
        measured_disturbance: np.ndarray,
        tracking_error: np.ndarray,
        bemt_predicted_force: np.ndarray,
        bemt_predicted_torque: np.ndarray
    ) -> None:
        self.predicted_disturbance = self.predict_disturbance(
            v,
            q,
            omega,
            rotor_0_local_wind_velocity,
            rotor_1_local_wind_velocity,
            rotor_2_local_wind_velocity,
            rotor_3_local_wind_velocity,
            rotor_spd,
            bemt_predicted_force,
            bemt_predicted_torque
        )
        self.f_x.step_estimator(np.array([[1]]), measured_disturbance[0] - self.predicted_disturbance[0], tracking_error[0])
        self.f_y.step_estimator(np.array([[1]]), measured_disturbance[1] - self.predicted_disturbance[1], tracking_error[1])
        self.f_z.step_estimator(np.array([[1]]), measured_disturbance[2] - self.predicted_disturbance[2], tracking_error[2])
        self.tq_x.step_estimator(np.array([[1]]), measured_disturbance[3] - self.predicted_disturbance[3], tracking_error[3])
        self.tq_y.step_estimator(np.array([[1]]), measured_disturbance[4] - self.predicted_disturbance[4], tracking_error[4])
        self.tq_z.step_estimator(np.array([[1]]), measured_disturbance[5] - self.predicted_disturbance[5], tracking_error[5])

    def get_disturbance_force(self) -> np.ndarray:
        return np.array([self.f_x.disturbance, self.f_y.disturbance, self.f_z.disturbance]) + self.predicted_disturbance[0:3]
    
    def get_disturbance_torque(self) -> np.ndarray:
        return np.array([self.tq_x.disturbance, self.tq_y.disturbance, self.tq_z.disturbance]) + self.predicted_disturbance[3:6]

class SequenceNetDisturbanceEstimator(BaselineDisturbanceEstimator):
    """Windowed sequence-model disturbance estimator WITH an adaptive residual observer,
    mirroring BemtFittedDisturbanceEstimatorV1. Two stages:

      1. prediction: the sequence net (GRU / TCN / ResMLP) predicts a feed-forward disturbance
         FORCE from a rolling window of the last `window` RAW input frames (in the trained field
         order read from the saved io map, normalization baked into the inference model).
      2. adaptation: a per-axis adaptive filter (UnitDisturbance, kernel = 1) fits the leftover
         residual (measured - predicted). Reported disturbance = net prediction + residual.

    A net trained on force only predicts zero torque, so the adaptive torque filters estimate the full
    torque residual; a net trained with the torque label predicts it and the filters fit the torque
    residual like the force one. step_disturbance takes a dict {field_name: value} covering
    the model's input fields, plus measured_disturbance and tracking_error.
    """
    def __init__(self, model_name: str, dt: float) -> None:
        super().__init__(dt)   # sets up the 6 UnitDisturbance(1, dt) adaptive residual filters
        self.infer, self.window, io_fields = sequence_model.load_sequence_inference_model(model_name)
        self.input_fields = io_fields["input"]          # ordered {field_name: [dims] or None}
        self.buffer = collections.deque(maxlen=self.window)
        self.predicted_disturbance = np.zeros(6)

        # tune down measurement noise to trust the sensed disturbance more
        self.f_x.r = self.f_x.r*0.1
        self.f_y.r = self.f_y.r*0.1
        self.f_z.r = self.f_z.r*0.1
        self.tq_x.r = self.tq_x.r*0.1
        self.tq_y.r = self.tq_y.r*0.1
        self.tq_z.r = self.tq_z.r*0.1

    def _assemble_frame(self, field_values: dict) -> np.ndarray:
        """Concatenate the requested dims of each input field, in the trained field order."""
        cols = []
        for name, dims in self.input_fields.items():
            val = np.atleast_1d(np.asarray(field_values[name], dtype=float)).reshape(-1)
            cols.append(val if dims is None else val[list(dims)])
        return np.concatenate(cols)

    def predict_disturbance(self, field_values: dict) -> np.ndarray:
        """Feed-forward net prediction [f_x, f_y, f_z, tq_x, tq_y, tq_z]; the torque is 0 unless the
        net was trained with the torque label (6 outputs)."""
        frame = self._assemble_frame(field_values)
        if len(self.buffer) == 0:
            for _ in range(self.window):     # left-pad at startup so we can predict from t=0
                self.buffer.append(frame)
        else:
            self.buffer.append(frame)
        window_arr = np.stack(self.buffer, axis=0)       # [window, feat_dim], raw (un-normalized)
        with torch.no_grad():
            predicted = self.infer(torch.from_numpy(window_arr)).numpy().reshape(-1)
        return predicted if len(predicted) == 6 else np.hstack([predicted[:3], np.zeros(3)])

    def step_disturbance(self, field_values: dict, measured_disturbance: np.ndarray,
                         tracking_error: np.ndarray) -> None:
        self.predicted_disturbance = self.predict_disturbance(field_values)
        self.f_x.step_estimator(np.array([[1]]), measured_disturbance[0] - self.predicted_disturbance[0], tracking_error[0])
        self.f_y.step_estimator(np.array([[1]]), measured_disturbance[1] - self.predicted_disturbance[1], tracking_error[1])
        self.f_z.step_estimator(np.array([[1]]), measured_disturbance[2] - self.predicted_disturbance[2], tracking_error[2])
        self.tq_x.step_estimator(np.array([[1]]), measured_disturbance[3] - self.predicted_disturbance[3], tracking_error[3])
        self.tq_y.step_estimator(np.array([[1]]), measured_disturbance[4] - self.predicted_disturbance[4], tracking_error[4])
        self.tq_z.step_estimator(np.array([[1]]), measured_disturbance[5] - self.predicted_disturbance[5], tracking_error[5])

    def get_disturbance_force(self) -> np.ndarray:
        return np.array([self.f_x.disturbance, self.f_y.disturbance, self.f_z.disturbance]) + self.predicted_disturbance[0:3]

    def get_disturbance_torque(self) -> np.ndarray:
        return np.array([self.tq_x.disturbance, self.tq_y.disturbance, self.tq_z.disturbance]) + self.predicted_disturbance[3:6]


class WIBADisturbanceEstimator(BaselineDisturbanceEstimator):
    """WIBA (Wind-magnitude-Invariant Bilinear Adaptation) disturbance estimator: phi/a split with online RLS.

    Delegates to learning.wiba_model.WIBAEstimator: a wind-magnitude-FREE phi basis (WIBANet, so the
    deployed net never extrapolates on an out-of-domain wind) times coefficients `a` that are
    recovered ON-THE-FLY by recursive least squares from the measured disturbance -- the adaptation IS
    the estimator (no separate residual observer, unlike the sequence net).

    Torque (body frame), depending on the trained models:
      - v1, model trained with force + torque labels: one shared phi gives both;
      - v2, torque_model_name given: a separate torque-only WIBA basis (its own inputs) gives torque;
      - force-only model and no torque model: torque on the force basis, coefficients from a zero
        prior, fitted online by the same RLS (sharing P, so the force estimate is unchanged).

    step_disturbance takes a dict {field_name: value} covering the basis feature fields
    (q, v, sensed_omega, and per-rotor rotation_spd / sensed_wind_velocity / local_wind_velocity /
    velocity -- see wiba_model.basis_frame_from_fields; plus the torque basis' extra fields, e.g.
    omega_dot_body and torque_ctrl_input_prev), plus measured_disturbance (force + torque) and
    tracking_error (unused: the RLS adapts on the measured disturbance only). lam_ff is the RLS
    forgetting factor (lower = faster adaptation to a novel wind).
    """
    def __init__(self, model_name: str, dt: float, torque_model_name: str = None,
                 lam_ff: float = 0.98, p0: float = 10.0) -> None:
        super().__init__(dt)
        self.estimator = wiba_model.WIBAEstimator(self._ckpt_path(model_name), lam_ff=lam_ff, p0=p0,
                                                  add_torque_on_basis=torque_model_name is None)
        self.torque_estimator = None
        if torque_model_name is not None:
            self.torque_estimator = wiba_model.WIBAEstimator(self._ckpt_path(torque_model_name),
                                                             lam_ff=lam_ff, p0=p0)
        self.predicted_disturbance = np.zeros(6)

    @staticmethod
    def _ckpt_path(model_name: str) -> str:
        return os.path.join(os.path.dirname(wiba_model.__file__), "model", model_name + ".pth")

    def predict_disturbance(self, field_values: dict) -> np.ndarray:
        """Causal prediction from the current RLS coefficients: [f_x, f_y, f_z, tq_x, tq_y, tq_z]."""
        self.estimator.predict(field_values)
        torque_source = self.estimator
        if self.torque_estimator is not None:
            self.torque_estimator.predict(field_values)
            torque_source = self.torque_estimator
        return np.hstack([self.estimator.get_disturbance_force(), torque_source.get_disturbance_torque()])

    def step_disturbance(self, field_values: dict, measured_disturbance: np.ndarray,
                         tracking_error: np.ndarray) -> None:
        # predict with the current coefficients, then RLS-adapt them on the measured force and torque
        self.predicted_disturbance = self.predict_disturbance(field_values)
        force, torque = measured_disturbance[0:3], measured_disturbance[3:6]
        self.estimator.adapt(self.estimator.measurement_for_labels(force, torque))
        if self.torque_estimator is not None:
            self.torque_estimator.adapt(self.torque_estimator.measurement_for_labels(force, torque))

    def get_disturbance_force(self) -> np.ndarray:
        return self.predicted_disturbance[0:3]

    def get_disturbance_torque(self) -> np.ndarray:
        return self.predicted_disturbance[3:6]


if __name__ == "__main__":
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    s = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    v = np.array([0.0, 0.0, 0.0])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    f = np.array([1.0, 1.0, 1.0, 1.0])
    f_x = []
    f_y = []
    f_z = []
    tq_x = []
    tq_y = []
    tq_z = []
    t = np.arange(0, 10, 0.01)
    # dist = DisturbanceEstimator("test", 0.01)
    # for _ in t:
    #     dist.step_disturbance(v, q, f, y, s)
    #     f_x.append(dist.f_x.disturbance)
    #     f_y.append(dist.f_y.disturbance)
    #     f_z.append(dist.f_z.disturbance)
    #     tq_x.append(dist.tq_x.disturbance)
    #     tq_y.append(dist.tq_y.disturbance)
    #     tq_z.append(dist.tq_z.disturbance)
    dist = BaselineDisturbanceEstimator(0.01)
    for _ in t:
        dist.step_disturbance(y, s)
        f_x.append(dist.f_x.disturbance)
        f_y.append(dist.f_y.disturbance)
        f_z.append(dist.f_z.disturbance)
        tq_x.append(dist.tq_x.disturbance)
        tq_y.append(dist.tq_y.disturbance)
        tq_z.append(dist.tq_z.disturbance)

    fig, axs = plt.subplots(6,1,sharex=True)
    axs[0].plot(t, f_x)
    axs[1].plot(t, f_y)
    axs[2].plot(t, f_z)
    axs[3].plot(t, tq_x)
    axs[4].plot(t, tq_y)
    axs[5].plot(t, tq_z)
    plt.show()
    

