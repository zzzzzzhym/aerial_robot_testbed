import collections

import numpy as np
import matplotlib.pyplot as plt
import torch

import common_utils.file_manager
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


WHITENING_EIG_FLOOR = 1e-9     # basis directions with E[phi phi^T] eigenvalue below this * mean eigenvalue are null


def basis_whitening(phi_rows: np.ndarray, eig_floor: float = WHITENING_EIG_FLOOR) -> tuple[np.ndarray, np.ndarray]:
    """Whitening W (K x K) of a basis from its rows phi_t (N x K) on the training data: W M W^T = I_r for the second
    moment M = E[phi phi^T] = U Lambda U^T of rank r, i.e. W = Lambda^-1/2 U^T on the r directions with eigenvalue above
    eig_floor * mean eigenvalue and zero rows for the null directions (no basis signal on the training data, so no gain).
    Returns (W, eigenvalues of M)."""
    phi_rows = np.asarray(phi_rows, float)
    lam, U = np.linalg.eigh(phi_rows.T @ phi_rows / len(phi_rows))
    keep = lam > eig_floor * lam.mean()
    W = np.zeros_like(U)
    W[keep] = (U[:, keep] / np.sqrt(lam[keep])).T
    return W, lam


def whitening_path(model_name: str) -> str:
    """learning/model/<model_name>_whitening.npz (written by learning/basis_whitening.py)."""
    return common_utils.file_manager.find_path_to_folder(["learning", "model", model_name + "_whitening.npz"])


class AdaptiveBasisDisturbanceEstimator:
    """Basis x adaptive coefficients, per axis: d_j = phi_j(x)^T a_j for j = f_x, f_y, f_z, tq_x, tq_y, tq_z.

    phi is supplied by the subclass (DAIML phi-net, WIBA basis, or the constant 1 of the baseline); the coefficients a_j
    are adapted online by UnitDisturbance, the composite adaptation law of Neural-Fly (Kalman form with process noise q,
    measurement noise r, damping lambda, and the tracking-error term P phi s dt), on the label normalized as
    (d - mean_j) * scale_j. Every subclass therefore runs the SAME observer; only the basis differs.

    Output-space observer (use_output_space_observer): with the default per-coefficient P0 = Q = I, what acts on the
    estimate d = phi^T a (prior variance phi^T P phi, tracking-error gain phi^T P phi / scale) grows with |phi|^2, the
    basis dimension and the basis correlations, all arbitrary products of training, so two bases run with different
    adaptive gains. The output-space observer whitens the basis on its training data (phi_w = W phi,
    E_train[phi_w phi_w^T] = I_r) and sets P0 = (p_out / r) I, Q = (q_out / r) I, so E_train[phi_w^T P0 phi_w] = p_out
    and E_train[phi_w^T Q phi_w] = q_out for every basis. The observer law, R, lambda and the label normalization are
    unchanged, and phi^T a is the same function class (a linear change of basis). The realized gain is recorded every
    step in realized_gain.
    """
    AXES = ("f_x", "f_y", "f_z", "tq_x", "tq_y", "tq_z")
    whitening_force = None          # W of the force basis (output-space observer); None: per-coefficient observer
    whitening_torque = None

    def __init__(self, dt: float, num_force_kernels: int, num_torque_kernels: int,
                 mean=np.zeros(6), scale=np.ones(6)) -> None:
        self.dof_of_disturbance = 6
        self.dt = dt
        mean, scale = np.asarray(mean, float).reshape(6), np.asarray(scale, float).reshape(6)
        for j, name in enumerate(self.AXES):
            n = num_force_kernels if j < 3 else num_torque_kernels
            setattr(self, name, UnitDisturbance(n, self.dt, mean[j], scale[j]))

    @property
    def axes(self) -> list:
        return [getattr(self, name) for name in self.AXES]

    def set_output_space_observer(self, whitening_force: np.ndarray, p_out: float, q_out: float,
                                  whitening_torque: np.ndarray = None) -> None:
        """Whiten the basis with W (from basis_whitening on the training data) and set P0 = (p_out / r) I and
        Q = (q_out / r) I on every axis (r: number of non-null whitened directions). whitening_torque: W of a separate
        torque basis; by default the torque axes use whitening_force (shared basis)."""
        whitening_torque = whitening_force if whitening_torque is None else whitening_torque
        for j, unit in enumerate(self.axes):
            W = np.asarray(whitening_force if j < 3 else whitening_torque, float)
            if W.shape != (unit.a_hat.shape[0],) * 2:
                raise ValueError(f"{self.AXES[j]}: whitening {W.shape} does not match {unit.a_hat.shape[0]} coefficients")
            r = int(np.sum(np.any(W != 0, axis=1)))
            unit.p_cov, unit.q = np.eye(len(W)) * (p_out / r), np.eye(len(W)) * (q_out / r)
        self.whitening_force, self.whitening_torque = np.asarray(whitening_force, float), np.asarray(whitening_torque, float)
        self.realized_gain = []

    def use_output_space_observer(self, p_out: float, q_out: float = None) -> None:
        """set_output_space_observer with the whitening saved for this model (learning/model/<model>_whitening.npz,
        learning/basis_whitening.py); q_out defaults to p_out."""
        z = np.load(whitening_path(self.model_name))
        self.set_output_space_observer(z["W"], p_out, p_out if q_out is None else q_out,
                                       z["W_torque"] if "W_torque" in z.files else None)

    def step_axes(self, kernel_force: np.ndarray, kernel_torque: np.ndarray, measured_disturbance: np.ndarray,
                  tracking_error: np.ndarray) -> None:
        """One adaptation step of all six axes (update with this tick's measurement, then report). With the
        output-space observer the kernels are whitened first and the f_x gain before the update is appended to
        realized_gain: (g, Kalman fraction g / (g + r), tracking-error gain g / scale [N per (m/s) s]),
        g = phi_w^T P phi_w."""
        if self.whitening_force is not None:
            kernel_force = np.atleast_2d(kernel_force) @ self.whitening_force.T
            kernel_torque = np.atleast_2d(kernel_torque) @ self.whitening_torque.T
            g = float(kernel_force @ self.f_x.p_cov @ kernel_force.T)
            self.realized_gain.append((g, g / (g + float(self.f_x.r[0, 0])), g / self.f_x.scale))
        for j, unit in enumerate(self.axes):
            unit.step_estimator(kernel_force if j < 3 else kernel_torque, measured_disturbance[j], tracking_error[j])

    def get_disturbance_force(self) -> np.ndarray:
        return np.array([self.f_x.disturbance, self.f_y.disturbance, self.f_z.disturbance])

    def get_disturbance_torque(self) -> np.ndarray:
        return np.array([self.tq_x.disturbance, self.tq_y.disturbance, self.tq_z.disturbance])


class DaimlDisturbanceEstimator(AdaptiveBasisDisturbanceEstimator):
    """DAIML: phi-net kernel + per-axis adaptive coefficients a_hat (composite adaptation).

    Torque (body frame), depending on the trained models:
      - v1, force + torque on ONE phi (model trained with torque_disturb_sensed_raw in its labels):
        the torque axes use the same kernel and the phi's torque label normalization;
      - v2, torque_model_name given: a separate torque phi (same inputs as the force phi) gives
        the torque kernel;
      - force-only model and no torque model: the torque axes reuse the force kernel (unnormalized).
    Inputs are assembled by field name from the schema saved with each model.
    """
    def __init__(self, model_name: str, dt: float, torque_model_name: str = None) -> None:
        self.model_name = model_name
        self.phi, h = model.load_daiml_model(model_name)
        self.phi.eval()
        self.io_fields = model.load_daiml_io_fields(model_name)
        self.num_of_kernals = self.phi.dim_of_output
        mean, scale = self.phi.output_mean.numpy(), self.phi.output_scale.numpy()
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
        super().__init__(dt, self.num_of_kernals, num_torque_kernels,
                         np.hstack([mean[0:3], tq_mean]), np.hstack([scale[0:3], tq_scale]))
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
        self.step_axes(self.kernel, kernel_torque, measured_disturbance, tracking_error)


# make another baseline disturbance estimator that don't take in the kernel
class BaselineDisturbanceEstimator(AdaptiveBasisDisturbanceEstimator):
    """Baseline disturbance estimator: equivalent to using a kernel of 1, the a_hat will be the disturbance.
    This is equivalent to Neural-Fly constant example in the paper. This is a pure adaptive disturbance estimator that takes control error as estimation input and assumes disturbance is constant.
    """
    def __init__(self, dt: float, mean=np.zeros(6), scale=np.ones(6)) -> None:
        # equivalent to using a kernel of 1, the a_hat will be the disturbance. mean, scale: label normalization
        # (raw - mean) * scale, e.g. a learned model's, so the observer (R, P0, Q in label units) is the same as that model's
        super().__init__(dt, 1, 1, mean, scale)

    def step_disturbance(self, measured_disturbance: np.ndarray, tracking_error: np.ndarray) -> None:
        self.step_axes(np.array([[1]]), np.array([[1]]), measured_disturbance, tracking_error)

    def use_output_space_observer(self, p_out: float, q_out: float = None) -> None:
        """The constant basis phi = 1 is already white on any data (E[phi^2] = 1, W = [[1]]): P0 = p_out, Q = q_out."""
        self.set_output_space_observer(np.eye(1), p_out, p_out if q_out is None else q_out)

    
class SimpleNetDisturbanceEstimator(BaselineDisturbanceEstimator):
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
    mirroring SimpleNetDisturbanceEstimator. Two stages:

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


class WIBADisturbanceEstimator(AdaptiveBasisDisturbanceEstimator):
    """WIBA (Wind-magnitude-Invariant Bilinear Adaptation) disturbance estimator.
    Basis: learning.wiba_model.WIBAEstimator's phi_tilde = [phi; 1], a wind-magnitude-FREE basis over a window of
    body-frame features (WIBANet, so the deployed net never extrapolates on an out-of-domain wind speed).

    law selects how the coefficients are adapted:
      - "daiml" (default): DAIML's observer, unchanged (AdaptiveBasisDisturbanceEstimator: per-axis UnitDisturbance,
        a(0) = 0, composite term with the tracking error, update then report). Only the basis differs from DAIML.
        Labels are normalized as (d - label_mean) * (1 / label_std) of the checkpoint's training labels; pass
        label_mean / label_scale (6 values each, scale multiplies) to use another normalization, e.g. DAIML's.
      - "wiba": WIBAEstimator's own online fit on physical units, from the prior a0: RLS with forgetting factor lam_ff
        and P0 = p0 I, or with noise = {"force": (q, r), "torque": (q, r)} its Kalman form (one covariance per label
        group). Reports the prediction of the previous coefficients, then adapts; ignores the tracking error.
        lam_ff, p0 and noise apply to this law only.
    Torque (body frame), depending on the trained models:
      - v1, model trained with force + torque labels: one shared basis gives both;
      - v2, torque_model_name given: a separate torque-only WIBA basis (same features) gives torque;
      - force-only model and no torque model: torque on the force basis (law "daiml": unnormalized, like DAIML;
        law "wiba": coefficients from a zero prior, fitted online, sharing P so the force estimate is unchanged).
    step_disturbance takes a dict {field_name: value} covering the basis feature fields (see
    wiba_model.basis_frame_from_fields), measured_disturbance (force + torque) and tracking_error.
    """
    LAWS = ("daiml", "wiba")

    def __init__(self, model_name: str, dt: float, torque_model_name: str = None, law: str = "daiml",
                 lam_ff: float = 0.98, p0: float = 10.0, noise: dict = None,
                 label_mean=None, label_scale=None) -> None:
        if law not in self.LAWS:
            raise ValueError(f"law must be one of {self.LAWS}, got {law!r}")
        self.law = law
        self.model_name = model_name
        self.estimator = wiba_model.WIBAEstimator(self._ckpt_path(model_name), lam_ff=lam_ff, p0=p0,
                                                  add_torque_on_basis=torque_model_name is None and law == "wiba",
                                                  noise=self._noise_for(noise, model_name, torque_model_name))
        self.torque_estimator = None
        if torque_model_name is not None:
            self.torque_estimator = wiba_model.WIBAEstimator(self._ckpt_path(torque_model_name),
                                                             lam_ff=lam_ff, p0=p0,
                                                             noise=None if noise is None else {"torque": noise["torque"]})
        k_force = self.estimator.K + 1
        k_torque = k_force if self.torque_estimator is None else self.torque_estimator.K + 1
        mean, scale = self._normalization()
        super().__init__(dt, k_force, k_torque,
                         mean if label_mean is None else label_mean, scale if label_scale is None else label_scale)
        self.predicted_disturbance = np.zeros(6)

    def _normalization(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-axis (mean, scale) from the checkpoints' training labels; torque without a torque basis: (0, 1)."""
        mean, scale = np.zeros(6), np.ones(6)
        for est in (self.estimator, self.torque_estimator):
            if est is None:
                continue
            for name, sl in est.slices.items():
                if name == "torque" and est is self.estimator and self.torque_estimator is not None:
                    continue
                axes = slice(0, 3) if name == "force" else slice(3, 6)
                mean[axes] = est.label_mean[sl]
                scale[axes] = 1.0 / est.label_std[sl]
        return mean, scale

    def set_output_space_observer(self, *args, **kwargs) -> None:
        if self.law != "daiml":
            raise ValueError('the output-space observer applies to law "daiml" (the shared observer) only')
        super().set_output_space_observer(*args, **kwargs)

    @staticmethod
    def _noise_for(noise, model_name, torque_model_name):
        """Kalman noise {"force": (q, r), "torque": (q, r)} restricted to the main estimator's labels."""
        if noise is None:
            return None
        if torque_model_name is not None:
            pkg_labels = torch.load(WIBADisturbanceEstimator._ckpt_path(model_name), map_location="cpu").get("labels", ["force"])
            return {k: noise[k] for k in pkg_labels}
        return dict(noise)

    @staticmethod
    def _ckpt_path(model_name: str) -> str:
        return common_utils.file_manager.find_path_to_folder(["learning", "model", model_name + ".pth"])

    def predict_disturbance(self, field_values: dict) -> np.ndarray:
        """law "wiba": causal prediction from the current coefficients: [f_x, f_y, f_z, tq_x, tq_y, tq_z]."""
        self.estimator.predict(field_values)
        torque_source = self.estimator
        if self.torque_estimator is not None:
            self.torque_estimator.predict(field_values)
            torque_source = self.torque_estimator
        return np.hstack([self.estimator.get_disturbance_force(), torque_source.get_disturbance_torque()])

    def step_disturbance(self, field_values: dict, measured_disturbance: np.ndarray,
                         tracking_error: np.ndarray) -> None:
        if self.law == "daiml":
            kernel = np.atleast_2d(self.estimator.basis(field_values))
            kernel_torque = kernel if self.torque_estimator is None else \
                np.atleast_2d(self.torque_estimator.basis(field_values))
            self.step_axes(kernel, kernel_torque, measured_disturbance, tracking_error)
            self.predicted_disturbance = np.hstack([super().get_disturbance_force(), super().get_disturbance_torque()])
            return
        # law "wiba": predict with the current coefficients, then adapt them on the measured force and torque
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
    # dist = DaimlDisturbanceEstimator("test", 0.01)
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
    

