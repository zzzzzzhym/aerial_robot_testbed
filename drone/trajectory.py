import numpy as np
import matplotlib.pyplot as plt     # test only

from trajectory_generation import flight_map
import simulation.plot_utils as plot_utils

from drone import parameters as params


class TrajectoryReference:
    """Base class for trajectory reference generation. Derived classes should implement step_reference_state method.
    """
    def __init__(self) -> None:
        self.init_x = np.array([0.0, 0.0, 0.0])
        self.init_v = np.array([0.0, 0.0, 0.0])
        self.init_omega = np.array([0.0, 0.0, 0.0])
        self.init_pose = np.eye(3)        
        self.x_d = np.array([0.0, 0.0, 0.0])    # x_d
        self.v_d = np.array([0.0, 0.0, 0.0])    # x_d_dot
        self.x_d_dot2 = np.array([0.0, 0.0, 0.0])    # x_d_dot2
        self.x_d_dot3 = np.array([0.0, 0.0, 0.0])    # x_d_dot3
        self.x_d_dot4 = np.array([0.0, 0.0, 0.0])    # x_d_dot4
        self.b_1d = np.array([1.0, 0.0, 0.0])
        self.b_1d_dot = np.array([0.0, 0.0, 0.0])
        self.b_1d_dot2 = np.array([0.0, 0.0, 0.0])

    def set_init_state(self) -> None:
        """Initial condition of the reference state"""
        pass

    def step_reference_state(self) -> None:
        raise NotImplementedError("Method needed for trajectory")

    def get_log_data(self) -> dict:
        return {
            "x_d":      self.x_d.copy(),
            "v_d":      self.v_d.copy(),
            "x_d_dot2": self.x_d_dot2.copy(),
            "x_d_dot3": self.x_d_dot3.copy(),
            "b_1d":     self.b_1d.copy(),
        }

class RandomWaypoints(TrajectoryReference):
    """Generates a trajectory with random waypoints. This class calls trajectory_generation package as a tool. 

    Args:
        num_of_segments (int): Number of segments in the trajectory.
        is_2d (bool, optional): If True, the trajectory will be constrained to 2D. Defaults to False.
    """
    def __init__(self, num_of_segments, is_2d=False, is_random=False) -> None:
        super().__init__()  # Initialize parent class parameters
        self.is_2d = is_2d
        self.trajectory: flight_map.FlightMap = flight_map.construct_map_with_subtrajs(is_random=is_random, num_of_subtrajs=num_of_segments, subtraj_id=[0,1,2,3,4])
        
    def step_reference_state(self, t) -> None:
        self.x_d, self.v_d, self.x_d_dot2, self.x_d_dot3, self.x_d_dot4 = self.trajectory.read_data_by_time(t)   
        if self.is_2d:
            for state in (self.x_d, self.v_d, self.x_d_dot2, self.x_d_dot3, self.x_d_dot4):
                state[0] = 0.0  # set coordinate x to 0

class RandomWaypointsInConstrainedSpace(TrajectoryReference):
    """constrains the trajectory to certain limits.  

    Args:
        num_of_segments (int): Number of segments in the trajectory.
    """
    def __init__(self, num_of_segments, is_random=False) -> None:
        super().__init__()  # Initialize parent class parameters
        x_lim = 0.5
        y_lim = 8.0
        self.trajectory: flight_map.FlightMap = flight_map.construct_map_with_subtrajs(
            is_random=is_random,
            num_of_subtrajs=num_of_segments,
            subtraj_id=list(range(200)),
            x_limit=x_lim,
            y_limit=y_lim
        )
        x = []
        for t in np.arange(0, self.trajectory.total_time, 0.2):
            x_d, v_d, x_d_dot2, x_d_dot3, x_d_dot4 = self.trajectory.read_data_by_time(t)
            x.append(x_d[0])
        self.x_min = min(x)
        self.init_x = np.array([-self.x_min, 0.0, 0.0])
        
    def step_reference_state(self, t) -> None:
        self.x_d, self.v_d, self.x_d_dot2, self.x_d_dot3, self.x_d_dot4 = self.trajectory.read_data_by_time(t)   
        self.x_d[0] = self.x_d[0] - self.x_min

class Figure8(TrajectoryReference):
    def __init__(self, num_of_loops) -> None:
        super().__init__()  # Initialize parent class parameters
        self.trajectory: flight_map.FlightMap = flight_map.construct_map_with_specific_subtrajs(
            ["figure_8.pkl"]*num_of_loops
        )
        x = []
        for t in np.arange(0, self.trajectory.total_time, 0.2):
            x_d, v_d, x_d_dot2, x_d_dot3, x_d_dot4 = self.trajectory.read_data_by_time(t)
            x.append(x_d[0])
        self.x_min = min(x)
        self.init_x = np.array([-self.x_min, 0.0, 0.0])    

    def step_reference_state(self, t) -> None:
        self.x_d, self.v_d, self.x_d_dot2, self.x_d_dot3, self.x_d_dot4 = self.trajectory.read_data_by_time(t)   
        self.x_d[0] = self.x_d[0] - self.x_min

        # debug use: flip the trajectory to test old FRD setup
        self.x_d[2] = -self.x_d[2]
        self.v_d[2] = -self.v_d[2]
        self.x_d_dot2[2] = -self.x_d_dot2[2]
        self.x_d_dot3[2] = -self.x_d_dot3[2]
        self.x_d_dot4[2] = -self.x_d_dot4[2]

class NeuralFlyFigure8(TrajectoryReference):
    """Neural-Fly wind-tunnel figure-8 (O'Connell et al. 2022, official repo), vertical x-z plane:
        x_d(t) = [a + a*sin(w t), 0, b*sin(2 w t)],  a = 1.25 m, b = 0.75 m, w = 1 rad/s (lap = 2*pi s)
    Shifted by a in x so the path stays in x in [0, 2a] (clear of a wall at negative x); x_offset moves it further.
    Paper protocol: 1 warm-up lap + 6 recorded laps. init_x / init_v match the reference at t = 0.
    """
    def __init__(self, a: float = 1.25, b: float = 0.75, omega: float = 1.0, x_offset: float = 0.0) -> None:
        super().__init__()
        self.a = a
        self.b = b
        self.omega = omega
        self.x_offset = x_offset
        self.lap_period = 2*np.pi/omega
        self.n_warmup_laps = 1
        self.n_eval_laps = 6
        self.set_init_state()

    def set_init_state(self) -> None:
        self.step_reference_state(0.0)
        self.init_x = self.x_d.copy()
        self.init_v = self.v_d.copy()
        self.init_omega = np.array([0.0, 0.0, 0.0])
        self.init_pose = np.eye(3)

    def get_total_time(self) -> float:
        """Duration of the paper protocol (warm-up + recorded laps)."""
        return (self.n_warmup_laps + self.n_eval_laps)*self.lap_period

    def get_eval_start_time(self) -> float:
        return self.n_warmup_laps*self.lap_period

    def step_reference_state(self, t) -> None:
        a, b, w = self.a, self.b, self.omega
        s1, c1 = np.sin(w*t), np.cos(w*t)
        s2, c2 = np.sin(2*w*t), np.cos(2*w*t)
        # k-th derivatives of a*sin(w t) (x) and b*sin(2w t) (z)
        x_terms = [a*s1, a*w*c1, -a*w**2*s1, -a*w**3*c1, a*w**4*s1]
        z_terms = [b*s2, 2*b*w*c2, -4*b*w**2*s2, -8*b*w**3*c2, 16*b*w**4*s2]
        out = [np.array([x, 0.0, z]) for x, z in zip(x_terms, z_terms)]
        out[0][0] += a + self.x_offset
        self.x_d, self.v_d, self.x_d_dot2, self.x_d_dot3, self.x_d_dot4 = out


class SurgingFigure8(NeuralFlyFigure8):
    """The Neural-Fly figure-8 path flown with a surging speed: the path phase theta(t) replaces w t,
        x_d(t) = [a + a*sin(theta), 0, b*sin(2 theta)],   theta(t) = w t + (beta / n) * sin(n w t)
    so the phase rate theta' = w (1 + beta cos(n w t)) swings between (1 - beta) w and (1 + beta) w, n times per lap.
    With n = 4 the drone surges through the crossing and the loop ends and brakes hard before each top / bottom of the
    path (where the vertical acceleration of the figure-8 is largest), i.e. sudden accelerations and decelerations
    instead of the near-constant pace. The lap period stays 2 pi / w (theta gains 2 pi per lap). beta = 0 is
    NeuralFlyFigure8. beta = 0.4, n = 4, w = 1: speed 0.52-2.73 m/s (constant pace: 0.84-1.95), tangential
    acceleration up to 4.7 m/s^2 (2.0), vertical acceleration within +-4.4 m/s^2 (+-3.0).
    """
    def __init__(self, a: float = 1.25, b: float = 0.75, omega: float = 1.0, x_offset: float = 0.0,
                 beta: float = 0.4, n_surges: int = 4) -> None:
        self.beta, self.n_surges = beta, n_surges
        super().__init__(a, b, omega, x_offset)

    def phase(self, t) -> list:
        """theta and its first four time derivatives."""
        w, beta, n = self.omega, self.beta, self.n_surges
        s, c = np.sin(n*w*t), np.cos(n*w*t)
        return [w*t + beta/n*s, w*(1 + beta*c), -beta*n*w**2*s, -beta*n**2*w**3*c, beta*n**3*w**4*s]

    def step_reference_state(self, t) -> None:
        a, b = self.a, self.b
        th, d1, d2, d3, d4 = self.phase(t)
        s1, c1 = np.sin(th), np.cos(th)
        s2, c2 = np.sin(2*th), np.cos(2*th)
        # theta-derivatives (orders 0-4) of the path [a sin(theta), 0, b sin(2 theta)]
        g = [np.array([x, 0.0, z]) for x, z in zip([a*s1, a*c1, -a*s1, -a*c1, a*s1],
                                                   [b*s2, 2*b*c2, -4*b*s2, -8*b*c2, 16*b*s2])]
        # time derivatives of g(theta(t)) (Faa di Bruno)
        self.x_d = g[0] + np.array([a + self.x_offset, 0.0, 0.0])
        self.v_d = g[1]*d1
        self.x_d_dot2 = g[2]*d1**2 + g[1]*d2
        self.x_d_dot3 = g[3]*d1**3 + 3*g[2]*d1*d2 + g[1]*d3
        self.x_d_dot4 = g[4]*d1**4 + 6*g[3]*d1**2*d2 + g[2]*(3*d2**2 + 4*d1*d3) + g[1]*d4


class WallPushAndSlide(TrajectoryReference):
    """Wall-contact task for an end effector (a rod along body -x, tip tip_offset_x ahead of the centre) and a wall
    plane at x = wall_x with its normal +x toward the drone:
      hover     t < t_approach: at the standoff (tip `standoff` from the wall), yaw 0 so the rod points at the wall
      approach  t_approach .. t_touch = t_approach + approach_duration: cosine profile to touch_gap short of the wall
      push      t >= t_touch: desired normal contact force f_contact_d, ramped linearly 0 -> force over force_ramp
                (the force controller closes the last touch_gap at a damped speed)
      slide     t >= t_slide: along the wall, z_d = z0 - slide_amplitude (1 - cos(2 pi (t - t_slide) / slide_period))
    f_contact_d > 0 asks the controller to regulate the force along contact_normal instead of the position (hybrid
    force / position control, drone.controller.DroneController.contact_force_feedback); the x reference then stays at
    the touching position.
    """
    def __init__(self, wall_x: float = -0.5, tip_offset_x: float = 0.5, standoff: float = 0.4, t_approach: float = 3.0,
                 approach_duration: float = 2.0, force: float = 5.0, force_ramp: float = 1.0, t_slide: float = 6.5,
                 slide_amplitude: float = 0.3, slide_period: float = 4.0, z0: float = 0.0,
                 touch_gap: float = 0.03) -> None:
        super().__init__()
        self.wall_x, self.tip_offset_x, self.standoff = wall_x, tip_offset_x, standoff
        self.t_approach, self.approach_duration, self.t_touch = t_approach, approach_duration, t_approach + approach_duration
        self.force, self.force_ramp = force, force_ramp
        self.t_slide, self.slide_amplitude, self.slide_period, self.z0 = t_slide, slide_amplitude, slide_period, z0
        self.x_touch = wall_x + tip_offset_x + touch_gap      # end of the approach (centre x), touch_gap short of the wall
        self.contact_normal = np.array([1.0, 0.0, 0.0])
        self.f_contact_d = 0.0
        self.set_init_state()

    def set_init_state(self) -> None:
        self.step_reference_state(0.0)
        self.init_x, self.init_v = self.x_d.copy(), self.v_d.copy()
        self.init_omega, self.init_pose = np.zeros(3), np.eye(3)

    def step_reference_state(self, t) -> None:
        x = [self.x_touch + self.standoff, 0.0, 0.0, 0.0, 0.0]          # x and its 4 time derivatives
        if t >= self.t_touch:
            x = [self.x_touch, 0.0, 0.0, 0.0, 0.0]
        elif t > self.t_approach:     # x = x_touch + standoff (1 + cos(pi tau)) / 2, tau = (t - t_approach) / T
            k = np.pi/self.approach_duration
            p = k*(t - self.t_approach)
            h = self.standoff/2
            x = [self.x_touch + h*(1 + np.cos(p)), -h*k*np.sin(p), -h*k**2*np.cos(p), h*k**3*np.sin(p),
                 h*k**4*np.cos(p)]
        z = [self.z0, 0.0, 0.0, 0.0, 0.0]
        if t > self.t_slide:          # z = z0 - A (1 - cos(w tau))
            w = 2*np.pi/self.slide_period
            p, A = w*(t - self.t_slide), self.slide_amplitude
            z = [self.z0 - A*(1 - np.cos(p)), -A*w*np.sin(p), -A*w**2*np.cos(p), A*w**3*np.sin(p), A*w**4*np.cos(p)]
        self.x_d, self.v_d, self.x_d_dot2, self.x_d_dot3, self.x_d_dot4 = [np.array([xi, 0.0, zi]) for xi, zi in zip(x, z)]
        self.f_contact_d = 0.0 if t < self.t_touch else self.force*min(1.0, (t - self.t_touch)/self.force_ramp)

    def get_log_data(self) -> dict:
        out = super().get_log_data()
        out["f_contact_d"] = self.f_contact_d
        return out


class SpiralAndSpin(TrajectoryReference):
    def step_reference_state(self, t) -> None:
        self.x_d = np.array([0.4*t,
                             0.4*np.sin(np.pi*t),
                             0.6*np.cos(np.pi*t)])
        self.v_d = np.array([0.4,
                             0.4*np.pi*np.cos(np.pi*t),
                             -0.6*np.pi*np.sin(np.pi*t)])
        self.x_d_dot2 = np.array([0.0,
                             -0.4*(np.pi**2)*np.sin(np.pi*t),
                             -0.6*(np.pi**2)*np.cos(np.pi*t)])
        self.x_d_dot3 = np.array([0.0,
                             -0.4*(np.pi**3)*np.cos(np.pi*t),
                             0.6*(np.pi**3)*np.sin(np.pi*t)])
        self.x_d_dot4 = np.array([0.0,
                             0.4*(np.pi**4)*np.sin(np.pi*t),
                             0.6*(np.pi**4)*np.cos(np.pi*t)])
        self.b_1d = np.array([np.cos(np.pi*t),
                              np.sin(np.pi*t),
                              0.0])
        self.b_1d_dot = np.array([-np.pi*np.sin(np.pi*t),
                                  np.pi*np.cos(np.pi*t),
                                  0.0])
        self.b_1d_dot2 = np.array([-(np.pi**2)*np.cos(np.pi*t),
                                  -(np.pi**2)*np.sin(np.pi*t),
                                  0.0])
        
class SpiralZNegativeAndSpin(TrajectoryReference):
    def step_reference_state(self, t) -> None:
        self.x_d = np.array([0.4*t,
                             0.4*np.sin(np.pi*t),
                             -0.6*np.cos(np.pi*t)])
        self.v_d = np.array([0.4,
                             0.4*np.pi*np.cos(np.pi*t),
                             0.6*np.pi*np.sin(np.pi*t)])
        self.x_d_dot2 = np.array([0.0,
                             -0.4*(np.pi**2)*np.sin(np.pi*t),
                             0.6*(np.pi**2)*np.cos(np.pi*t)])
        self.x_d_dot3 = np.array([0.0,
                             -0.4*(np.pi**3)*np.cos(np.pi*t),
                             -0.6*(np.pi**3)*np.sin(np.pi*t)])
        self.x_d_dot4 = np.array([0.0,
                             0.4*(np.pi**4)*np.sin(np.pi*t),
                             -0.6*(np.pi**4)*np.cos(np.pi*t)])
        self.b_1d = np.array([np.cos(np.pi*t),
                              np.sin(np.pi*t),
                              0.0])
        self.b_1d_dot = np.array([-np.pi*np.sin(np.pi*t),
                                  np.pi*np.cos(np.pi*t),
                                  0.0])
        self.b_1d_dot2 = np.array([-(np.pi**2)*np.cos(np.pi*t),
                                  -(np.pi**2)*np.sin(np.pi*t),
                                  0.0])

class Spiral(TrajectoryReference):
    def step_reference_state(self, t) -> None:
        self.x_d = np.array([0.4*t,
                             0.4*np.sin(np.pi*t),
                             0.6*np.cos(np.pi*t)])
        self.v_d = np.array([0.4,
                             0.4*np.pi*np.cos(np.pi*t),
                             -0.6*np.pi*np.sin(np.pi*t)])
        self.x_d_dot2 = np.array([0.0,
                             -0.4*(np.pi**2)*np.sin(np.pi*t),
                             -0.6*(np.pi**2)*np.cos(np.pi*t)])
        self.x_d_dot3 = np.array([0.0,
                             -0.4*(np.pi**3)*np.cos(np.pi*t),
                             0.6*(np.pi**3)*np.sin(np.pi*t)])
        self.x_d_dot4 = np.array([0.0,
                             0.4*(np.pi**4)*np.sin(np.pi*t),
                             0.6*(np.pi**4)*np.cos(np.pi*t)])

class StraightXAndSpin(TrajectoryReference):
    def step_reference_state(self, t) -> None:
        self.x_d = np.array([0.4*t,
                             0.0,
                             0.0])
        self.v_d = np.array([0.4,
                             0.0,
                             0.0])   
        self.b_1d = np.array([np.cos(np.pi*t),
                              np.sin(np.pi*t),
                              0.0])
        self.b_1d_dot = np.array([-np.pi*np.sin(np.pi*t),
                                  np.pi*np.cos(np.pi*t),
                                  0.0])
        self.b_1d_dot2 = np.array([-(np.pi**2)*np.cos(np.pi*t),
                                  -(np.pi**2)*np.sin(np.pi*t),
                                  0.0])  
          
class StraightX(TrajectoryReference):
    def step_reference_state(self, t) -> None:
        self.x_d = np.array([0.4*t,
                             0.0,
                             0.0])
        self.v_d = np.array([0.4,
                             0.0,
                             0.0])       
          
class StraightNegativeX(TrajectoryReference):
    def step_reference_state(self, t) -> None:
        self.x_d = np.array([-0.4*t,
                             0.0,
                             0.0])
        self.v_d = np.array([-0.4,
                             0.0,
                             0.0])       
        
class CircleYZ(TrajectoryReference):
    def step_reference_state(self, t) -> None:
        amplitude = 0.4
        frequency = np.pi*0.25*0.5
        self.x_d = np.array([0.0,
                     amplitude * np.sin(frequency * t),
                     amplitude * np.cos(frequency * t) - amplitude])
        self.v_d = np.array([0.0,
                     amplitude * frequency * np.cos(frequency * t),
                     -amplitude * frequency * np.sin(frequency * t)])
        self.x_d_dot2 = np.array([0.0,
                     -amplitude * (frequency ** 2) * np.sin(frequency * t),
                     -amplitude * (frequency ** 2) * np.cos(frequency * t)])
        self.x_d_dot3 = np.array([0.0,
                     -amplitude * (frequency ** 3) * np.cos(frequency * t),
                     amplitude * (frequency ** 3) * np.sin(frequency * t)])
        self.x_d_dot4 = np.array([0.0,
                     amplitude * (frequency ** 4) * np.sin(frequency * t),
                     amplitude * (frequency ** 4) * np.cos(frequency * t)])
        
class CircleYZAndSpin(TrajectoryReference):
    def step_reference_state(self, t) -> None:
        self.x_d = np.array([0.0,
                             0.4*np.sin(np.pi*t),
                             0.4*np.cos(np.pi*t)-0.4])
        self.v_d = np.array([0.0,
                             0.4*np.pi*np.cos(np.pi*t),
                             -0.4*np.pi*np.sin(np.pi*t)])
        self.x_d_dot2 = np.array([0.0,
                             -0.4*(np.pi**2)*np.sin(np.pi*t),
                             -0.4*(np.pi**2)*np.cos(np.pi*t)])
        self.x_d_dot3 = np.array([0.0,
                             -0.4*(np.pi**3)*np.cos(np.pi*t),
                             0.4*(np.pi**3)*np.sin(np.pi*t)])
        self.x_d_dot4 = np.array([0.0,
                             0.4*(np.pi**4)*np.sin(np.pi*t),
                             0.4*(np.pi**4)*np.cos(np.pi*t)])
        self.b_1d = np.array([np.cos(np.pi*t),
                              np.sin(np.pi*t),
                              0.0])
        self.b_1d_dot = np.array([-np.pi*np.sin(np.pi*t),
                                  np.pi*np.cos(np.pi*t),
                                  0.0])
        self.b_1d_dot2 = np.array([-(np.pi**2)*np.cos(np.pi*t),
                                  -(np.pi**2)*np.sin(np.pi*t),
                                  0.0])        

class CircleXZ(TrajectoryReference):
    def step_reference_state(self, t) -> None:
        self.x_d = np.array([0.4*np.sin(np.pi*t),
                             0.0,
                             0.4*np.cos(np.pi*t)-0.4])
        self.v_d = np.array([0.4*np.pi*np.cos(np.pi*t),
                             0.0,
                             -0.4*np.pi*np.sin(np.pi*t)])
        self.x_d_dot2 = np.array([-0.4*(np.pi**2)*np.sin(np.pi*t),
                                  0.0,
                                  -0.4*(np.pi**2)*np.cos(np.pi*t)])
        self.x_d_dot3 = np.array([-0.4*(np.pi**3)*np.cos(np.pi*t),
                                  0.0,
                                  0.4*(np.pi**3)*np.sin(np.pi*t)])
        self.x_d_dot4 = np.array([0.4*(np.pi**4)*np.sin(np.pi*t),
                                  0.0,
                                  0.4*(np.pi**4)*np.cos(np.pi*t)])
        
class CircleXY(TrajectoryReference):
    def step_reference_state(self, t) -> None:
        self.x_d = np.array([0.4*np.sin(np.pi*t),
                             0.4*np.cos(np.pi*t)-0.4,
                             0.0])
        self.v_d = np.array([0.4*np.pi*np.cos(np.pi*t),
                             -0.4*np.pi*np.sin(np.pi*t),
                             0.0])
        self.x_d_dot2 = np.array([-0.4*(np.pi**2)*np.sin(np.pi*t),
                                  -0.4*(np.pi**2)*np.cos(np.pi*t),
                                  0.0])
        self.x_d_dot3 = np.array([-0.4*(np.pi**3)*np.cos(np.pi*t),
                                  0.4*(np.pi**3)*np.sin(np.pi*t),
                                  0.0])
        self.x_d_dot4 = np.array([0.4*(np.pi**4)*np.sin(np.pi*t),
                                  0.4*(np.pi**4)*np.cos(np.pi*t),
                                  0.0])
        
class CircleXYAndSpin(TrajectoryReference):
    def step_reference_state(self, t) -> None:
        self.x_d = np.array([0.4*np.sin(np.pi*t),
                             0.4*np.cos(np.pi*t)-0.4,
                             0.0])
        self.v_d = np.array([0.4*np.pi*np.cos(np.pi*t),
                             -0.4*np.pi*np.sin(np.pi*t),
                             0.0])
        self.x_d_dot2 = np.array([-0.4*(np.pi**2)*np.sin(np.pi*t),
                                  -0.4*(np.pi**2)*np.cos(np.pi*t),
                                  0.0])
        self.x_d_dot3 = np.array([-0.4*(np.pi**3)*np.cos(np.pi*t),
                                  0.4*(np.pi**3)*np.sin(np.pi*t),
                                  0.0])
        self.x_d_dot4 = np.array([0.4*(np.pi**4)*np.sin(np.pi*t),
                                  0.4*(np.pi**4)*np.cos(np.pi*t),
                                  0.0])      
        self.b_1d = np.array([np.cos(np.pi*t),
                              np.sin(np.pi*t),
                              0.0])
        self.b_1d_dot = np.array([-np.pi*np.sin(np.pi*t),
                                  np.pi*np.cos(np.pi*t),
                                  0.0])
        self.b_1d_dot2 = np.array([-(np.pi**2)*np.cos(np.pi*t),
                                  -(np.pi**2)*np.sin(np.pi*t),
                                  0.0])              

class Spin(TrajectoryReference):
    def step_reference_state(self, t) -> None:
        self.b_1d = np.array([np.cos(np.pi*t),
                              np.sin(np.pi*t),
                              0.0])
        self.b_1d_dot = np.array([-np.pi*np.sin(np.pi*t),
                                  np.pi*np.cos(np.pi*t),
                                  0.0])
        self.b_1d_dot2 = np.array([-(np.pi**2)*np.cos(np.pi*t),
                                  -(np.pi**2)*np.sin(np.pi*t),
                                  0.0])
        
class Hover(TrajectoryReference):
    def step_reference_state(self, t) -> None:
        self.x_d = self.init_x
        return None
    def set_init_state(self, is_upside_down=False) -> None:
        self.init_x = np.array([0.0, 0.0, 0.0])
        self.init_v = np.array([0.0, 0.0, 0.0])
        self.init_omega = np.array([0.0, 0.0, 0.0])
        if is_upside_down:
            self.init_pose = np.array([[1.0, 0.0, 0.0],
                                    [0.0, -0.9995, -0.0314],
                                    [0.0, 0.0314, -0.9995]])
        else:
            self.init_pose = np.eye(3)


def plot_desired_pose(ax: plt.Axes, traj: TrajectoryReference, t_start, t_stop, dt = 0.1):
    g = np.array([0, 0, params.Environment.g])  # z points down
    t_span = np.arange(t_start, t_stop, 0.1)
    for t in t_span:
        traj.step_reference_state(t)
        b_1d = traj.b_1d
        b_3d = -(traj.x_d_dot2 - g)    # a_input + g = x_d_dot2; a_input is opposite to b_3d
        norm = np.sqrt(b_3d@b_3d)
        if norm < 0.0001:
            b_3d = -0.0001*g
            norm = 0.0001*params.Environment.g
        b_3d = b_3d/norm
        b_2d = np.cross(b_3d, b_1d)
        b1b2, b3 = plot_utils.generate_drone_profile(traj.x_d, np.vstack([b_1d,b_2d,b_3d]).T)
        ax.plot(b1b2[:, 0],
                b1b2[:, 1],
                b1b2[:, 2], 'orange')
        ax.plot(b3[:, 0],
                b3[:, 1],
                b3[:, 2], 'orange')

if __name__ == "__main__":
    t_test = np.arange(0, 20.1, 0.1)
    ref_test = RandomWaypoints(5)
    # ref_test = SpiralAndSpin()
    x = []
    y = []
    z = []
    dx = []
    dy = []
    dz = []
    ddx = []
    ddy = []
    ddz = []
    dddx = []
    dddy = []
    dddz = []
    ddddx = []
    ddddy = []
    ddddz = []
    fig0 = plt.figure()
    ax0_1 = fig0.add_subplot(131, projection='3d')
    ax0_2 = fig0.add_subplot(132, projection='3d')
    ax0_3 = fig0.add_subplot(133, projection='3d')
    for tt in t_test:
        ref_test.step_reference_state(tt)
        x.append(ref_test.x_d[0])
        y.append(ref_test.x_d[1])
        z.append(ref_test.x_d[2])
        dx.append(ref_test.v_d[0])
        dy.append(ref_test.v_d[1])
        dz.append(ref_test.v_d[2])
        ddx.append(ref_test.x_d_dot2[0])
        ddy.append(ref_test.x_d_dot2[1])
        ddz.append(ref_test.x_d_dot2[2])
        dddx.append(ref_test.x_d_dot3[0])
        dddy.append(ref_test.x_d_dot3[1])
        dddz.append(ref_test.x_d_dot3[2])
        ddddx.append(ref_test.x_d_dot4[0])
        ddddy.append(ref_test.x_d_dot4[1])
        ddddz.append(ref_test.x_d_dot4[2])
    ax0_1.plot(x, y, z)
    ax0_2.plot(dx, dy, dz)
    ax0_3.plot(ddx, ddy, ddz)
    ax0_1.axis('equal')
    ax0_2.axis('equal')
    ax0_3.axis('equal')
    
    fig1, ax1 = plt.subplots(5, 3)
    ax1[0,0].plot(t_test, x)
    ax1[0,1].plot(t_test, y)
    ax1[0,2].plot(t_test, z)
    ax1[1,0].plot(t_test, dx)
    ax1[1,1].plot(t_test, dy)
    ax1[1,2].plot(t_test, dz)
    ax1[2,0].plot(t_test, ddx)
    ax1[2,1].plot(t_test, ddy)
    ax1[2,2].plot(t_test, ddz)
    ax1[3,0].plot(t_test, dddx)
    ax1[3,1].plot(t_test, dddy)
    ax1[3,2].plot(t_test, dddz)
    ax1[4,0].plot(t_test, ddddx)
    ax1[4,1].plot(t_test, ddddy)
    ax1[4,2].plot(t_test, ddddz)

    ax1[0,0].set_ylabel("x")
    ax1[0,1].set_ylabel("y")
    ax1[0,2].set_ylabel("z")
    ax1[1,0].set_ylabel("dx")
    ax1[1,1].set_ylabel("dy")
    ax1[1,2].set_ylabel("dz")
    ax1[2,0].set_ylabel("ddx")
    ax1[2,1].set_ylabel("ddy")
    ax1[2,2].set_ylabel("ddz")
    ax1[3,0].set_ylabel("dddx")
    ax1[3,1].set_ylabel("dddy")
    ax1[3,2].set_ylabel("dddz")
    ax1[4,0].set_ylabel("ddddx")
    ax1[4,1].set_ylabel("ddddy")
    ax1[4,2].set_ylabel("ddddz")    

    fig2 = plt.figure()
    ax2 = fig2.add_subplot(111, projection='3d') 
    plot_desired_pose(ax2, ref_test, 0, 20)   
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.axis('equal')           
    ax2.invert_zaxis()
    ax2.invert_yaxis()
    plt.show()
