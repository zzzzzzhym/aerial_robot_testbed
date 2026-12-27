import drone.trajectory
import drone.dynamics
import drone.dynamics_state
import drone.controller
import drone.propeller
import drone.disturbance_model
import drone.parameters
import drone.sensor
import scenario
import importlib


# Manager.set_up(dynamics=name): name -> (module, class), imported only when chosen.
DYNAMICS_BACKENDS = {
    # in-house: BEMT rotors, potential-flow wall wind
    "in_house": ("drone.dynamics", "DroneDynamics"),
    # CFD: P600 near the wall
    "cfd_wall_contact": ("external_sim.flare_live.main_process", "P600"),
    # CFD: single-rotor throttle sweep
    "cfd_propeller_test_stand": ("external_sim.flare_live.propeller_test_stand", "PropellerTestStand"),
    # CFD: drone off, export the wind-field VTK
    "cfd_wind_field_collector": ("external_sim.flare_live.wind_field_collector", "WindFieldCollector"),
}
DEFAULT_DYNAMICS = "cfd_wall_contact"


class Factory:
    @staticmethod
    def make_scenario(trajectory: drone.trajectory.TrajectoryReference, 
                      drone_params: drone.parameters.Multicopter, 
                      propeller_params: drone.propeller.Propeller, 
                      disturbance_model: drone.disturbance_model.DisturbanceForce,
                      dt_dynamics: float,
                      dynamics: str = DEFAULT_DYNAMICS) -> scenario.Scenario:
        product = scenario.Scenario()
        trajectory.set_init_state()
        init_state = drone.dynamics_state.State(
            trajectory.init_x,
            trajectory.init_v,
            trajectory.init_pose,
            trajectory.init_omega)
        
        product.dynamics = Factory.make_dynamics_assembly(
            drone_params, 
            propeller_params, 
            disturbance_model, 
            init_state, 
            dt_dynamics,
            dynamics)
        product.controller = Factory.make_controller_assembly(drone_params)
        product.trajectory = trajectory
        product.sensor = drone.sensor.Sensor()  # can pass from input to customize different sensor model in the future
        return product

    @staticmethod
    def make_dynamics_assembly(drone_params: drone.parameters.Multicopter, 
                               propeller_params: drone.propeller.Propeller, 
                               disturbance_model: drone.disturbance_model.DisturbanceForce, 
                               init_state: drone.dynamics_state.State, 
                               dt_dynamics: float,
                               dynamics: str = DEFAULT_DYNAMICS) -> drone.dynamics.DroneDynamics:
        """Build the dynamics backend named `dynamics` (a key of DYNAMICS_BACKENDS)."""
        if dynamics not in DYNAMICS_BACKENDS:
            raise ValueError(f"unknown dynamics {dynamics!r}; choose one of {sorted(DYNAMICS_BACKENDS)}")
        module_name, class_name = DYNAMICS_BACKENDS[dynamics]
        dynamics_class = getattr(importlib.import_module(module_name), class_name)
        assembly = dynamics_class(
            drone_params, 
            propeller_params, 
            disturbance_model, 
            init_state, 
            dt_dynamics)
        return assembly
    
    @staticmethod
    def make_controller_assembly(drone_params: drone.parameters.Multicopter) -> drone.controller.DroneController:
        assembly = drone.controller.DroneController(drone_params)
        return assembly
    