import numpy as np

import simulation.interface
import simulation.scenario
import drone.propeller
import drone.parameters
import drone.dynamics_state
import drone.disturbance_model
import drone.rotor

import external_sim.flare_live.cfd_wind_field_lookup.vtk_reader as vtk_reader
import external_sim.flare_live.flarelive_session as flarelive_session  # external simulation API

class WindFieldCollector(simulation.scenario.Dynamics):
    """
    Use the same config (p600_wall_contact.fll) as the drone task.
    But disable the drone and just take data from the background wind field.
    Everything setter / reader under drone dir should be removed. 
    The fluid field is exported into the wind-field library read by VtkReader:
    flarelive_session.WIND_FIELD_VTK_DIR / <wind folder> / <timestamp> / fluid_blocks / fluid_<n>.vtk
    """
    def __init__(
        self,
        drone_params: drone.parameters.Multicopter,
        propeller: drone.propeller.Propeller,
        disturbance: drone.disturbance_model.WindEffectNearWall,
        init_state: drone.dynamics_state.State,
        dt: float = 0.01,
    ):
        print("-----------WindFieldCollector init-----------")
        self.t_end = 10.0
        self.dt = dt

        self.main_api = flarelive_session.FlareLiveSession(flarelive_session.SCENE_P600_WALL_CONTACT)

        wind_speed = disturbance.u_free
        print("wind_speed: ", wind_speed)

        wall_distance = disturbance.wind_field_model.wall_origin[0]
        wind_folder = vtk_reader.get_wind_velocity_folder_name(wind_speed, wall_distance)
        global_settings = self.main_api.world()  # 'Global' settings
        self.main_api.set_property(global_settings, 'export.folder_name', str(flarelive_session.WIND_FIELD_VTK_DIR / wind_folder))
        self.main_api.set_property(global_settings, 'export.auto_export', True)
        self.main_api.set_property(global_settings, 'export.auto_export_target_fps', 1.0)
        self.main_api.set_property(global_settings, 'export.auto_export_start_time', 3.0)


        drone_body = self.main_api.find('p600')
        self.main_api.set_property(drone_body, 'enabled', False)    # disable the drone body for a clean wind field

        block_fluid = self.main_api.find_system(flarelive_session.FLUID_SYSTEM)
        self.main_api.set_property(block_fluid, 'export.enabled', True)    # off in the scene
        self.main_api.set_property(block_fluid, 'fluid.initial_velocity.x', float(wind_speed[0]))
        self.main_api.set_property(block_fluid, 'fluid.initial_velocity.y', float(wind_speed[1]))
        self.main_api.set_property(block_fluid, 'fluid.initial_velocity.z', float(wind_speed[2]))

        # the tracker is disabled in the scene, so plane_origin.x does not move the wall
        # wall = self.main_api.find('floor/tracker')
        # self.main_api.set_property(wall, 'plane_origin.x', float(disturbance.wind_field_model.wall_origin[0]))
        wall = self.main_api.find('floor')
        self.main_api.set_property(wall, 'position.x', float(wall_distance))   # same wall placement as main_process.P600

        self.rotors = drone.rotor.RotorSet(drone_params, propeller)
        self.state = simulation.interface.DynamicsOutput(
            position=np.zeros(3),
            v=np.zeros(3),
            pose=np.eye(3),
            omega=np.zeros(3),
            v_dot=np.zeros(3),
            rotors=self.rotors,
            omega_dot=np.zeros(3),
        )
        self.contact_force = simulation.interface.ExtendedWorldPerception(
            contact_force=np.zeros(3),
            tip_position=np.zeros(3),
        )
        self.i = 0

        self.main_api.start()

    def get_dynamics_output(self) -> simulation.interface.DynamicsOutput:
        return self.state

    def get_extended_world_perception(self) -> simulation.interface.ExtendedWorldPerception:
        return self.contact_force

    def step(self, t, command: simulation.interface.ControllerOutput) -> simulation.interface.DynamicsOutput:

        world_intput = {}

        print("-----------WindFieldCollector-----------")
        print(self.i)
        print("t=", t + self.dt) 
        reply = self.main_api.simulate_until(
            t + self.dt,  
            world_intput, 
            [])

        if reply.is_failed():
            raise RuntimeError('Simulation failed!')
        else:
            # flow_field = self.main_api.export(self.i)    # vtk for paraview, saved in export.folder_name
            self.i += 1 # todo: convert to time-based index and better in string format

    def shutdown(self):
        self.main_api.close()   # .fll unchanged
        print("Done.")
