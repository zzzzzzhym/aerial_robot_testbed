# external_sim/mujoco: MuJoCo rigid-body example

A standalone example, not connected to the flight simulation loop:

- `falling_box.xml`, `inclined_box.xml`: box on a flat and on an inclined plane (MJCF models).
- `mujoco_world.py`: `MujocoWorld` (load and step a model, render) and camera helpers (`setup_camera`, `setup_camera_inclined`).
- `mujoco_user_execution.py`: entry point that runs both scenes.
- `mujoco_user_guideline.ipynb`: notebook that runs the entry point (`%run mujoco_user_execution.py`, run from this folder).
