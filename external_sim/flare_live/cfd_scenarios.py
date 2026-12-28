"""CFD evaluation scenarios for the disturbance estimators: one closed-loop P600 flight (Neural-Fly figure-8, applied-
wrench measurement, the shared observer) in one of three scenes:

  free      free stream (-3, 0, 0) m/s, no wall
  fan_gust  free stream (-3, 0, 0) m/s plus three fans at x = 3.3 m blowing along -x, switched on 4-6.5 s and
            8.5-11 s (Flare Live cannot change the free stream while the simulation runs, so fans make the gusts)
  wall      wall plane at x = -0.5 m in a (-7, 0, -1) m/s stream, figure-8 moved +0.5 m in x
  contact   wall plane at x = -0.5 m in a (-3, 0, -5) m/s stream; instead of the figure-8, the wall-contact task
            drone.trajectory.WallPushAndSlide: hover 3 s with the end-effector tip 0.4 m from the wall, approach,
            push the tip on the wall with --contact_force N (hybrid force / position control along the wall normal)
            and slide along z. The measured contact wrench (end-effector force sensor) is taken out of the measured
            disturbance, so the estimators adapt on the aerodynamics only.

The fan jets are resolved by the fluid solver and seen by the rotors' flow sensors (so by the measured disturbance),
but not by the background-wind lookup that feeds the local-wind inputs: that library holds steady free-stream fields.

The observer runs in output space by default (AdaptiveBasisDisturbanceEstimator.use_output_space_observer with
p_out = q_out = --output_prior; needs learning/model/<model>_whitening.npz from learning/basis_whitening.py), so every
basis runs with the same adaptive gain; --output_prior 0 keeps the per-coefficient P0 = Q = I.

  .venv/bin/python -m external_sim.flare_live.cfd_scenarios --scenario fan_gust --estimator wiba \
      --model wind_free_space_fl3_wiba_shared_s0 --tag fan_wiba_s0
Writes data/runs/<timestamp>_<tag>.csv (+ <...>_gain.npy: per step g, Kalman fraction, tracking-error gain of f_x) and
prints one RESULT line.
"""
import argparse
import os
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if os.path.join(REPO, "simulation") not in sys.path:
    sys.path.append(os.path.join(REPO, "simulation"))
import manager  # noqa: E402
import plotter  # noqa: E402
import drone.controller  # noqa: E402
import drone.disturbance_estimator as de  # noqa: E402
import drone.disturbance_model  # noqa: E402
import drone.trajectory  # noqa: E402
import external_sim.flare_live.flarelive_session as flarelive_session  # noqa: E402

FAN_MOUNTS = [(3.3, -0.5, np.pi / 2), (3.3, 0.0, np.pi / 2), (3.3, 0.5, np.pi / 2)]   # (x, z, rot_y): jet along -x
FAN_SCHEDULE = [(4.0, 0.9), (6.5, 0.0), (8.5, 0.9), (11.0, 0.0)]                      # (t, throttle) steps
SCENARIOS = {   # name -> free stream, wall x (None: free space), figure-8 x offset, fans (mounts, schedule) or None
    "free": dict(wind=(-3.0, 0.0, 0.0), wall=None, x_offset=0.0, fans=None),
    "fan_gust": dict(wind=(-3.0, 0.0, 0.0), wall=None, x_offset=0.0, fans=(FAN_MOUNTS, FAN_SCHEDULE)),
    "wall": dict(wind=(-7.0, 0.0, -1.0), wall=-0.5, x_offset=0.5, fans=None),
    "contact": dict(wind=(-3.0, 0.0, -5.0), wall=-0.5, x_offset=0.0, fans=None),
}
# End-effector rod of the P600 scene: p600/end_effector at body (0, 0, 0.2), rod 0.5 m along -x, so in contact the
# rotors (x = +-0.21) are 0.29 m off the wall. Keep the scene's rod: shifting the end effector, scaling the rod or
# re-setting its use_as at run time each broke the contact (rod through the wall or sensor reading ~0, WORKLOG step 15).
# The force sensor reads the force between the drone and the end effector in the body frame.
# CONTACT_SENSOR_SIGN turns that reading into the force on the drone (sign checked on a contact probe, WORKLOG step 15).
ROD_LENGTH = 0.5
TIP_BODY = (-ROD_LENGTH, 0.0, 0.2)
TIP_OFFSET_X = ROD_LENGTH
CONTACT_SENSOR_SIGN = -1.0    # contact probe: the wall pushing the drone +x reads -4.7 N in x
NO_WALL_X = -100.0               # WindEffectNearWall wall origin far away = free space
WALL_X_OFFSET = 0.5              # figure-8 shift in x when a wall is at x = -0.5 (clear of the wall, as the wall scene)
# Wall wind fields the solver could not collect (it stops without the drone, WORKLOG task step 8): wind -> (collected
# wind, velocity scale). Only the background-wind lookup (the local-wind inputs) uses it; the flight itself is resolved.
# The stronger downward winds keep the direction of (-3, 0, -5) and scale its magnitude.
FIELD_SUBSTITUTES = {(-9.0, 0.0, -1.0): ((-7.0, 0.0, -1.0), 9.0 / 7.0),
                     (-3.6, 0.0, -6.0): ((-3.0, 0.0, -5.0), 1.2),
                     (-4.2, 0.0, -7.0): ((-3.0, 0.0, -5.0), 1.4)}
FL3_VTK_DIR = flarelive_session.APP_DIR / "wind_field_vtk_fl3"    # wind-field library collected with Flare Live 3


class Fans:
    """Fixed fans: clones of the drone's rotor assembly p600/fr (revolute-joint body with motor and virtual propeller)
    at the scene root. rot_y = +pi/2 points the jet along -x; at throttle 0.8 a single fan gives a 14-19 m/s jet
    0.5-1 m downstream, spinning up and decaying in ~0.5 s. All fans follow one throttle schedule [(t_k, throttle_k)]
    (throttle 0 before the first step)."""
    def __init__(self, mounts, schedule):
        self.mounts, self.schedule = [tuple(m) for m in mounts], sorted(schedule)

    def throttle(self, t: float) -> float:
        thr = 0.0
        for tk, v in self.schedule:
            if t >= tk - 1e-9:
                thr = v
        return thr


def install_fans(fans: Fans, P600) -> None:
    """Patch the CFD dynamics class (this process only): add the fans in the trial's temporary Experiment before the
    simulation starts, resolve their motors after it starts, and send the scheduled throttle with every rotor input
    (time of the step = i * dt)."""
    configure, resolve, throttles = P600.configure_sim_environment, P600.resolve_io_handles, P600.set_motor_throttles

    def configure_with_fans(self, *args):
        configure(self, *args)
        api = self.main_api
        for i, (x, z, ry) in enumerate(fans.mounts):
            h = api.ws.clone_object(api.find("p600/fr"), None)
            for k, v in (("name", f"fan{i}"), ("position.x", x), ("position.y", 0.0), ("position.z", z),
                         ("rotation.x", 0.0), ("rotation.y", ry), ("rotation.z", 0.0)):
                api.set_property(h, k, v)

    def resolve_with_fans(self):
        resolve(self)
        self.fan_motors = [self.main_api.find(f"fan{i}/motor") for i in range(len(fans.mounts))]

    def throttles_with_fans(self, speeds):
        out = throttles(self, speeds)
        for m in self.fan_motors:
            out[m] = fans.throttle(self.i * self.dt)
        return out
    P600.configure_sim_environment, P600.resolve_io_handles = configure_with_fans, resolve_with_fans
    P600.set_motor_throttles = throttles_with_fans


def scene(scenario: str, wind=None, wall="preset") -> dict:
    """The named scene, optionally with another free stream `wind` and/or wall: wall = "preset" keeps the scene's,
    None removes it, a float puts the wall plane at that x (the figure-8 then moves +WALL_X_OFFSET, as in "wall")."""
    sc = dict(SCENARIOS[scenario])
    if wind is not None:
        sc["wind"] = tuple(float(x) for x in wind)
    if wall != "preset":
        sc["wall"] = None if wall is None else float(wall)
        sc["x_offset"] = 0.0 if wall is None else WALL_X_OFFSET
    return sc


def install_field_substitutes(substitutes=FIELD_SUBSTITUTES) -> None:
    """Patch the wind-field reader (this process only) so a wall field missing from the library is the collected
    field of `substitutes[wind][0]` scaled by `substitutes[wind][1]` (the free stream itself stays the requested one)."""
    import external_sim.flare_live.cfd_wind_field_lookup.vtk_reader as vr
    load = vr.VtkReader.load_mesh_by_wind_velocity
    if getattr(load, "is_substituting", False):
        return

    def load_substituted(self, wind_velocity, wall_distance=None):
        key = tuple(float(x) for x in wind_velocity)
        if key not in substitutes:
            return load(self, wind_velocity, wall_distance)
        source, scale = substitutes[key]
        load(self, np.array(source, float), wall_distance)
        self.mesh.point_data["velocity"] = np.asarray(self.mesh.point_data["velocity"]) * scale
        self.free_stream_velocity = np.asarray(wind_velocity, dtype=float).copy()
        print(f"wall field {key}: substituted by {source} x {scale:.3f}", flush=True)
    load_substituted.is_substituting = True
    vr.VtkReader.load_mesh_by_wind_velocity = load_substituted


def baseline_like(model: str):
    """phi = 1 estimator with the label normalization (mean, scale) of the DAIML checkpoint `model`, so it runs the
    same observer as that model (R, P0, Q act in normalized label units) and only the basis differs."""
    axes = de.DaimlDisturbanceEstimator(model, 0.01).axes
    return de.BaselineDisturbanceEstimator(0.01, [u.mean for u in axes], [u.scale for u in axes])


def set_up(scenario: str, estimator: str, model: str, output_prior: float = 300.0, use_inflow: bool = True,
           omega: float = 1.0, wind=None, wall="preset", surge: float = 0.0, contact_force: float = 5.0,
           k_force: float = 1.0, contact_sign: float = CONTACT_SENSOR_SIGN):
    """Manager with the scene, the controller set to the chosen estimator (DAIML or WIBA checkpoint `model`, or the
    phi = 1 baseline with DAIML `model`'s label normalization) and its observer. omega: figure-8 lap rate [rad/s]
    (1: the Neural-Fly lap, 2 pi s). wind / wall: override the scene's (see scene()). surge > 0: the same path with a
    surging speed (drone.trajectory.SurgingFigure8, beta = surge, 4 surges per lap). Scenario "contact": desired contact
    force contact_force [N], force feedback gain k_force, contact_sign: sensor reading -> force on the drone (0: no
    contact sensing, the contact stays in the measured disturbance). Returns (sim, estimator object)."""
    sc = scene(scenario, wind, wall)
    if sc["wall"] is not None and tuple(sc["wind"]) in FIELD_SUBSTITUTES:
        install_field_substitutes()
    if sc["fans"] is not None:
        import external_sim.flare_live.main_process as main_process
        install_fans(Fans(*sc["fans"]), main_process.P600)
    sim = manager.Manager(); sim.auto_dump_full_log = False
    wall = np.array([NO_WALL_X if sc["wall"] is None else sc["wall"], 0.0, 0.0])
    if scenario == "contact":
        traj = drone.trajectory.WallPushAndSlide(wall_x=sc["wall"], tip_offset_x=TIP_OFFSET_X, force=contact_force)
    elif surge > 0:
        traj = drone.trajectory.SurgingFigure8(omega=omega, x_offset=sc["x_offset"], beta=surge)
    else:
        traj = drone.trajectory.NeuralFlyFigure8(omega=omega, x_offset=sc["x_offset"])
    sim.set_up(trajectory=traj,
               disturbance_model=drone.disturbance_model.WindEffectNearWall(wall_origin=wall,
                                                                           u_free=np.array(sc["wind"])),
               dynamics="cfd_wall_contact")
    ctrl = sim.scenario.controller
    C = drone.controller.DisturbanceEstimatorChoice
    ctrl.is_measuring_applied_wrench = True
    ctrl.is_using_inflow_model = use_inflow
    ctrl.is_compensating_torque_disturbance = True
    if scenario == "contact":
        ctrl.k_contact_force = k_force
        if contact_sign != 0:
            ctrl.contact_wrench_source = lambda: contact_wrench(sim.scenario.dynamics, traj, contact_sign)
    if estimator == "baseline":   # phi = 1 (pure adaptive, Neural-Fly constant), label normalization of DAIML `model`
        est = ctrl.baseline_disturbance_estimator = baseline_like(model)
        ctrl.disturbance_estimator_choice = C.BASELINE
    elif estimator == "wiba":
        est = ctrl.wiba_disturbance_estimator = de.WIBADisturbanceEstimator(model, 0.01)
        ctrl.disturbance_estimator_choice = C.WIBA
    else:
        est = ctrl.disturbance_estimator = de.DaimlDisturbanceEstimator(model, 0.01)
        ctrl.disturbance_estimator_choice = C.PURE_DAIML
    if output_prior > 0:
        est.use_output_space_observer(output_prior)
    return sim, est


def contact_wrench(dynamics, traj, sign: float, near: float = 0.02):
    """(force on the drone [N, inertial], lever arm [m, body]) from the end-effector force sensor, counted only in
    contact: while the task pushes (traj.f_contact_d > 0) or the tip is within `near` of the wall. Out of contact
    the sensor reads the rod's own load (about 1 N of weight and drag, the same as on every free flight), which
    stays in the measured disturbance as in training."""
    state = dynamics.get_dynamics_output()
    tip_x = float(np.asarray(state.position)[0] + (np.asarray(state.pose) @ np.array(TIP_BODY))[0])
    if traj.f_contact_d <= 0.0 and tip_x - traj.wall_x > near:
        return np.zeros(3), np.array(TIP_BODY)
    return sign*np.asarray(dynamics.get_extended_world_perception().contact_force, float), np.array(TIP_BODY)


def contact_summary(L: dict, sign: float, t0: float = 6.5, mean_s: float = 0.5) -> str:
    """Contact metrics of a "contact" flight after t0 [s], on the normal contact force (sensor x sign, along +x)
    averaged over a centred mean_s window (the rigid rod-wall contact is a train of impulses; the force it delivers is
    their average): RMSE vs the desired force, its mean, share of ticks out of contact (average < 0.5 N), RMSE of the
    z tracking error."""
    f_n = sign * np.asarray(L["f_contact_normal"], float)[:, 0]
    w = max(int(round(mean_s / 0.01)), 1)
    k = int(round(t0 / 0.01))
    f_n = np.convolve(f_n, np.ones(w) / w, mode="same")[k:]
    f_d = np.asarray(L["f_contact_d"], float)[k:len(f_n) + k]
    e_z = np.asarray(L["e_x"], float)[k:, 2]
    if f_n.size == 0:
        return "contact: no samples"
    return (f"contact after {t0} s ({mean_s} s mean): force rmse {float(np.sqrt(np.mean((f_n - f_d) ** 2))):.2f} N, "
            f"mean {float(np.mean(f_n)):.2f} N, lost {float(np.mean(f_n < 0.5)):.2f}, "
            f"z rmse {float(np.sqrt(np.mean(e_z ** 2))):.3f} m")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scenario", required=True, choices=list(SCENARIOS))
    ap.add_argument("--estimator", required=True, choices=["daiml", "wiba", "baseline"])
    ap.add_argument("--model", required=True,
                    help="checkpoint name in learning/model (baseline: DAIML checkpoint whose label normalization it uses)")
    ap.add_argument("--no_inflow", action="store_true", help="controller without the inflow model (DAIML no BEMT)")
    ap.add_argument("--output_prior", type=float, default=300.0,
                    help="p_out = q_out of the output-space observer; 0: per-coefficient P0 = Q = I")
    ap.add_argument("--wind", default=None, help="free stream x,y,z [m/s] instead of the scene's")
    ap.add_argument("--wall", default="preset", help="wall plane x [m] or 'none' instead of the scene's")
    ap.add_argument("--omega", type=float, default=1.0, help="figure-8 lap rate [rad/s]; 1 = Neural-Fly lap")
    ap.add_argument("--surge", type=float, default=0.0,
                    help="figure-8 speed surge beta (SurgingFigure8: phase rate w (1 + beta cos 4 w t)); 0: constant pace")
    ap.add_argument("--t_end", type=float, default=12.0)
    ap.add_argument("--vtk_dir", default=str(FL3_VTK_DIR), help="background wind-field library")
    ap.add_argument("--contact_force", type=float, default=5.0, help="contact: desired contact force [N]")
    ap.add_argument("--k_force", type=float, default=1.0, help="contact: contact-force feedback gain")
    ap.add_argument("--contact_sign", type=float, default=CONTACT_SENSOR_SIGN,
                    help="contact: force-sensor reading -> force on the drone; 0 = no contact sensing")
    ap.add_argument("--block_criteria", default=None,
                    help="low,high blocks demand need criteria of the fluid system instead of the scene's (0.02,0.04)")
    ap.add_argument("--max_blocks", type=int, default=None,
                    help="blocks max_block_count of the fluid system instead of the scene's (2000)")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    flarelive_session.WIND_FIELD_VTK_DIR = type(flarelive_session.APP_DIR)(a.vtk_dir)
    wind = None if a.wind is None else [float(x) for x in a.wind.split(",")]
    wall = a.wall if a.wall == "preset" else (None if a.wall.lower() == "none" else float(a.wall))
    if a.block_criteria is not None:
        import external_sim.flare_live.main_process as main_process
        main_process.BLOCK_NEED_CRITERIA = tuple(float(x) for x in a.block_criteria.split(","))
    if a.max_blocks is not None:
        import external_sim.flare_live.main_process as main_process
        main_process.BLOCK_MAX_COUNT = a.max_blocks
    sim, est = set_up(a.scenario, a.estimator, a.model, a.output_prior, not a.no_inflow, a.omega, wind, wall,
                      a.surge, a.contact_force, a.k_force, a.contact_sign)
    print(f"SCENARIO {a.tag}: {a.scenario} {scene(a.scenario, wind, wall)} estimator={a.estimator} model={a.model} "
          f"inflow={not a.no_inflow} output_prior={a.output_prior} omega={a.omega} surge={a.surge} "
          f"block_criteria={a.block_criteria} max_blocks={a.max_blocks}", flush=True)
    t0, status = time.perf_counter(), "ok"
    try:
        sim.run(a.t_end)
    except Exception as e:  # keep the log of a flight the simulator stopped
        status = f"{type(e).__name__}: {str(e)[:120]}"
        sim.logger.convert_buffer_to_output()
    path = sim.logger.dump_full_log(tag=a.tag)
    gains = ""
    if getattr(est, "realized_gain", None):
        g = np.asarray(est.realized_gain)
        np.save(str(path).removesuffix(".csv") + "_gain.npy", g)
        gains = (f", gain p10/50/90: kalman {np.round(np.percentile(g[:, 1], [10, 50, 90]), 3).tolist()} "
                 f"track [N/(m/s)/s] {np.round(np.percentile(g[:, 2], [10, 50, 90]), 1).tolist()}")
    L = sim.logger.output
    n = len(L["e_x"]) if "e_x" in L else 0
    e = np.linalg.norm(np.asarray(L["e_x"]), axis=1) if n else np.array([np.nan])
    whole = plotter.position_rmse(L) if n else float("nan")
    if a.scenario == "contact" and n:
        gains += ", " + contact_summary(L, a.contact_sign or CONTACT_SENSOR_SIGN)
    print(f"RESULT {a.tag}: rmse whole {whole:.3f} m, onset0-3s {float(np.sqrt(np.mean(e[:300] ** 2))):.3f} m, "
          f"t_flown {n * 0.01:.2f} s, wall {time.perf_counter() - t0:.0f} s, status {status}{gains}, log {path}",
          flush=True)


if __name__ == "__main__":
    main()
