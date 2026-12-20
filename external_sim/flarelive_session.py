"""Flare Live 3.0 CFD simulator via Workspace RPC (flarelive_client); replaces arcpy.

One headless instance per process: started on first use, stopped at exit.
Each session runs in an Experiment, so edits never reach the .fll file.

    session = FlareLiveSession(SCENE_P600_WALL_CONTACT)
    session.set_property(session.find_system(), "fluid.initial_velocity.z", 3.0)
    session.start()
    reply = session.simulate_until(t, {motor: 0.5}, [sensor])
    reply.get_output_of(sensor)
    session.close()

Machine paths are the constants below (default ~/apps/cfd_sim); edit them to relocate.
"""
import atexit
import re
import signal
import subprocess
import threading
from pathlib import Path

import flarelive_client


APP_DIR = Path.home() / "apps" / "cfd_sim"
APPIMAGE = APP_DIR / "flare-live-3.0.0-beta.1-x86_64.AppImage"
WORK_DIR = APP_DIR / "workdir"                      # simulator working directory (cache)
WIND_FIELD_VTK_DIR = APP_DIR / "wind_field_vtk"     # wind-field library: collector writes, VtkReader reads
ATTACH_INSTANCE_ID = None   # id of a running instance (e.g. a GUI) to use instead of starting one

SCENE_DIR = Path(__file__).resolve().parent / "cfd_sim_app_config"
SCENE_P600_WALL_CONTACT = SCENE_DIR / "p600_wall_contact.fll"
SCENE_P600_TEST_STAND = SCENE_DIR / "p600_test_stand.fll"

FLUID_SYSTEM = "simexp.blocks_fluid.solver"   # 2.x name: "Blocks Fluid"

_SERVE_READY = re.compile(r"Headless instance ready: (\w+)")
_SERVE_TIMEOUT_S = 120.0
SIMULATE_TIMEOUT_S = 60.0   # one simulate_until call (normally < 1 s) without a reply -> the instance is stuck


class SimulationTimeout(TimeoutError):
    """simulate_until got no reply in time; the stuck instance was killed."""


class IoReply:
    """Outputs of one exchange, keyed by handle."""
    def __init__(self, sample, outputs):
        self.sample = sample
        self.simulated_time = sample.simulated_time
        self._values = {obj: tuple(out["values"]) for obj, out in zip(outputs, sample.outputs)}

    def get_output_of(self, obj) -> tuple:
        return self._values[obj]

    def is_failed(self) -> bool:
        return False    # failures raise instead


class _Server:
    """Headless instance owned by this process."""
    process = None
    instance_id = None
    lock = threading.Lock()

    @classmethod
    def instance_id_for_session(cls) -> str:
        if ATTACH_INSTANCE_ID:
            return ATTACH_INSTANCE_ID
        with cls.lock:
            if cls.process is None or cls.process.poll() is not None:
                cls._start()
            return cls.instance_id

    @classmethod
    def _start(cls):
        if not APPIMAGE.exists():
            raise FileNotFoundError(f"Flare Live not found at {APPIMAGE}; see APPIMAGE in flarelive_session.py")
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [str(APPIMAGE), "--cli", "serve"] if APPIMAGE.suffix == ".AppImage" else [str(APPIMAGE), "serve"]
        cls.process = subprocess.Popen(cmd, cwd=WORK_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1)
        cls.instance_id = cls._wait_until_ready(cls.process)
        # drain the log so the pipe never blocks
        threading.Thread(target=cls._drain, args=(cls.process,), daemon=True).start()
        atexit.register(cls.stop)
        print(f"Flare Live headless instance {cls.instance_id} started (pid {cls.process.pid})")

    @staticmethod
    def _wait_until_ready(process) -> str:
        lines = []
        timer = threading.Timer(_SERVE_TIMEOUT_S, process.kill)
        timer.start()
        try:
            for line in process.stdout:
                lines.append(line.rstrip())
                match = _SERVE_READY.search(line)
                if match:
                    return match.group(1)
        finally:
            timer.cancel()
        raise RuntimeError("Flare Live headless instance failed to start:\n" + "\n".join(lines[-20:]))

    @staticmethod
    def _drain(process):
        for line in process.stdout:
            if "[Error]" in line:
                print("[Flare Live]", line.rstrip())

    @classmethod
    def stop(cls, graceful: bool = True):
        if cls.process is not None and cls.process.poll() is None:
            if graceful:
                cls.process.send_signal(signal.SIGINT)   # graceful, like Ctrl+C
            try:
                cls.process.wait(timeout=30 if graceful else 0)
            except subprocess.TimeoutExpired:
                cls.process.kill()
                cls.process.wait()
        cls.process = None
        cls.instance_id = None


class FlareLiveSession:
    """One trial in one scene."""
    def __init__(self, scene: Path, working_directory: Path = WORK_DIR):
        self.scene = Path(scene).resolve()
        self.timed_out = False
        self.client = flarelive_client.connect(instance_id=_Server.instance_id_for_session())
        self.ws = self.client.workspace
        if self.ws.state.has_experiment:
            raise RuntimeError("The Flare Live instance already has an active Experiment (another trial "
                               "running or not closed); refusing to replace it")
        if self.ws.state.document_file != str(self.scene):
            self.ws.open_world(self.scene)
        self.ws.begin_experiment()
        working_directory = Path(working_directory)
        working_directory.mkdir(parents=True, exist_ok=True)
        self.set_property(self.world(), "working_directory", str(working_directory))

    # --- handles: re-resolve after start() ---
    def world(self):
        return self.ws.world_handle()

    def find(self, path: str):
        return self.ws.find_scene_object(path)

    def find_system(self, type_name: str = FLUID_SYSTEM):
        return self.ws.find_system(type_name)

    def set_property(self, obj, path: str, value) -> None:
        self.ws.set_property(obj, path, value)

    # --- simulation ---
    def start(self) -> None:
        """Initialize; earlier handles go stale."""
        self.ws.initialize_simulation()

    def simulate_until(self, until_time: float, inputs: dict, outputs: list) -> IoReply:
        """Set inputs, advance to until_time, read outputs."""
        io_inputs = [{"object": obj, "values": [float(v) for v in (vals if hasattr(vals, "__len__") else [vals])]}
                     for obj, vals in inputs.items()]
        try:
            sample = _call_with_timeout(
                lambda: self.ws.exchange_simulation_io(inputs=io_inputs, outputs=list(outputs), until_time=until_time),
                SIMULATE_TIMEOUT_S, f"simulate_until({until_time:.3f})")
        except SimulationTimeout:
            self.timed_out = True
            raise
        return IoReply(sample, outputs)

    def export(self, sequential_number: int = 0) -> None:
        """Export the current state now."""
        self.ws.export_simulation(sequential_number)

    def close(self) -> None:
        """Clear and end the Experiment; the .fll is unchanged."""
        if self.timed_out:
            self.client.close()     # the instance did not answer (killed if ours): nothing left to clear
            return
        try:
            try:
                self.ws.clear_simulation(ignore_if_cleared=True)
            except flarelive_client.StaleHandleError:
                # after "Runtime simulation stopped" the World generation changed: adopt it and clear again, so the
                # Experiment still ends (otherwise the next run on this instance is refused)
                self.ws.refresh()
                self.ws.clear_simulation(ignore_if_cleared=True)
            if self.ws.state.has_experiment:
                self.ws.end_experiment()
        finally:
            self.client.close()


def _call_with_timeout(fn, timeout_s: float, what: str):
    """Run fn() with a deadline. A stuck instance may not even answer the client, so the call runs in a
    worker thread; on timeout the instance this process started is killed (an attached one is left alone)."""
    result = {}

    def run():
        try:
            result["value"] = fn()
        except BaseException as error:
            result["error"] = error
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        if not ATTACH_INSTANCE_ID:
            _Server.stop(graceful=False)
        raise SimulationTimeout(f"Flare Live gave no reply to {what} within {timeout_s:.0f} s; "
                                + ("instance left running (attached)" if ATTACH_INSTANCE_ID else "instance killed"))
    if "error" in result:
        raise result["error"]
    return result["value"]
