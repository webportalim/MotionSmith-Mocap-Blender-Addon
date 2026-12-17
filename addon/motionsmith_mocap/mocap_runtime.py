# SPDX-License-Identifier: GPL-3.0-or-later
"""External RGB MoCap runtime discovery, validation and model-manager tasks.

Pure Python: no bpy or mathutils so unit tests can import this module outside Blender.
The RGB MoCap runtime (%LOCALAPPDATA%\\MotionSmith\\Mocap) and its model weights are
never bundled into the extension; this module inspects the external folder and launches
thin subprocess commands on its Python interpreter.
"""

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
from typing import Dict, Iterable, List, Optional, Tuple

log = logging.getLogger("motionsmith_mocap.mocap_runtime")

MOCAP_DOCS_URL = "https://www.motionsmithai.com/p/motionsmith-docs-v2.html#mocap"
OPTIONAL_MODELS_GUIDE_URL = "https://www.motionsmithai.com/p/motionsmith-v2-mocap-models-runtime.html#pipelines"
LIVE_LINK_SETUP_URL = "https://www.motionsmithai.com/p/motionsmith-v2-mocap-models-runtime.html#live-link"

OFFLINE_MODELS: Tuple[Tuple[str, str], ...] = (
    ("gemx", "GEM-X"),
    ("flowhmr", "FlowHMR"),
    ("exmr", "ExMR"),
    ("gvhmr", "GVHMR"),
    ("prompthmr", "PromptHMR"),
    ("mamma", "MAMMA"),
)
OFFLINE_MODEL_KEYS = frozenset(k for k, _ in OFFLINE_MODELS)
ALL_MODELS: Tuple[Tuple[str, str], ...] = (*OFFLINE_MODELS, ("pear", "PEAR (Live)"))
REQUIRED_MOCAP_MODELS: Tuple[str, ...] = ("gemx",)
REQUIRED_LIVE_MODELS: Tuple[str, ...] = ("pear",)
OPTIONAL_MOCAP_MODELS: Tuple[str, ...] = ("flowhmr", "exmr", "gvhmr", "prompthmr", "mamma")
LIVE_MODEL_KEYS = frozenset(("pear",))
VIDEO_SUBDIR = "Video"
LIVE_SUBDIR = "Live"
MODEL_LABELS: Dict[str, str] = dict(ALL_MODELS)
PEOPLE_MODELS = frozenset(("exmr", "flowhmr", "gvhmr"))

MOCAP_RUNNER = Path(__file__).resolve().with_name("mocap_runner.py")
GPU_LAUNCHER = Path(__file__).resolve().with_name("gpu_worker_launcher.py")


def model_guide_url(model_id: str) -> str:
    key = (model_id or "gemx").lower()
    if key == "pear":
        return LIVE_LINK_SETUP_URL
    return OPTIONAL_MODELS_GUIDE_URL


@dataclass(frozen=True)
class MocapPaths:
    root: Path

    @property
    def python(self) -> Path:
        return self.root / "runtime" / "python.exe"

    @property
    def mocap_pkg(self) -> Path:
        return self.root / "mocap"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache"


def default_mocap_dir() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    base = Path(local) if local else Path.home() / "AppData" / "Local"
    return base / "MotionSmith" / "Mocap"


def resolve_mocap_base_dir(override: str = "") -> Path:
    cleaned = (override or "").strip()
    if not cleaned:
        return default_mocap_dir()
    path = Path(cleaned)
    # If the user picked Video\models, Live\models, Video, or Live directly, step up to the Mocap root
    # so we never resolve ...\Video\Video or ...\Video\models\Video.
    if path.name.lower() == "models" and path.parent.name.lower() in (VIDEO_SUBDIR.lower(), LIVE_SUBDIR.lower()):
        return path.parent.parent
    if path.name.lower() in (VIDEO_SUBDIR.lower(), LIVE_SUBDIR.lower()):
        if not (path / VIDEO_SUBDIR).is_dir() and not (path / LIVE_SUBDIR).is_dir():
            return path.parent
    return path


def _is_direct_runtime(root: Path) -> bool:
    return (root / "runtime" / "python.exe").is_file() and (root / "mocap").is_dir()


def runtime_kind_for_target(target_key: str) -> str:
    """Return 'live' for PEAR / Live Link models, 'video' for offline Video Mocap models."""
    return "live" if (target_key or "").strip().lower() in LIVE_MODEL_KEYS else "video"


def resolve_video_mocap_paths(base_override: str = "", video_override: str = "") -> MocapPaths:
    cleaned_video = (video_override or "").strip()
    if cleaned_video:
        return MocapPaths(Path(cleaned_video))
    base = resolve_mocap_base_dir(base_override)
    candidate = base / VIDEO_SUBDIR
    if not candidate.is_dir() and _is_direct_runtime(base):
        return MocapPaths(base)
    return MocapPaths(candidate)


def resolve_live_mocap_paths(base_override: str = "", live_override: str = "") -> MocapPaths:
    cleaned_live = (live_override or "").strip()
    if cleaned_live:
        return MocapPaths(Path(cleaned_live))
    base = resolve_mocap_base_dir(base_override)
    candidate = base / LIVE_SUBDIR
    if not candidate.is_dir() and _is_direct_runtime(base):
        return MocapPaths(base)
    return MocapPaths(candidate)


def resolve_mocap_paths(override: str = "", kind: str = "video", subdir_override: str = "") -> MocapPaths:
    if kind == "live":
        return resolve_live_mocap_paths(override, subdir_override)
    return resolve_video_mocap_paths(override, subdir_override)


def validate(paths: MocapPaths, label: str = "Mocap") -> List[str]:
    """What keeps an external Mocap/Live runtime from running; empty when ready."""
    if not paths.root.is_dir():
        return [
            f"{label} runtime folder was not found: {paths.root}. "
            "Use Download Mocap Runtime or set the folder in Preferences > 7 Mocap."
        ]
    problems: List[str] = []
    if not paths.python.is_file():
        problems.append(f"{label} Python runtime is missing: {paths.python}")
    if not paths.mocap_pkg.is_dir():
        problems.append(f"{label} package folder is missing: {paths.mocap_pkg}")
    return problems


def clean_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Environment stripped of Blender's PYTHONHOME/PYTHONPATH so the external Python stays isolated."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
    if extra:
        env.update(extra)
    return env


def model_action_command(paths: MocapPaths, action: str, *args: str,
                         runner: Optional[Path] = None) -> List[str]:
    """Command for CPU-only model readiness, download, or import actions."""
    script = Path(runner) if runner is not None else MOCAP_RUNNER
    return [
        str(paths.python),
        "-I", "-B", "-X", "utf8", "-u",
        str(script),
        str(paths.root),
        action,
        *(str(arg) for arg in args),
    ]


def gpu_capture_command(paths: MocapPaths, request_json: Path,
                        runner: Optional[Path] = None,
                        launcher: Optional[Path] = None) -> List[str]:
    """Command for GPU mocap capture guarded by Global\\MotionSmith.GPU.Worker.v1."""
    script = Path(runner) if runner is not None else MOCAP_RUNNER
    guard = Path(launcher) if launcher is not None else GPU_LAUNCHER
    return [
        str(paths.python),
        "-I", "-B", "-X", "utf8", "-u",
        str(guard),
        "mocap",
        str(script),
        str(paths.root),
        str(request_json),
    ]


def parse_readiness_lines(lines: Iterable[str]) -> Dict[str, bool]:
    """Parse 'model=0' / 'model=1' lines emitted by `mocap_runner.py model_readiness`."""
    readiness: Dict[str, bool] = {}
    for raw in lines:
        line = (raw or "").strip()
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip().lower()
        val = val.strip()
        if key in MODEL_LABELS and val in ("0", "1"):
            readiness[key] = (val == "1")
    return readiness


def required_status(readiness: Dict[str, bool]) -> Dict[str, Optional[bool]]:
    """Readiness of the two required models: GEM-X (Video Mocap) and PEAR (Live Link)."""
    return {
        "mocap_ready": all(readiness.get(k) for k in REQUIRED_MOCAP_MODELS)
        if all(k in readiness for k in REQUIRED_MOCAP_MODELS) else None,
        "live_ready": all(readiness.get(k) for k in REQUIRED_LIVE_MODELS)
        if all(k in readiness for k in REQUIRED_LIVE_MODELS) else None,
    }


def format_readiness_summary(readiness: Dict[str, bool]) -> str:
    if not readiness:
        return "No model readiness results reported."
    req = required_status(readiness)
    parts: List[str] = []
    if req["mocap_ready"] is not None:
        parts.append(f"Video Mocap (GEM-X): {'Ready' if req['mocap_ready'] else 'Required'}")
    if req["live_ready"] is not None:
        parts.append(f"Live Link (PEAR): {'Ready' if req['live_ready'] else 'Required'}")
    opt_present = [k for k in OPTIONAL_MOCAP_MODELS if k in readiness]
    if opt_present:
        opt_ready = [MODEL_LABELS[k] for k in opt_present if readiness[k]]
        parts.append(f"Optional ({len(opt_ready)}/{len(opt_present)}): {', '.join(opt_ready) or 'none'}")
    return " | ".join(parts)


class MocapModelTask:
    """Runs one non-blocking model-management subprocess (readiness, check, download, import).

    Main-thread callers invoke `poll()` periodically (e.g. via `bpy.app.timers`).
    No Blender API is touched here.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._process: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._events: "queue.Queue[Tuple[str, object]]" = queue.Queue()
        self._pending_steps: List[Tuple[List[str], Path, str, str, Optional[frozenset]]] = []
        self._current_readiness_keys: Optional[frozenset] = None
        self._batch_readiness: Dict[str, bool] = {}
        self.state: str = "idle"  # idle | running | done | failed | cancelled
        self.action: str = ""
        self.target_model: str = ""
        self.message: str = ""
        self.lines: List[str] = []
        self.readiness: Dict[str, bool] = {}
        self.exit_code: Optional[int] = None

    @property
    def running(self) -> bool:
        with self._lock:
            return self.state == "running"

    def _spawn_step(
        self,
        command: List[str],
        cwd: Path,
        action: str,
        target_model: str = "",
        stdin_secret: Optional[str] = None,
        extra_env: Optional[Dict[str, str]] = None,
        readiness_keys: Optional[Iterable[str]] = None,
    ) -> None:
        self.action = action
        self.target_model = target_model
        self._current_readiness_keys = frozenset(readiness_keys) if readiness_keys is not None else None
        self.lines = []
        self.exit_code = None

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = clean_env(extra_env)
        try:
            proc = subprocess.Popen(
                command,
                cwd=str(cwd),
                env=env,
                stdin=subprocess.PIPE if stdin_secret is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
        except OSError as exc:
            self.state = "failed"
            self.message = f"Could not launch Mocap runtime: {exc}"
            raise RuntimeError(self.message) from exc

        if stdin_secret is not None and proc.stdin is not None:
            try:
                proc.stdin.write(stdin_secret + "\n")
                proc.stdin.flush()
            except OSError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        self._process = proc
        self._thread = threading.Thread(
            target=self._reader,
            args=(proc, self._events),
            name=f"MotionSmithMocapModel-{action}",
            daemon=True,
        )
        self._thread.start()
        log.info("[MS][MocapSetup] stage=Start action=%s model=%s pid=%s", action, target_model, proc.pid)

    def start(self, command: List[str], cwd: Path, action: str, target_model: str = "",
              stdin_secret: Optional[str] = None, extra_env: Optional[Dict[str, str]] = None,
              readiness_keys: Optional[Iterable[str]] = None) -> None:
        with self._lock:
            if self.state == "running":
                raise RuntimeError("A Mocap model task is already running.")
            self.state = "running"
            self.message = f"Running {action}..."
            self._pending_steps = []
            self._batch_readiness = {}
            while not self._events.empty():
                try:
                    self._events.get_nowait()
                except queue.Empty:
                    break
            self._spawn_step(
                command, cwd, action, target_model=target_model,
                stdin_secret=stdin_secret, extra_env=extra_env, readiness_keys=readiness_keys,
            )

    def clear_readiness(self) -> None:
        with self._lock:
            self.readiness.clear()
            if self.state != "running":
                self.message = ""

    def start_download_and_recheck(
        self,
        download_cmd: List[str],
        download_cwd: Path,
        recheck_steps: List[Tuple[List[str], Path, Iterable[str]]],
        target_model: str = "gemx",
    ) -> None:
        """Download GEM-X directly into Video runtime, then re-verify Video/Live readiness."""
        with self._lock:
            if self.state == "running":
                raise RuntimeError("A Mocap model task is already running.")
            self.state = "running"
            self.message = f"Downloading and verifying {MODEL_LABELS.get(target_model, target_model)}..."
            self._batch_readiness = dict(self.readiness)
            while not self._events.empty():
                try:
                    self._events.get_nowait()
                except queue.Empty:
                    break
            self._pending_steps = [
                (cmd, cwd, "model_readiness", "", frozenset(keys))
                for cmd, cwd, keys in recheck_steps
            ]
            self._spawn_step(
                download_cmd, download_cwd, "download_bundle",
                target_model=target_model, readiness_keys=None,
            )

    def start_readiness_batch(
        self,
        steps: List[Tuple[List[str], Path, Iterable[str]]],
    ) -> None:
        """Run sequential model_readiness checks across Video and Live runtimes, merging owned keys."""
        if not steps:
            raise ValueError("No Mocap/Live runtimes available to check.")
        with self._lock:
            if self.state == "running":
                raise RuntimeError("A Mocap model task is already running.")
            self.state = "running"
            self.message = "Checking Video Mocap and Live Link models..."
            self._batch_readiness = {}
            while not self._events.empty():
                try:
                    self._events.get_nowait()
                except queue.Empty:
                    break
            first_cmd, first_cwd, first_keys = steps[0]
            self._pending_steps = [
                (cmd, cwd, "model_readiness", "", frozenset(keys))
                for cmd, cwd, keys in steps[1:]
            ]
            self._spawn_step(
                first_cmd, first_cwd, "model_readiness",
                target_model="", readiness_keys=first_keys,
            )

    @staticmethod
    def _reader(proc: subprocess.Popen, events: "queue.Queue[Tuple[str, object]]") -> None:
        try:
            if proc.stdout is not None:
                for raw in proc.stdout:
                    text = raw.strip()
                    if text:
                        events.put(("line", text))
        except Exception as exc:
            events.put(("error", str(exc)))
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            code = proc.wait()
            events.put(("exit", code))

    def poll(self) -> List[Tuple[str, object]]:
        """Drain pending events on the main thread and update task state."""
        drained: List[Tuple[str, object]] = []
        while True:
            try:
                item = self._events.get_nowait()
            except queue.Empty:
                break
            drained.append(item)
            kind, payload = item
            with self._lock:
                if kind == "line":
                    text = str(payload)
                    self.lines.append(text)
                    self.lines = self.lines[-120:]
                    if self.action != "model_readiness":
                        self.message = text
                elif kind == "error":
                    self.state = "failed"
                    self.message = str(payload)
                elif kind == "exit":
                    code = int(payload)
                    self.exit_code = code
                    self._process = None
                    if self.state == "cancelled":
                        self._pending_steps.clear()
                        self.message = "Mocap model task cancelled."
                    elif code == 0:
                        if self.action == "model_readiness":
                            parsed = parse_readiness_lines(self.lines)
                            if self._current_readiness_keys is not None:
                                parsed = {k: v for k, v in parsed.items() if k in self._current_readiness_keys}
                            self._batch_readiness.update(parsed)
                        if self._pending_steps:
                            next_cmd, next_cwd, next_action, next_model, next_keys = self._pending_steps.pop(0)
                            try:
                                self._spawn_step(
                                    next_cmd, next_cwd, next_action,
                                    target_model=next_model, readiness_keys=next_keys,
                                )
                            except RuntimeError as exc:
                                self._pending_steps.clear()
                                self.state = "failed"
                                self.message = str(exc)
                            continue
                        self.state = "done"
                        if self.action == "model_readiness":
                            self.readiness = dict(self._batch_readiness)
                            self.message = format_readiness_summary(self.readiness)
                        elif self.lines:
                            self.message = "\n".join(self.lines[-4:])
                        else:
                            self.message = "Completed."
                    else:
                        self._pending_steps.clear()
                        self.state = "failed"
                        self.message = self.lines[-1] if self.lines else f"Exited with code {code}."
                    log.info("[MS][MocapSetup] stage=Finish action=%s state=%s exit=%s",
                             self.action, self.state, code)
        return drained

    def cancel(self) -> None:
        with self._lock:
            proc = self._process
            thread = self._thread
            self._pending_steps.clear()
            if self.state == "running":
                self.state = "cancelled"
                self.message = "Cancelling..."
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2)
        if proc is not None and proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        with self._lock:
            self._process = None
            self._thread = None
            if self.state == "cancelled":
                self.message = "Mocap model task cancelled."
