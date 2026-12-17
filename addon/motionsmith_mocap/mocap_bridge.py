# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python Video Mocap capture bridge and SOMA77 NPZ -> BVH converter (Phase 25-T2).

No bpy or mathutils: unit-testable outside Blender. Converts `motion_data.npz`
(`local_rot_mats` + `root_positions` on SOMA77 in Kimodo Y-up metres) into a canonical
worker-style SOMA77 `motion.bvh` compatible with `importer.py`, `retarget.py`, and `library.py`.
"""

from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

from . import coords, mocap_runtime, soma77, soma77_bvh, soma77_tpose

log = logging.getLogger("motionsmith_mocap.mocap_bridge")

STATE_IDLE = "IDLE"
STATE_RUNNING = "RUNNING"
STATE_COMPLETED = "COMPLETED"
STATE_CANCELLED = "CANCELLED"
STATE_ERROR = "ERROR"


@dataclass
class MocapPerson:
    person_id: int
    name: str
    thumbnail: str = ""
    frames: int = 0


@dataclass
class MocapRequest:
    video: str = ""
    videos: List[str] = field(default_factory=list)
    model: str = "gemx"
    start: float = 0.0
    end: float = 0.0
    correct: bool = True
    foot_lock: bool = True
    hand_lock: bool = False
    multi_level: bool = False
    auto_floor: bool = True
    floor_height: float = 0.0
    pelvis_offset: float = 0.0
    preset: str = "normal"
    gemx_smoothing: str = "normal"
    # ExMR options
    exmr_static_camera: bool = True
    exmr_smooth_motion: bool = True
    # FlowHMR options
    camera_interval: int = 0
    fast_sam: bool = True
    adaptive_batching: bool = True
    gpu_hand_crops: bool = True
    sparse_hands: bool = True
    hamer: bool = False
    refine_camera: bool = False
    # Runtime / people / reuse
    low_memory: bool = False
    resource_safety: bool = True
    previous_job: str = ""
    person_id: int = 0
    people_job: str = ""
    find_people: bool = False


def build_request_payload(req: MocapRequest) -> Dict[str, Any]:
    """Serialize MocapRequest into the JSON schema expected by `mocap_runner.py`."""
    payload: Dict[str, Any] = {
        "video": str(req.video or ""),
        "videos": [str(v) for v in req.videos if v],
        "model": (req.model or "gemx").lower(),
        "start": float(max(0.0, req.start)),
        "end": float(max(0.0, req.end)),
        "correct": bool(req.correct),
        "gemx_smoothing": (req.gemx_smoothing or "normal").lower(),
        "previous_job": str(req.previous_job or ""),
        "low_memory": bool(req.low_memory),
        "resource_safety": bool(req.resource_safety),
        "flow": {
            "INTERVAL": int(req.camera_interval),
            "FAST_SAM": 1 if (req.fast_sam or req.hamer) else 0,
            "BATCH4": 1 if req.adaptive_batching else 0,
            "GPU_CROP": 1 if req.gpu_hand_crops else 0,
            "HAND_STRIDE4": 1 if (req.sparse_hands or req.hamer) else 0,
            "HAMER": 1 if req.hamer else 0,
        },
        "refine_camera": bool(req.refine_camera and int(req.camera_interval) != -1),
        "correction": {
            "foot_lock": bool(req.foot_lock),
            "hand_lock": bool(req.hand_lock),
            "auto_floor": bool(req.auto_floor),
            "floor": float(req.floor_height),
            "pelvis_offset": float(req.pelvis_offset),
            "mode": "multi_level" if req.multi_level else "flat",
            "preset": (req.preset or "normal").lower(),
        },
        "joints": list(soma77.BONE_NAMES),
        "parents": list(soma77.PARENT_INDICES),
    }
    if payload["model"] == "exmr":
        payload["exmr"] = {
            "static_camera": bool(req.exmr_static_camera),
            "smoothing": "global" if req.exmr_smooth_motion else "none",
        }
    if req.find_people:
        payload["action"] = "people"
    elif int(req.person_id) > 0:
        payload["person_id"] = int(req.person_id)
        payload["people_job"] = str(req.people_job or "")
    return payload


def write_request_json(path: Path, req: MocapRequest) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_request_payload(req)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _mat3_tuple(mat) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    return (
        (float(mat[0][0]), float(mat[0][1]), float(mat[0][2])),
        (float(mat[1][0]), float(mat[1][1]), float(mat[1][2])),
        (float(mat[2][0]), float(mat[2][1]), float(mat[2][2])),
    )


def _all_finite_mat3(m) -> bool:
    return all(math.isfinite(float(m[r][c])) for r in range(3) for c in range(3))


def npz_to_soma77_bvh(npz_path, bvh_path, fps: float = 30.0) -> Dict[str, Any]:
    """Convert SOMA77 `motion_data.npz` (Kimodo Y-up metres) into a canonical `motion.bvh`.

    Accepts shapes `(T, 77, 3, 3)` or `(1, T, 77, 3, 3)` for `local_rot_mats` and
    `(T, 3)` or `(1, T, 3)` for `root_positions`.
    Returns measured kinematics (`frames`, `fps`, `duration_s`, `root_travel_m`,
    `start_facing_xy`, `end_facing_xy`) in Blender coordinates via `coords.py`.
    """
    import numpy as np

    npz_path = Path(npz_path)
    bvh_path = Path(bvh_path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Captured motion file not found: {npz_path}")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid FPS: {fps}")

    with np.load(npz_path, allow_pickle=False) as data:
        if "local_rot_mats" not in data or "root_positions" not in data:
            raise ValueError("motion_data.npz must contain 'local_rot_mats' and 'root_positions'.")
        local_mats = np.asarray(data["local_rot_mats"], dtype=np.float64)
        root_pos = np.asarray(data["root_positions"], dtype=np.float64)

    if local_mats.ndim == 5 and local_mats.shape[0] == 1:
        local_mats = local_mats[0]
    if root_pos.ndim == 3 and root_pos.shape[0] == 1:
        root_pos = root_pos[0]

    n_joints = len(soma77.BONE_NAMES)
    if local_mats.ndim != 4 or local_mats.shape[1:] != (n_joints, 3, 3):
        raise ValueError(f"Expected local_rot_mats shape (T, {n_joints}, 3, 3), got {local_mats.shape}")
    if root_pos.ndim != 2 or root_pos.shape != (local_mats.shape[0], 3):
        raise ValueError(f"Expected root_positions shape ({local_mats.shape[0]}, 3), got {root_pos.shape}")
    if local_mats.shape[0] < 1:
        raise ValueError("motion_data.npz contains zero frames.")
    if not np.isfinite(local_mats).all() or not np.isfinite(root_pos).all():
        raise ValueError("motion_data.npz contains non-finite values.")

    parents = soma77.PARENT_INDICES
    names = soma77.BONE_NAMES
    left_idx = names.index("LeftLeg")
    right_idx = names.index("RightLeg")
    frames_out = []
    blender_roots: List[Tuple[float, float, float]] = []
    facings: List[Tuple[float, float]] = []

    tpose = soma77_tpose.tpose_kimodo(soma77_bvh.PARENTS)
    tpose_rots = [tpose[name][0] for name in names]
    tpose_offsets_m = [
        tuple(v / 100.0 for v in soma77_tpose.OFFSETS_CM[name])
        for name in names
    ]

    for t in range(local_mats.shape[0]):
        # Kimodo motion_data.npz stores local T-pose delta rotations (identity = T-pose).
        # Global BVH joint frame = delta_global @ tpose_global (verified against worker motion.bvh).
        delta_globals = [None] * n_joints
        bvh_globals = [None] * n_joints
        positions_k = [None] * n_joints
        rot_dict: Dict[str, Any] = {soma77.BVH_ROOT: soma77_bvh.IDENTITY}

        for j in range(n_joints):
            loc_m = _mat3_tuple(local_mats[t, j])
            if not _all_finite_mat3(loc_m):
                raise ValueError(f"Non-finite rotation at frame {t}, joint {names[j]}")
            p = parents[j]
            if p < 0:
                d_g = loc_m
                pos = (float(root_pos[t, 0]), float(root_pos[t, 1]), float(root_pos[t, 2]))
            else:
                d_g = soma77_tpose.matmul(delta_globals[p], loc_m)
                off = soma77_tpose.apply(bvh_globals[p], tpose_offsets_m[j])
                parent_pos = positions_k[p]
                pos = (parent_pos[0] + off[0], parent_pos[1] + off[1], parent_pos[2] + off[2])
            b_g = soma77_tpose.matmul(d_g, tpose_rots[j])
            delta_globals[j] = d_g
            bvh_globals[j] = b_g
            positions_k[j] = pos
            rot_dict[names[j]] = b_g

        hips_cm = (
            float(root_pos[t, 0]) * 100.0,
            float(root_pos[t, 1]) * 100.0,
            float(root_pos[t, 2]) * 100.0,
        )
        frames_out.append((hips_cm, rot_dict))
        blender_roots.append(coords.kimodo_to_blender_position(positions_k[0]))
        if t in (0, local_mats.shape[0] - 1):
            l_bl = coords.kimodo_to_blender_position(positions_k[left_idx])
            r_bl = coords.kimodo_to_blender_position(positions_k[right_idx])
            facings.append(coords.facing_from_legs(l_bl, r_bl))

    bvh_path.parent.mkdir(parents=True, exist_ok=True)
    soma77_bvh.write(bvh_path, frames_out, fps=fps)

    dx = blender_roots[-1][0] - blender_roots[0][0]
    dy = blender_roots[-1][1] - blender_roots[0][1]
    dz = blender_roots[-1][2] - blender_roots[0][2]
    travel_m = math.sqrt(dx * dx + dy * dy + dz * dz)
    n_frames = len(frames_out)
    return {
        "frames": n_frames,
        "fps": float(fps),
        "duration_s": float((n_frames - 1) / fps) if n_frames > 1 else 0.0,
        "root_travel_m": travel_m,
        "start_facing_xy": facings[0],
        "end_facing_xy": facings[-1],
        "bvh_path": str(bvh_path),
    }


def parse_person_line(line: str) -> Optional[MocapPerson]:
    if not line.startswith("@@PERSON@@"):
        return None
    parts = line[len("@@PERSON@@"):].split("|")
    if len(parts) < 4:
        return None
    try:
        return MocapPerson(
            person_id=int(parts[0]),
            name=parts[1].strip() or f"Person {parts[0]}",
            thumbnail=parts[2].strip(),
            frames=int(parts[3]),
        )
    except ValueError:
        return None


@dataclass
class MocapCaptureJob:
    job_id: str
    job_dir: Path
    request_path: Path
    model: str
    video_path: str = ""
    is_people_scan: bool = False
    is_correction_only: bool = False
    target_rig_name: str = ""
    status: str = STATE_RUNNING
    message: str = "Starting..."
    exit_code: Optional[int] = None
    people: List[MocapPerson] = field(default_factory=list)
    motion_npz: Optional[Path] = None
    result_handled: bool = False
    created_at: float = field(default_factory=time.time)


class MocapCaptureBridge:
    """Manages one GPU-guarded Video Mocap / Find People subprocess with non-blocking polling."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._process: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._events: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self.current_job: Optional[MocapCaptureJob] = None

    @property
    def is_busy(self) -> bool:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return True
            return self.current_job is not None and self.current_job.status == STATE_RUNNING

    def start(
        self,
        paths: mocap_runtime.MocapPaths,
        work_root: Path,
        request: MocapRequest,
        target_rig_name: str = "",
        command_override: Optional[List[str]] = None,
    ) -> MocapCaptureJob:
        with self._lock:
            if self.is_busy:
                raise RuntimeError("A Video Mocap job is already running.")
            job_id = f"mocap_{uuid.uuid4().hex[:12]}"
            job_dir = Path(work_root).resolve() / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            req_path = write_request_json(job_dir / "request.json", request)

            cmd = list(command_override) if command_override else mocap_runtime.gpu_capture_command(paths, req_path)
            job = MocapCaptureJob(
                job_id=job_id,
                job_dir=job_dir,
                request_path=req_path,
                model=request.model,
                video_path=request.video,
                is_people_scan=bool(request.find_people),
                is_correction_only=bool(request.previous_job),
                target_rig_name=target_rig_name,
            )
            while not self._events.empty():
                try:
                    self._events.get_nowait()
                except queue.Empty:
                    break

            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(paths.root),
                    env=mocap_runtime.clean_env(),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=creationflags,
                )
            except OSError as exc:
                job.status = STATE_ERROR
                job.message = f"Could not launch Mocap worker: {exc}"
                self.current_job = job
                raise RuntimeError(job.message) from exc

            self._process = proc
            self.current_job = job
            self._thread = threading.Thread(
                target=self._reader,
                args=(proc, job.job_id, self._events),
                name=f"MotionSmithMocap-{job.job_id}",
                daemon=True,
            )
            self._thread.start()
            log.info("[MS][Mocap] stage=Start job=%s model=%s pid=%s people=%s",
                     job.job_id, job.model, proc.pid, job.is_people_scan)
            return job

    @staticmethod
    def _reader(proc: subprocess.Popen, job_id: str, events: "queue.Queue[Tuple[str, Any]]") -> None:
        try:
            if proc.stdout is not None:
                for raw in proc.stdout:
                    line = raw.strip()
                    if line:
                        events.put(("line", (job_id, line)))
        except Exception as exc:
            events.put(("error", (job_id, str(exc))))
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            code = proc.wait()
            events.put(("exit", (job_id, code)))

    def poll(self) -> List[Tuple[str, Any]]:
        drained: List[Tuple[str, Any]] = []
        while True:
            try:
                item = self._events.get_nowait()
            except queue.Empty:
                break
            drained.append(item)
            kind, payload = item
            with self._lock:
                job = self.current_job
                if job is None:
                    continue
                jid, data = payload
                if jid != job.job_id:
                    continue
                if kind == "line":
                    person = parse_person_line(data)
                    if person is not None:
                        job.people.append(person)
                    else:
                        job.message = data
                elif kind == "error":
                    job.status = STATE_ERROR
                    job.message = str(data)
                elif kind == "exit":
                    code = int(data)
                    job.exit_code = code
                    self._process = None
                    if job.status == STATE_CANCELLED:
                        job.message = "Mocap capture cancelled."
                    elif code == 0:
                        npz = job.job_dir / "motion_data.npz"
                        if job.is_people_scan:
                            job.status = STATE_COMPLETED
                        elif npz.is_file():
                            job.motion_npz = npz
                            job.status = STATE_COMPLETED
                        else:
                            job.status = STATE_ERROR
                            job.message = "Mocap finished without writing motion_data.npz."
                    else:
                        job.status = STATE_ERROR
                        if not job.message or job.message == "Starting...":
                            job.message = f"Mocap exited with code {code}."
                    log.info("[MS][Mocap] stage=Finish job=%s status=%s exit=%s",
                             job.job_id, job.status, code)
        return drained

    def cancel(self) -> None:
        with self._lock:
            proc = self._process
            thread = self._thread
            if self.current_job is not None and self.current_job.status == STATE_RUNNING:
                self.current_job.status = STATE_CANCELLED
                self.current_job.message = "Cancelling Mocap capture..."
        if proc is not None and proc.poll() is None:
            if os.name == "nt":
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except Exception:
                    pass
            if proc.poll() is None:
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
            if self.current_job is not None and self.current_job.status == STATE_CANCELLED:
                self.current_job.message = "Mocap capture cancelled."
