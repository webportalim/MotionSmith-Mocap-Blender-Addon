# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin CLI runner executed inside the external RGB MoCap Python runtime.

Runs inside %LOCALAPPDATA%\\MotionSmith\\Mocap\\runtime\\python.exe (never inside Blender).
Adapts MotionSmith V2's verified Model Manager and 6-model offline Video Mocap pipelines
(GEM-X, FlowHMR, ExMR, GVHMR, PromptHMR, MAMMA) for MotionSmith Animate.
"""

from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess
import sys
from tarfile import open as open_tar
from tempfile import TemporaryDirectory
from threading import Thread
import webbrowser
from zipfile import ZipFile

PEOPLE_MODELS = ("exmr", "flowhmr", "gvhmr")


def model_keys(model: str, interval: int = 0, hamer: bool = False):
    from mocap.models import STAGE_REQUIREMENTS

    if model == "pear":
        return STAGE_REQUIREMENTS["pear_assets"]
    if model == "gemx":
        return STAGE_REQUIREMENTS["gemx_assets"]
    if model in ("exmr", "gvhmr", "mamma", "prompthmr"):
        from mocap.motion_tools import MOTION_TOOLS
        return tuple(dict.fromkeys(
            key for stage in MOTION_TOOLS[model].reconstruction
            for key in STAGE_REQUIREMENTS.get(stage, ())
        ))
    if model != "flowhmr":
        raise ValueError(f"Unsupported Mocap model: {model}")
    stages = ["track", "flow_features", "flowhmr"]
    if interval != -1:
        stages.append("flow_camera")
    keys = dict.fromkeys(key for stage in stages for key in STAGE_REQUIREMENTS[stage])
    if hamer:
        from mocap.flow_hamer import MODEL_KEYS
        keys.update(dict.fromkeys(MODEL_KEYS))
    return tuple(keys)


def model_status(model: str, interval: int = 0, hamer: bool = False):
    from mocap.models import BY_KEY, ready
    from mocap.motion_tools import MOTION_TOOLS

    keys = model_keys(model, interval, hamer)
    absent = [BY_KEY[key].name for key in keys if not ready(BY_KEY[key])]
    label = MOTION_TOOLS[model].label if model in MOTION_TOOLS else model.upper()
    message = f"{label}: {len(keys) - len(absent)}/{len(keys)} required model files ready."
    if absent:
        message += "\nMissing: " + ", ".join(absent)
    return message, absent


def _dedup_pulldown(local, roots, result_dir: Path, target_fps: float = 30.0):
    """Remove ffmpeg fps=30 duplicate frames (e.g. 23.976/24/25 fps input without RIFE) via SO(3) SLERP.

    When a lower-fps video is converted with `ffmpeg -vf fps=30`, repeated frames create a
    periodic freeze-stutter (e.g. 6 Hz on 23.976 fps). Detecting pixel-identical consecutive
    frames in the prepared `input.mp4` and resampling the unique poses onto a uniform 30 fps
    grid removes the stutter while preserving exact duration and 30 fps contract.
    """
    import numpy as np

    n = len(local)
    if n < 5:
        return local, roots
    clip = result_dir / "input.mp4"
    proj = result_dir / "project.json"
    if not clip.is_file() or not proj.is_file():
        return local, roots
    try:
        meta = json.loads(proj.read_text(encoding="utf-8"))
        source_fps = float((meta.get("source") or {}).get("fps") or 0.0)
    except (OSError, ValueError, TypeError):
        return local, roots
    if not (0.0 < source_fps < target_fps - 0.5):
        return local, roots

    try:
        import cv2
        from scipy.spatial.transform import Rotation
    except ImportError:
        return local, roots

    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        return local, roots
    keep = []
    prev = None
    idx = 0
    try:
        while idx < n:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is None or float(np.abs(gray - prev).mean()) >= 0.15:
                keep.append(idx)
            prev = gray
            idx += 1
    finally:
        cap.release()

    m = len(keep)
    expected = round(n * source_fps / target_fps)
    if m < 4 or m >= n or abs(m - expected) > max(3, int(0.15 * n)):
        return local, roots

    keep_arr = np.asarray(keep, dtype=np.int64)
    r_u = np.asarray(local[keep_arr], dtype=np.float64)
    p_u = np.asarray(roots[keep_arr], dtype=np.float64)
    t_in = np.linspace(0.0, 1.0, m)
    t_out = np.linspace(0.0, 1.0, n)
    seg = np.clip(np.searchsorted(t_in, t_out, side="right") - 1, 0, m - 2)
    alpha = ((t_out - t_in[seg]) / (t_in[seg + 1] - t_in[seg]))[:, None, None]
    ra = r_u[seg]
    rb = r_u[seg + 1]
    n_joints = local.shape[1]
    rel = Rotation.from_matrix((ra.swapaxes(-1, -2) @ rb).reshape(-1, 3, 3)).as_rotvec().reshape(n, n_joints, 3)
    r_out = ra @ Rotation.from_rotvec((rel * alpha).reshape(-1, 3)).as_matrix().reshape(n, n_joints, 3, 3)
    p_out = p_u[seg] * (1.0 - alpha[..., 0]) + p_u[seg + 1] * alpha[..., 0]
    print(f"Resampled {m} unique frames ({source_fps:.2f} fps) -> {n} uniform {target_fps:.0f} fps frames.", flush=True)
    return r_out, p_out


def _apply_gemx_smoothing_fallback(local, roots, names, level: str, fps: float = 30.0):
    """Apply runtime GEM-X SO(3) smoothing when exporting a cached capture built with smoothing='off'."""
    from mocap.gemx_smoothing import (
        BETA,
        LEG,
        LEVELS,
        MIN_CUTOFF,
        ROOT_AXES,
        UPPER_SIGMA,
        gaussian,
        one_euro,
        one_euro_vector,
    )
    import numpy as np

    strength = LEVELS.get(level)
    if strength is None or len(local) < 4:
        return local, roots
    lower = [0] + [names.index(side + part) for side in ("Left", "Right") for part in LEG if (side + part) in names]
    lower_set = set(lower)
    upper = [j for j in range(len(names)) if j not in lower_set]
    r_out = np.asarray(local, dtype=np.float64).copy()
    min_cutoff, beta = MIN_CUTOFF / strength, BETA / strength
    if upper:
        r_out[:, upper] = gaussian(r_out[:, upper], UPPER_SIGMA * strength)
    if lower:
        r_out[:, lower] = one_euro(r_out[:, lower], fps, min_cutoff, beta)
    p_out = np.asarray(roots, dtype=np.float64).copy()
    p_out[:, ROOT_AXES] = one_euro_vector(p_out[:, ROOT_AXES], fps, min_cutoff, beta)
    print(f"Applied SO(3) motion smoothing ({level}).", flush=True)
    return r_out, p_out


def write_motion(result: Path, request: dict, output: Path) -> None:
    import numpy as np
    from mocap.gemx_result import POSE, current, load_rig

    if not current(result):
        raise ValueError("The reconstructed motion is incomplete.")
    rig = load_rig(result)
    names = rig["names"].tolist()
    if names != request["joints"] or rig["parents"].tolist() != request["parents"]:
        raise ValueError("The captured SOMA hierarchy differs from MotionSmith's SOMA77 hierarchy.")
    folder = result
    if request["correct"]:
        from mocap.gemx_correct import selected
        correction = selected(result)
        if correction is None:
            raise ValueError("Motion correction did not complete.")
        folder = correction[0]
    pose = np.load(folder / POSE, allow_pickle=False)
    rest = rig["rest"][:, :3, :3]
    # Remove GEM-X joint bind axes before building parent-relative T-pose rotations.
    world = pose[:, :, :3, :3] @ rest.swapaxes(-1, -2)
    local = world.copy()
    parent_world = world[:, rig["parents"][1:]]
    local[:, 1:] = parent_world.swapaxes(-1, -2) @ world[:, 1:]
    roots = pose[:, 0, :3, 3].copy()
    local, roots = _dedup_pulldown(local, roots, result, target_fps=30.0)
    desired_smooth = str(request.get("gemx_smoothing", "off") or "off").lower()
    if desired_smooth != "off":
        try:
            proj_meta = json.loads((result / "project.json").read_text(encoding="utf-8"))
            built_smooth = str((proj_meta.get("gemx_options") or {}).get("smoothing") or "off").lower()
        except (OSError, ValueError, TypeError):
            built_smooth = "off"
        if built_smooth == "off":
            local, roots = _apply_gemx_smoothing_fallback(local, roots, names, desired_smooth, fps=30.0)
    roots[:, (0, 2)] -= roots[0, (0, 2)]
    if not np.isfinite(local).all() or not np.isfinite(roots).all():
        raise ValueError("The reconstructed motion contains invalid transforms.")
    np.savez(output, local_rot_mats=local.astype("<f4"), root_positions=roots.astype("<f4"))


def flow_to_soma(world, source_names, target_names, parents):
    import numpy as np

    source_indices = {name.rsplit(":", 1)[-1]: index for index, name in enumerate(source_names)}
    if len(source_indices) != 52 or len(target_names) != 77:
        raise ValueError("The 52-joint export and MotionSmith SOMA77 skeletons do not match expected joint counts.")
    aliases = {
        "Spine1": "Spine", "Spine2": "Spine1", "Chest": "Spine2", "Neck1": "Neck",
        "LeftLeg": "LeftUpLeg", "RightLeg": "RightUpLeg",
        "LeftShin": "LeftLeg", "RightShin": "RightLeg",
    }
    inherited = {"Neck2", "HeadEnd", "Jaw", "LeftEye", "RightEye", "LeftToeEnd", "RightToeEnd"}
    for side in ("Left", "Right"):
        for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            base = side + "Hand" + finger
            inherited.add(base + "End")
            if finger != "Thumb":
                inherited.add(base + "1")
                for joint in (2, 3, 4):
                    aliases[base + str(joint)] = base + str(joint - 1)

    canonical = np.empty((len(world), len(target_names), 3, 3), dtype=float)
    for index, name in enumerate(target_names):
        if name in inherited:
            canonical[:, index] = canonical[:, parents[index]]
        else:
            source = aliases.get(name, name)
            if source not in source_indices:
                raise ValueError("Capture export is missing joint " + source)
            canonical[:, index] = world[:, source_indices[source]]
    local = canonical.copy()
    local[:, 1:] = canonical[:, parents[1:]].swapaxes(-1, -2) @ canonical[:, 1:]
    return local


def write_flow_motion(project: Path, kind: str, request: dict, output: Path) -> None:
    import numpy as np
    from mocap.motion_tools import selected_export

    if selected_export(project, kind) is None:
        raise ValueError("The selected motion was not prepared.")
    state = json.loads((project / (kind + "_mixamo.json")).read_text(encoding="utf-8"))
    if state["fps"] != 30:
        raise ValueError("MotionSmith requires a 30 fps capture.")
    with np.load(project / state["asset_file"], allow_pickle=False) as rig:
        basis = rig["export_basis"]
    frames = np.load(project / state["frames_file"], mmap_mode="r", allow_pickle=False)
    if frames.shape != (state["frames"], 52, 4, 4) or basis.shape != (52, 3, 3):
        raise ValueError("The capture returned an invalid source skeleton.")
    world = frames[:, :, :3, :3] @ basis.swapaxes(-1, -2)
    local = flow_to_soma(world, state["names"], request["joints"], request["parents"])
    roots = frames[:, 0, :3, 3].copy()
    local, roots = _dedup_pulldown(local, roots, project, target_fps=30.0)
    roots[:, (0, 2)] -= roots[0, (0, 2)]
    if not np.isfinite(local).all() or not np.isfinite(roots).all():
        raise ValueError("The capture produced nonfinite motion.")
    np.savez(output, local_rot_mats=local.astype("<f4"), root_positions=roots.astype("<f4"))


def run_worker(root: Path, arguments, resource_safety: bool):
    from mocap.processing_guard import ProcessingGuard
    import psutil

    errors = []
    diagnostics = []
    result = None
    output = Queue()
    with subprocess.Popen(
        arguments, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    ) as job:
        guard = ProcessingGuard(job.pid, resource_safety=resource_safety)

        def read_output():
            for line in job.stdout:
                output.put(line)
            output.put(None)

        reader = Thread(target=read_output, daemon=True)
        reader.start()
        try:
            while True:
                try:
                    line = output.get(timeout=0.5)
                except Empty:
                    if job.poll() is None:
                        reason = guard.check()
                        if reason:
                            raise RuntimeError(reason)
                    continue
                if line is None:
                    break
                guard.output()
                if not line.startswith("@@MOCAP@@"):
                    diagnostics.append(line.strip())
                    diagnostics = diagnostics[-12:]
                    continue
                message = json.loads(line[len("@@MOCAP@@"):])
                if message["type"] in ("gemx_ready", "prepared", "prompthmr_ready", "mamma_ready"):
                    result = Path(message["project"])
                if message.get("message"):
                    print(message["message"], flush=True)
                    if message["type"] == "failed":
                        errors.append(message["message"])
            if job.wait():
                raise RuntimeError(errors[-1] if errors else "\n".join(diagnostics) or "Mocap worker failed.")
        finally:
            if job.poll() is None:
                try:
                    children = psutil.Process(job.pid).children(recursive=True)
                    for child in reversed(children):
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass
                except psutil.NoSuchProcess:
                    pass
                finally:
                    job.kill()
    return result


def prepare_video(worker, work: Path, request: dict, limit: int) -> Path:
    from mocap.video import probe

    video = Path(request["video"]).resolve(strict=True)
    duration = probe(video)["duration"]
    start, end = request["start"], request["end"] or duration
    if not 0 <= start < end <= duration + 0.002 or not 4 <= round((end - start) * 30) <= limit:
        raise ValueError(f"Choose a range of 4 to {limit:,} frames within the video.")
    project = worker("prepare", "--project", work / "Capture", "--video", video,
                     "--start", start, "--end", end, "--motion-tool", request["model"])
    if project is None or not project.resolve().is_relative_to((work / "Capture").resolve()):
        raise RuntimeError("The video capture workspace was not prepared.")
    return project


def run_people(root: Path, work: Path, request: dict, resource_safety: bool) -> None:
    from mocap import paths as _mocap_paths
    from mocap.people_store import load_people, safe_child
    from mocap.storage import atomic_json

    model = request["model"]
    if model not in PEOPLE_MODELS:
        raise ValueError("Find People is available for ExMR, FlowHMR and GVHMR.")
    if model == "flowhmr":
        for key, value in request["flow"].items():
            os.environ["RGB_MOCAP_FLOW_" + key] = str(int(value))
    if model == "exmr":
        from mocap.exmr_options import options
        os.environ["RGB_MOCAP_EXMR_OPTIONS"] = json.dumps(options(request.get("exmr")))

    def worker(stage, *args):
        return run_worker(root, _mocap_paths.worker_command(stage, *map(str, args)), resource_safety)

    project = prepare_video(worker, work, request, 5000)
    worker("people", "--project", project)
    state = load_people(project)
    atomic_json(work / "people_job.json", dict(project=str(project), model=model))
    for person in state["people"]:
        thumbnail = safe_child(project, person["preview"]) / "thumbnail.png"
        print(f"@@PERSON@@{person['id']}|{person['name']}|{thumbnail if thumbnail.is_file() else ''}"
              f"|{person['observations']}", flush=True)
    print(f"People found: {len(state['people'])}.", flush=True)


def person_take(worker, work: Path, request: dict, kind: str) -> Path:
    from mocap.correction_settings import correction_options
    from mocap.people_store import load_people, safe_child

    people_job = Path(request["people_job"]).resolve()
    if people_job.parent != work.parent:
        raise ValueError("The Find People job is outside this session's job folder.")
    saved = json.loads((people_job / "people_job.json").read_text(encoding="utf-8"))
    project = Path(saved["project"]).resolve()
    if saved["model"] != request["model"] or not project.is_relative_to((people_job / "Capture").resolve()):
        raise ValueError("Run Find People again for the selected model.")
    frames = json.loads((project / "project.json").read_text(encoding="utf-8"))["frames"]
    options = correction_options(request["correction"])
    args = [
        "--project", project, "--person-id", int(request["person_id"]), "--first-frame", 0,
        "--end-frame", frames, "--result", kind, "--correction-preset", options["preset"],
        "--correction-mode", options["mode"], "--foot-lock", int(options["foot_lock"]),
        "--hand-lock", int(options["hand_lock"]), "--pelvis-offset", options["pelvis_offset"],
    ]
    if not options["auto_floor"]:
        args += ["--floor", options["floor"]]
    worker("person", *args)
    person = next((p for p in load_people(project)["people"] if p["id"] == int(request["person_id"])), None)
    if person is None or not person.get("takes"):
        raise ValueError("The selected person has no visible interval. Run Find People again.")
    takes = sorted(person["takes"], key=lambda take: take["end"] - take["first"], reverse=True)
    if len(takes) > 1:
        print(f"{person['name']} leaves the view; using the longest visible interval "
              f"(frames {takes[0]['first']}-{takes[0]['end']}).", flush=True)
    take = safe_child(project, takes[0]["project"])
    (work / "person_take.json").write_text(json.dumps(dict(project=str(take))), encoding="utf-8")
    return take


def saved_take(previous: Path):
    path = previous / "person_take.json"
    if not path.is_file():
        return None
    take = Path(json.loads(path.read_text(encoding="utf-8"))["project"]).resolve()
    if not take.is_relative_to(previous.parent.resolve()):
        raise ValueError("The saved person take is outside this session's job folder.")
    return take


def run_flow(root: Path, work: Path, previous, request: dict, resource_safety: bool) -> None:
    from mocap.correction_settings import correction_options
    from mocap import paths as _mocap_paths
    from mocap.project_workspace import model_project
    from mocap.storage import atomic_json
    from mocap.video import probe

    interval = request["flow"]["INTERVAL"]
    hamer = request["flow"]["HAMER"]
    for key, value in request["flow"].items():
        os.environ["RGB_MOCAP_FLOW_" + key] = str(int(value))
    kind = "corrected_initial" if request["correct"] else "initial"

    def worker(stage, *args):
        return run_worker(root, _mocap_paths.worker_command(stage, *map(str, args)), resource_safety)

    if previous and saved_take(previous):
        project = saved_take(previous)
        (work / "person_take.json").write_text(json.dumps(dict(project=str(project))), encoding="utf-8")
    elif previous:
        project = model_project(previous / "Capture", "flowhmr")
    elif request.get("person_id"):
        status, absent = model_status("flowhmr", interval, hamer)
        if absent:
            raise ValueError(status.replace("\n", " "))
        project = person_take(worker, work, request, kind)
        for stage in ("flow_camera", "flow_features", "flowhmr"):
            worker(stage, "--project", project)
    else:
        status, absent = model_status("flowhmr", interval, hamer)
        if absent:
            raise ValueError(status.replace("\n", " "))
        video = Path(request["video"]).resolve(strict=True)
        start = request["start"]
        duration = probe(video)["duration"]
        end = request["end"] or duration
        if not 0 <= start < end <= duration + 0.002 or not 4 <= round((end - start) * 30) <= 5000:
            raise ValueError("Choose a FlowHMR range from 4 to 5,000 frames within the video.")
        project = worker("prepare", "--project", work / "Capture", "--video", video,
                         "--start", start, "--end", end, "--motion-tool", "flowhmr")
        if project is None or not project.resolve().is_relative_to((work / "Capture").resolve()):
            raise RuntimeError("FlowHMR did not prepare the requested video.")
        for stage in ("track", "flow_camera", "flow_features", "flowhmr"):
            worker(stage, "--project", project)
    if request["correct"]:
        manifest_path = project / "project.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["correction"] = correction_options(request["correction"])
        atomic_json(manifest_path, manifest)
        worker("correct", "--project", project, "--result", kind)
    worker("flow_export", "--project", project, "--result", kind)
    if request.get("refine_camera") and interval != -1:
        from mocap.camera_background_worker import refined
        from mocap.camera_tracks import load
        import numpy as np

        try:
            data = refined(
                load(project), project, lambda: False,
                lambda current, total: print(f"Refining camera rotation {current}/{total}", flush=True), {},
            )
            camera = data["cameras"][0]
            destination = work / "flow-camera-refined.npz"
            np.savez(destination, world_to_camera=camera["matrices"], intrinsics=camera["K"],
                     start=camera["start"], fps=camera["fps"])
            print("Refined camera saved: " + str(destination), flush=True)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            print("Camera refinement unavailable: " + str(error), flush=True)
    write_flow_motion(project, kind, request, work / "motion_data.npz")
    print("Capture ready.", flush=True)


def run_standard(root: Path, work: Path, previous, request: dict, resource_safety: bool) -> None:
    from mocap.correction_settings import correction_options
    from mocap.motion_tools import MOTION_TOOLS
    from mocap import paths as _mocap_paths
    from mocap.project_workspace import model_project
    from mocap.storage import atomic_json
    from mocap.video import probe

    model = request["model"]
    kind = "corrected_initial" if request["correct"] else "initial"

    def worker(stage, *args):
        return run_worker(root, _mocap_paths.worker_command(stage, *map(str, args)), resource_safety)

    if previous and saved_take(previous):
        project = saved_take(previous)
        (work / "person_take.json").write_text(json.dumps(dict(project=str(project))), encoding="utf-8")
    elif previous:
        project = model_project(previous / "Capture", model)
    elif request.get("person_id"):
        status, absent = model_status(model)
        if absent:
            raise ValueError(status.replace("\n", " "))
        project = person_take(worker, work, request, kind)
        for stage in MOTION_TOOLS[model].reconstruction:
            if stage != "track":
                worker(stage, "--project", project)
    else:
        status, absent = model_status(model)
        if absent:
            raise ValueError(status.replace("\n", " "))
        video = Path(request["video"]).resolve(strict=True)
        duration = probe(video)["duration"]
        start, end = request["start"], request["end"] or duration
        if not 0 <= start < end <= duration + 0.002 or not 4 <= round((end - start) * 30) <= 5000:
            raise ValueError("Choose a range of 4 to 5,000 frames within the video.")
        if model == "exmr":
            from mocap.exmr_options import options
            os.environ["RGB_MOCAP_EXMR_OPTIONS"] = json.dumps(options(request.get("exmr")))
        project = worker("prepare", "--project", work / "Capture", "--video", video,
                         "--start", start, "--end", end, "--motion-tool", model)
        if project is None or not project.resolve().is_relative_to((work / "Capture").resolve()):
            raise RuntimeError("The video capture workspace was not prepared.")
        for stage in MOTION_TOOLS[model].reconstruction:
            worker(stage, "--project", project)
    if request["correct"]:
        manifest_path = project / "project.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["correction"] = correction_options(request["correction"])
        atomic_json(manifest_path, manifest)
        worker("correct", "--project", project, "--result", kind)
    worker("rig", "--project", project, "--result", kind)
    write_flow_motion(project, kind, request, work / "motion_data.npz")
    print("Capture ready.", flush=True)


def run_scene(root: Path, work: Path, previous, request: dict, resource_safety: bool) -> None:
    from mocap.correction_settings import correction_options
    from mocap import paths as _mocap_paths
    from mocap.project_workspace import model_project
    from mocap.storage import atomic_json
    from mocap.video import probe

    model = request["model"]
    if model == "mamma":
        from mocap.mamma_pipeline import STAGES
        from mocap.mamma_runtime import configuration
    else:
        from mocap.prompthmr_pipeline import STAGES
        from mocap.prompthmr_runtime import configuration

    kind = "corrected_initial" if request["correct"] else "initial"
    if previous:
        project = model_project(previous / "Capture", model)
        path = project / "project.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["correction"] = correction_options(request["correction"])
        atomic_json(path, manifest)
        if request["correct"]:
            run_worker(root, _mocap_paths.worker_command("correct", "--project", str(project), "--result", kind), resource_safety)
        run_worker(root, _mocap_paths.worker_command("rig", "--project", str(project), "--result", kind), resource_safety)
    else:
        status, absent = model_status(model)
        if absent:
            raise ValueError(status.replace("\n", " "))
        configuration()
        video = Path(request["video"]).resolve(strict=True)
        job = work / (model + "-request.json")
        payload = dict(
            version=1, root=str(work / "Capture"), video=str(video),
            start=request["start"], end=request["end"] or probe(video)["duration"],
            options=dict(people=1, interaction=False),
            correction_enabled=request["correct"],
            correction=correction_options(request["correction"]),
        )
        if model == "mamma":
            from mocap.mamma_inputs import video_paths
            videos = video_paths(request.get("videos", []))
            if len(videos) < 2:
                raise ValueError("MAMMA requires at least two synchronized camera videos.")
            payload["inputs"] = [dict(id=path.stem, path=str(path), metadata=probe(path)) for path in videos]
            payload["end"] = request["end"] or min(row["metadata"]["duration"] for row in payload["inputs"])
            payload["options"] = dict(camera_mode="vggt", calibration=None, people=1, height_m=1.7)
            payload["active_camera"] = 0
        atomic_json(job, payload)
        project = None
        for stage in STAGES:
            if stage.endswith(("_prepare", "_publish")):
                code = (
                    "import sys;sys.path.insert(0,sys.argv.pop(1));"
                    "from mocap.runtime_registry import activate;"
                    "from pathlib import Path;activate(Path(sys.path[0]),'gui');"
                    f"from mocap.{model}_pipeline import main;raise SystemExit(main(sys.argv[1:]))"
                )
                arguments = [sys.executable, "-I", "-B", "-u", "-c", code, str(root), stage, "--request", str(job)]
            else:
                arguments = _mocap_paths.worker_command(stage, "--request", str(job))
            result = run_worker(root, arguments, resource_safety)
            if result is not None:
                project = result
        if project is None or not project.resolve().is_relative_to((work / "Capture").resolve()):
            raise RuntimeError(model + " did not publish a capture in this job.")
    write_flow_motion(project, kind, request, work / "motion_data.npz")
    print("Capture ready.", flush=True)


def run_capture(root: Path, request_path: Path) -> None:
    from mocap.correction_settings import correction_options
    from mocap.gemx_result import current, manifest
    from mocap.gemx_runtime import command
    from mocap.models import missing
    from mocap.project_workspace import model_project
    from mocap.storage import atomic_json
    from mocap.video import probe

    request = json.loads(request_path.read_text(encoding="utf-8-sig"))
    resource_safety = bool(request.get("resource_safety", True))
    os.environ["RGB_MOCAP_RESOURCE_SAFETY"] = "1" if resource_safety else "0"
    os.environ["RGB_MOCAP_COMPUTE_MODE"] = "low_memory" if request.get("low_memory") else "auto"
    os.environ.pop("RGB_MOCAP_EFFECTIVE_MODE", None)
    work = request_path.parent.resolve()
    previous = request.get("previous_job")
    if previous:
        previous = Path(previous).resolve()
        if previous.parent != work.parent or previous == work:
            raise ValueError("The saved Mocap job is outside this session's job folder.")
    if request.get("action") == "people":
        run_people(root, work, request, resource_safety)
        return
    if request.get("person_id") and request.get("model") not in PEOPLE_MODELS:
        raise ValueError("Person selection is available for ExMR, FlowHMR and GVHMR.")
    model = request.get("model", "gemx")
    if model == "flowhmr":
        run_flow(root, work, previous, request, resource_safety)
        return
    if model in ("prompthmr", "mamma"):
        run_scene(root, work, previous, request, resource_safety)
        return
    if model in ("exmr", "gvhmr"):
        run_standard(root, work, previous, request, resource_safety)
        return
    if previous:
        result = model_project(previous / "Capture", "gemx")
        if not current(result):
            raise ValueError("The saved capture is unavailable. Capture the video again.")
        if request["correct"]:
            state = manifest(result)
            state["correction"] = correction_options(request["correction"])
            atomic_json(result / "project.json", state)
            run_worker(root, command("gemx_correct", ["--project", result, "--result", "corrected_initial"]),
                       resource_safety)
    else:
        missing_models = missing("gemx_assets")
        if missing_models:
            raise ValueError("Missing GEM-X models: " + ", ".join(m.name for m in missing_models))
        video = Path(request["video"]).resolve(strict=True)
        duration = probe(video)["duration"]
        start = request["start"]
        end = request["end"] or duration
        if not 0 <= start < end <= duration + 0.002 or not 4 <= round((end - start) * 30) <= 1800:
            raise ValueError("Choose a video range within the clip, from 4 frames to 60 seconds.")
        worker_request = work / "capture.json"
        gemx_smooth = str(request.get("gemx_smoothing", "normal") or "normal").lower()
        if gemx_smooth not in ("off", "weak", "normal", "strong"):
            gemx_smooth = "normal"
        atomic_json(
            worker_request,
            dict(version=1, root=str(work / "Capture"), video=str(video),
                 start=start, end=end, correct=request["correct"],
                 correction=request["correction"],
                 gemx_options=dict(smoothing=gemx_smooth)),
        )
        result = run_worker(root, command("gemx_reconstruct", ["--request", worker_request]), resource_safety)
        if result is None:
            raise RuntimeError("GEM-X did not publish a capture.")
    write_motion(result, request, work / "motion_data.npz")
    print("Capture ready.", flush=True)


def download_bundle(model: str) -> None:
    from gdown.exceptions import FileURLRetrievalError
    from mocap.models import BY_KEY, download, import_model_file, manual_download_page, ready
    from mocap.paths import MODELS
    from mocap.storage import sha256

    archives = {
        **{key: ("smplx_lockedhead_20230207.zip", f"models_lockedhead/smplx/SMPLX_{gender}.npz")
           for key, gender in (("mamma_body", "NEUTRAL"), ("mamma_body_male", "MALE"),
                               ("mamma_body_female", "FEMALE"))},
        "smplh": ("smplh.tar.xz", "smplh/neutral/model.npz"),
        "smplx": ("models_smplx_v1_1.zip", "models/smplx/SMPLX_NEUTRAL.npz"),
        "mano_right": ("mano_v1_2.zip", "mano_v1_2/models/MANO_RIGHT.pkl"),
    }

    def import_provider_archive(key: str) -> bool:
        if key not in archives:
            return False
        filename, member = archives[key]
        for directory in (MODELS, MODELS / "Archives", Path.home() / "Downloads"):
            archive = directory / filename
            if not archive.is_file():
                continue
            with TemporaryDirectory(prefix="mocap-model-") as folder:
                path = Path(folder) / Path(member).name
                if key == "smplh":
                    with open_tar(archive, "r:xz") as bundle:
                        entry = next(
                            (e for e in bundle if e.isfile()
                             and e.name.removeprefix("./") in (member, "neutral/model.npz")),
                            None,
                        )
                        if entry is None:
                            raise ValueError("The SMPL-H archive does not contain smplh/neutral/model.npz.")
                        with bundle.extractfile(entry) as source, path.open("xb") as out:
                            shutil.copyfileobj(source, out)
                else:
                    with ZipFile(archive) as bundle, bundle.open(member) as source, path.open("xb") as out:
                        shutil.copyfileobj(source, out)
                import_model_file(key, path)
            return True
        return False

    archive_files = None

    def reuse_archive_file(item) -> bool:
        nonlocal archive_files
        if not item.expected_sha256:
            return False
        if archive_files is None:
            archive_files = {}
            for path in MODELS.resolve().parent.rglob("*"):
                if path.is_file():
                    archive_files.setdefault(path.name.lower(), []).append(path)
        for path in archive_files.get(item.path.name.lower(), ()):
            if (path.resolve() != item.path.resolve()
                    and path.stat().st_size >= item.minimum_bytes
                    and sha256(path) == item.expected_sha256):
                import_model_file(item.key, path)
                return True
        return False

    pending = []
    capped = []
    for key in model_keys(model):
        item = BY_KEY[key]
        if ready(item) or import_provider_archive(key) or reuse_archive_file(item):
            continue
        if item.download_url or item.drive_id:
            try:
                with open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
                    download(key)
            except FileURLRetrievalError as error:
                if "too many users" in str(error).lower():
                    capped.append(item.name)
                pending.append(item)
            except (OSError, RuntimeError, ValueError):
                pending.append(item)
        else:
            pending.append(item)
    if pending:
        webbrowser.open(manual_download_page(pending[0].key))
        if capped:
            print("Google Drive download quota reached: " + ", ".join(capped) + ". Try again later.", flush=True)
        print("Remaining: " + ", ".join(item.name for item in pending), flush=True)
    else:
        print(model_status(model)[0], flush=True)


def download_hugging_face(selection: str) -> None:
    import requests
    from mocap.models import BY_KEY, SAM_MANUAL_FILES, SAM_REV, import_model_file, ready

    token = sys.stdin.read(257).strip()
    if not re.fullmatch(r"hf_[A-Za-z0-9_]{1,253}", token):
        raise ValueError("Enter a valid Hugging Face read token.")
    if selection == "sam":
        repo = f"facebook/sam-3d-body-dinov3/resolve/{SAM_REV}"
        files = SAM_MANUAL_FILES
    elif selection == "flow_vggt":
        repo = "facebook/VGGT-Omega/resolve/main"
        files = {"flow_vggt": "vggt_omega_1b_512.pt"}
    else:
        raise ValueError(f"Unsupported Hugging Face model: {selection}")

    for key, filename in files.items():
        model = BY_KEY[key]
        if ready(model):
            continue
        model.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="hf-model-", dir=model.path.parent) as folder:
            path = Path(folder) / model.path.name
            try:
                url = f"https://huggingface.co/{repo}/{filename}"
                with requests.get(url, headers={"Authorization": "Bearer " + token},
                                  stream=True, timeout=(20, 90)) as response:
                    if response.status_code in (401, 403):
                        raise RuntimeError(
                            "Hugging Face denied access. Accept the terms on Model Access "
                            "and use a read token from that account."
                        )
                    response.raise_for_status()
                    size = 0
                    with path.open("xb") as stream:
                        for chunk in response.iter_content(8 * 1024**2):
                            size += len(chunk)
                            if size > model.minimum_bytes + 16 * 1024**2:
                                raise RuntimeError("The provider returned an unexpected model size.")
                            stream.write(chunk)
            except requests.RequestException:
                raise RuntimeError("The Hugging Face download failed. Check your connection and retry.") from None
            import_model_file(key, path)
    print("Verified: " + ("SAM 3D Body" if selection == "sam" else "VGGT-Omega"), flush=True)


def run_cli(argv) -> int:
    if len(argv) < 3:
        raise ValueError("Usage: mocap_runner.py <mocap_root> <action_or_request_json> [args...]")
    root = Path(argv[1]).resolve()
    action = argv[2]
    sys.path.insert(0, str(root))
    os.environ["RGB_MOCAP_DATA"] = str(root)
    os.environ["RGB_MOCAP_MANAGED"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["TORCH_HOME"] = str(root / "cache" / "torch")
    os.environ["HF_HOME"] = str(root / "cache" / "huggingface")
    from mocap.runtime_registry import activate
    activate(root, "gui")

    if action == "models":
        model = argv[3]
        interval = int(argv[4]) if len(argv) > 4 else 0
        hamer = bool(int(argv[5])) if len(argv) > 5 else False
        print(model_status(model, interval, hamer)[0], flush=True)
        return 0
    if action == "model_readiness":
        from mocap.motion_tools import MOTION_TOOLS
        for model in dict.fromkeys((*MOTION_TOOLS, "pear")):
            try:
                print(f"{model}={int(not model_status(model)[1])}", flush=True)
            except (ValueError, KeyError):
                continue
        return 0
    if action == "download_bundle":
        download_bundle(argv[3])
        return 0
    if action == "hf_download":
        download_hugging_face(argv[3])
        return 0
    if action == "import":
        from mocap.models import BY_KEY, import_model_file
        key = argv[3]
        if key not in ("smplh", "flow_vggt", "mano_right", "pear_geometry"):
            raise ValueError(f"Unsupported model import key: {key}")
        import_model_file(key, Path(argv[4]))
        print("Verified: " + BY_KEY[key].name, flush=True)
        return 0
    run_capture(root, Path(action))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(run_cli(sys.argv))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", flush=True)
        raise SystemExit(1)
