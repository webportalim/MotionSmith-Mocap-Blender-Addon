# SPDX-License-Identifier: GPL-3.0-or-later
"""6-model offline Video Mocap UI, Find People, and SOMA77/Target-Rig application for MotionSmith Mocap."""

import atexit
import importlib
import json
import logging
from pathlib import Path
import time
from typing import Optional

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import coords, library, mocap_bridge, mocap_runtime, mocap_setup

log = logging.getLogger("motionsmith_mocap.mocap_panel")

_bridge = mocap_bridge.MocapCaptureBridge()

_MODEL_ITEMS = [
    ("gemx", "GEM-X", "Recommended default — direct download, native SOMA77 world-space capture"),
    ("flowhmr", "FlowHMR", "Optional — whole-body capture with camera sampling & optional HaMeR hands"),
    ("exmr", "ExMR", "Optional — fast expressive whole-body capture with Find People"),
    ("gvhmr", "GVHMR", "Optional — global-coordinate body capture with Find People"),
    ("prompthmr", "PromptHMR", "Optional — prompted whole-body capture"),
    ("mamma", "MAMMA", "Optional — multi-camera synchronized capture (2+ videos)"),
]

_CAMERA_INTERVAL_ITEMS = [
    ("-1", "Off (Static Camera)", "Do not run camera tracking"),
    ("0", "Auto", "Automatic camera sampling interval"),
    ("1", "Every Frame (1)", "Highest camera tracking accuracy"),
    ("2", "Every 2 Frames", "Balanced camera tracking"),
    ("4", "Every 4 Frames", "Faster camera tracking"),
    ("8", "Every 8 Frames", "Fastest camera tracking"),
]

_PRESET_ITEMS = [
    ("weak", "Weak", "Gentler contact locking; keeps more original foot movement"),
    ("normal", "Normal", "Balanced contact locking"),
    ("strong", "Strong", "Firmer contact holds; bridges brief grounded dropouts"),
]

_GEMX_SMOOTHING_ITEMS = [
    ("off", "Off", "Raw unsmoothed GEM-X body motion"),
    ("weak", "Weak", "Light SO(3) jitter reduction while keeping sharp motion"),
    ("normal", "Normal", "Balanced SO(3) One Euro (legs/hips) + Gaussian (upper body)"),
    ("strong", "Strong", "Strongest SO(3) smoothing for shaky or noisy video"),
]

_RESOURCE_ITEMS = [
    ("auto", "Auto", "Standard GPU/RAM usage"),
    ("low_memory", "Low Memory", "Reduce VRAM/RAM footprint for smaller GPUs"),
]


def bridge() -> mocap_bridge.MocapCaptureBridge:
    return _bridge


def _animate_module() -> Optional[str]:
    op = getattr(bpy.types, "MOTIONSMITH_OT_library_import_bvh", None)
    return op.__module__.rsplit(".", 1)[0] if op else None


def _resolve_target_rig(context):
    settings = getattr(context.scene, "motionsmith_mocap_video", None)
    rig = getattr(settings, "target_rig", None) if settings else None
    if rig is not None and rig.type == "ARMATURE":
        return rig
    ms = getattr(context.scene, "motionsmith", None)
    a_rig = getattr(ms, "target_rig", None) if ms else None
    if a_rig is not None and a_rig.type == "ARMATURE":
        return a_rig
    return None


def _redraw():
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _import_bvh_standalone(context, bvh_path: Path, name: str):
    before = set(bpy.data.objects)
    bpy.ops.import_anim.bvh(
        filepath=str(bvh_path),
        axis_forward=coords.BVH_AXIS_FORWARD,
        axis_up=coords.BVH_AXIS_UP,
        global_scale=coords.BVH_TO_METERS,
        use_fps_scale=True,
        update_scene_fps=False,
        update_scene_duration=False,
    )
    created = [obj for obj in bpy.data.objects if obj not in before and obj.type == "ARMATURE"]
    if not created:
        raise RuntimeError(f"BVH import did not create an armature for {bvh_path}")
    arm = created[0]
    arm.name = name
    arm.show_in_front = True
    return arm


def apply_mocap_npz(
    context,
    npz_path: Path,
    *,
    job_dir: Path,
    model_id: str,
    title: str,
    target_rig=None,
    save_to_library: bool = True,
    library_root: Optional[Path] = None,
):
    """Convert captured SOMA77 NPZ -> BVH + meta.json, save to Mocap Library, and apply in Blender."""
    bvh_path = job_dir / "motion.bvh"
    stats = mocap_bridge.npz_to_soma77_bvh(npz_path, bvh_path, fps=30.0)
    meta = {
        "format": "motionsmith_mocap_job_v1",
        "skeleton": "somaskel77",
        "space": "kimodo_y_up_cm",
        "frames": stats["frames"],
        "fps": stats["fps"],
        "source": f"mocap_{model_id}",
        "model": model_id,
    }
    (job_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    saved_id = ""
    if save_to_library and library_root is not None:
        try:
            saved_id = library.save(library_root, str(bvh_path), title or f"Mocap_{model_id}")
        except Exception as exc:
            log.warning("[MS][Mocap] stage=LibrarySave result=FAILED error=%s", exc)

    applied_name = title or f"Mocap_{model_id}"
    anim_mod = _animate_module()

    # If Animate is installed and a Target Rig is selected, use Animate's full SOMA77 retarget pipeline
    if target_rig is not None and target_rig.type == "ARMATURE" and anim_mod:
        try:
            importer = importlib.import_module(anim_mod + ".importer")
            retarget = importlib.import_module(anim_mod + ".retarget")
            if retarget.detect(target_rig) is not None:
                soma_obj = importer.import_motion(context, bvh_path, name=f"MS_Mocap_{applied_name}")
                prev_action = target_rig.animation_data.action if target_rig.animation_data else None
                try:
                    rt_res = retarget.retarget(
                        context, soma_obj, target_rig, name=f"MS_Mocap_{applied_name}",
                    )
                    new_action = getattr(rt_res, "action", rt_res)
                    if prev_action is not None and prev_action != new_action and prev_action.users == 0:
                        prev_action.use_fake_user = True
                finally:
                    soma_action = soma_obj.animation_data.action if soma_obj.animation_data else None
                    arm_data = soma_obj.data
                    bpy.data.objects.remove(soma_obj, do_unlink=True)
                    if arm_data and arm_data.users == 0:
                        bpy.data.armatures.remove(arm_data)
                    if soma_action and soma_action.users == 0:
                        bpy.data.actions.remove(soma_action)
                return {**stats, "action": new_action.name, "target": target_rig.name, "library_id": saved_id, "bvh": str(bvh_path)}
        except Exception as exc:
            log.warning("[MS][Mocap] Animate retarget fallback to SOMA77 import: %s", exc)

    # Standalone free mode (or no Target Rig): import clean SOMA77 armature + Action directly into scene
    soma_obj = _import_bvh_standalone(context, bvh_path, f"MS_Mocap_{applied_name}")
    act = soma_obj.animation_data.action if soma_obj.animation_data else None
    return {
        **stats,
        "action": act.name if act else "",
        "target": soma_obj.name,
        "library_id": saved_id,
        "bvh": str(bvh_path),
    }


def _poll_mocap():
    job = _bridge.current_job
    if job is None:
        return None
    _bridge.poll()
    ctx = bpy.context
    settings = getattr(ctx.scene, "motionsmith_mocap_video", None)
    if settings is None:
        return None

    settings.status_message = (job.message or "Working...")[:140]
    if job.status == mocap_bridge.STATE_RUNNING:
        _redraw()
        return 0.25

    settings.is_running = False
    if job.result_handled:
        _redraw()
        return None
    job.result_handled = True

    if job.status == mocap_bridge.STATE_COMPLETED:
        if job.is_people_scan:
            settings.people.clear()
            for person in job.people:
                item = settings.people.add()
                item.person_id = person.person_id
                item.name = person.name
                item.thumbnail = person.thumbnail
                item.frames = person.frames
            settings.people_job = str(job.job_dir)
            settings.selected_person_id = job.people[0].person_id if job.people else 0
            settings.status_message = f"Found {len(job.people)} people. Choose a person and click Capture."
        elif job.motion_npz is not None and job.motion_npz.is_file():
            settings.last_job_dir = str(job.job_dir)
            settings.last_model = job.model
            target_rig = bpy.data.objects.get(job.target_rig_name) if job.target_rig_name else None
            title = settings.capture_name.strip() or (
                Path(job.video_path).stem if job.video_path else f"Mocap_{job.model}"
            )
            prefs = mocap_setup.get_prefs(ctx)
            lib_root = prefs.resolved_library_dir()
            try:
                res = apply_mocap_npz(
                    ctx,
                    job.motion_npz,
                    job_dir=job.job_dir,
                    model_id=job.model,
                    title=title,
                    target_rig=target_rig,
                    save_to_library=settings.save_to_library,
                    library_root=lib_root,
                )
                settings.last_bvh_path = res.get("bvh", "")
                settings.status_message = (
                    f"Done: {res['frames']}f -> {res['target']} ({res['root_travel_m']:.2f} m)"
                )
            except Exception as exc:
                log.exception("[MS][Mocap] stage=Apply result=FAILED")
                settings.status_message = f"Apply failed: {str(exc)[:110]}"
        else:
            settings.status_message = "Capture finished without motion_data.npz."
    elif job.status == mocap_bridge.STATE_CANCELLED:
        settings.status_message = "Capture cancelled."
    else:
        settings.status_message = f"Failed: {(job.message or 'Unknown error')[:120]}"
    _redraw()
    return None


def _ensure_poll_timer():
    if not bpy.app.timers.is_registered(_poll_mocap):
        bpy.app.timers.register(_poll_mocap, first_interval=0.2)


def _build_request(settings, *, find_people: bool = False, previous_job: str = "") -> mocap_bridge.MocapRequest:
    main_video = bpy.path.abspath(settings.video) if settings.video else ""
    extra = [bpy.path.abspath(item.path) for item in settings.extra_videos if item.path]
    videos = [v for v in (main_video, *extra) if v]
    return mocap_bridge.MocapRequest(
        video=main_video,
        videos=videos,
        model=settings.model,
        start=settings.clip_start,
        end=settings.clip_end,
        correct=settings.correction,
        foot_lock=settings.foot_lock,
        hand_lock=settings.hand_lock,
        auto_floor=settings.auto_floor,
        floor_height=settings.floor_height,
        pelvis_offset=settings.pelvis_offset,
        multi_level=settings.multi_level,
        preset=settings.correction_preset,
        gemx_smoothing=settings.gemx_smoothing,
        exmr_static_camera=settings.exmr_static_camera,
        exmr_smooth_motion=settings.exmr_smooth_motion,
        camera_interval=int(settings.camera_interval),
        fast_sam=settings.fast_sam,
        adaptive_batching=settings.adaptive_batching,
        gpu_hand_crops=settings.gpu_hand_crops,
        sparse_hands=settings.sparse_hands,
        hamer=settings.hamer,
        refine_camera=settings.refine_camera,
        low_memory=(settings.resource_mode == "low_memory"),
        resource_safety=settings.resource_safety,
        previous_job=previous_job,
        person_id=settings.selected_person_id if (not find_people and not previous_job) else 0,
        people_job=settings.people_job if (not find_people and not previous_job) else "",
        find_people=find_people,
    )


def _start_mocap_job(operator, context, *, find_people: bool = False, previous_job: str = ""):
    if _bridge.is_busy:
        operator.report({"ERROR"}, "A Video Mocap job is already running.")
        return {"CANCELLED"}
    prefs = mocap_setup.get_prefs(context)
    paths = prefs.mocap_video_paths()
    problems = mocap_runtime.validate(paths, label="Video Mocap")
    if problems:
        operator.report({"ERROR"}, problems[0])
        return {"CANCELLED"}
    settings = context.scene.motionsmith_mocap_video
    if not previous_job and not settings.video:
        operator.report({"ERROR"}, "Choose a video file first.")
        return {"CANCELLED"}
    req = _build_request(settings, find_people=find_people, previous_job=previous_job)
    if req.model == "mamma" and not previous_job and len(req.videos) < 2:
        operator.report({"ERROR"}, "MAMMA requires at least two synchronized camera videos.")
        return {"CANCELLED"}

    work_root = prefs.resolved_output_dir() / "mocap_jobs"
    target_rig = _resolve_target_rig(context)
    try:
        job = _bridge.start(
            paths=paths,
            work_root=work_root,
            request=req,
            target_rig_name=target_rig.name if target_rig else "",
        )
    except RuntimeError as exc:
        operator.report({"ERROR"}, str(exc))
        return {"CANCELLED"}

    settings.is_running = True
    settings.status_message = "Finding people..." if find_people else (
        "Applying motion correction..." if previous_job else f"Capturing with {mocap_runtime.MODEL_LABELS.get(req.model, req.model)}..."
    )
    _ensure_poll_timer()
    _redraw()
    operator.report({"INFO"}, f"Started Mocap job {job.job_id}")
    return {"FINISHED"}


class MOCAP_VideoItem(bpy.types.PropertyGroup):
    path: StringProperty(name="Camera Video", subtype="FILE_PATH")


class MOCAP_PersonItem(bpy.types.PropertyGroup):
    person_id: IntProperty(name="ID")
    name: StringProperty(name="Name")
    thumbnail: StringProperty(name="Thumbnail")
    frames: IntProperty(name="Frames")


class MOCAP_VideoSettings(bpy.types.PropertyGroup):
    target_rig: PointerProperty(
        name="Target Rig",
        type=bpy.types.Object,
        poll=lambda _self, obj: obj.type == "ARMATURE",
        description="Optional character armature to retarget onto (uses MotionSmith Animate when installed)",
    )
    video: StringProperty(name="Video", subtype="FILE_PATH", description="Primary input video file")
    capture_name: StringProperty(name="Capture Name", description="Optional name for saved motion")
    extra_videos: CollectionProperty(type=MOCAP_VideoItem)
    model: EnumProperty(name="AI Motion Model", items=_MODEL_ITEMS, default="gemx")
    clip_start: FloatProperty(name="Start (s)", default=0.0, min=0.0, max=86400.0)
    clip_end: FloatProperty(name="End (s, 0=end)", default=0.0, min=0.0, max=86400.0)
    exmr_static_camera: BoolProperty(name="Static Camera", default=True)
    exmr_smooth_motion: BoolProperty(name="Smooth Motion", default=True)
    fast_sam: BoolProperty(name="Fast SAM", default=True)
    adaptive_batching: BoolProperty(name="Adaptive Batching", default=True)
    gpu_hand_crops: BoolProperty(name="GPU Hand Crops", default=True)
    sparse_hands: BoolProperty(name="4-Frame Hand Sampling", default=True)
    hamer: BoolProperty(name="HaMeR Finger Refinement", default=False)
    camera_interval: EnumProperty(name="Camera Sampling", items=_CAMERA_INTERVAL_ITEMS, default="0")
    refine_camera: BoolProperty(name="Refine Camera Rotation", default=False)
    correction: BoolProperty(name="Motion Correction", default=True)
    foot_lock: BoolProperty(name="Foot Lock", default=True)
    hand_lock: BoolProperty(name="Hand Lock", default=False)
    multi_level: BoolProperty(name="Multi-Level Contacts", default=False)
    auto_floor: BoolProperty(name="Auto Floor Height", default=True)
    floor_height: FloatProperty(name="Floor Height (m)", default=0.0, min=-100.0, max=100.0)
    pelvis_offset: FloatProperty(name="Pelvis Offset (m)", default=0.0, min=-0.25, max=0.25)
    correction_preset: EnumProperty(name="Lock Preset", items=_PRESET_ITEMS, default="normal")
    gemx_smoothing: EnumProperty(
        name="Motion Smoothing",
        items=_GEMX_SMOOTHING_ITEMS,
        default="normal",
        description="Reduce frame-to-frame jitter in GEM-X motion (SO(3) One Euro on legs/pelvis, Gaussian on upper body)",
    )
    resource_mode: EnumProperty(name="Resource Mode", items=_RESOURCE_ITEMS, default="auto")
    resource_safety: BoolProperty(name="Resource Safety", default=True)
    save_to_library: BoolProperty(name="Save to Mocap Library", default=True)
    people: CollectionProperty(type=MOCAP_PersonItem)
    selected_person_id: IntProperty(name="Selected Person ID", default=0, min=0)
    people_job: StringProperty(name="People Job Dir", default="")
    is_running: BoolProperty(name="Running", default=False, options={"SKIP_SAVE"})
    status_message: StringProperty(name="Status", default="Choose a video and press Capture.", options={"SKIP_SAVE"})
    last_job_dir: StringProperty(name="Last Job Dir", default="")
    last_bvh_path: StringProperty(name="Last BVH Path", default="")
    last_model: StringProperty(name="Last Model", default="")
    show_correction: BoolProperty(name="Motion Correction", default=False)


class MOCAP_OT_video_add_cam(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.video_add_cam"
    bl_label = "Add Camera Video"
    bl_options = {"INTERNAL"}

    def execute(self, context):
        context.scene.motionsmith_mocap_video.extra_videos.add()
        return {"FINISHED"}


class MOCAP_OT_video_remove_cam(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.video_remove_cam"
    bl_label = "Remove Camera Video"
    bl_options = {"INTERNAL"}

    index: IntProperty(default=0, options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        items = context.scene.motionsmith_mocap_video.extra_videos
        if 0 <= self.index < len(items):
            items.remove(self.index)
        return {"FINISHED"}


class MOCAP_OT_video_find_people(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.video_find_people"
    bl_label = "Find People"
    bl_description = "Detect and track people in the selected video range (ExMR, FlowHMR, GVHMR)"

    @classmethod
    def poll(cls, context):
        settings = getattr(context.scene, "motionsmith_mocap_video", None)
        if not settings or settings.is_running or _bridge.is_busy:
            return False
        return settings.model in mocap_runtime.PEOPLE_MODELS and bool(settings.video)

    def execute(self, context):
        return _start_mocap_job(self, context, find_people=True)


class MOCAP_OT_video_pick_person(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.video_pick_person"
    bl_label = "Select Person"
    bl_options = {"INTERNAL"}

    person_id: IntProperty(default=0, options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        context.scene.motionsmith_mocap_video.selected_person_id = self.person_id
        return {"FINISHED"}


class MOCAP_OT_video_capture(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.video_capture"
    bl_label = "Capture Video"
    bl_description = "Reconstruct 3D motion from the selected video"

    @classmethod
    def poll(cls, context):
        settings = getattr(context.scene, "motionsmith_mocap_video", None)
        if not settings or settings.is_running or _bridge.is_busy:
            return False
        return bool(settings.video)

    def execute(self, context):
        return _start_mocap_job(self, context, find_people=False, previous_job="")


class MOCAP_OT_video_apply_correction(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.video_apply_correction"
    bl_label = "Apply Correction"
    bl_description = "Re-run Motion Correction on the last captured job without redoing 3D reconstruction"

    @classmethod
    def poll(cls, context):
        settings = getattr(context.scene, "motionsmith_mocap_video", None)
        if not settings or settings.is_running or _bridge.is_busy:
            return False
        return bool(settings.last_job_dir and Path(settings.last_job_dir).is_dir() and settings.last_model == settings.model)

    def execute(self, context):
        settings = context.scene.motionsmith_mocap_video
        return _start_mocap_job(self, context, find_people=False, previous_job=settings.last_job_dir)


class MOCAP_OT_video_cancel(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.video_cancel"
    bl_label = "Cancel Capture"
    bl_description = "Cancel the running Video Mocap subprocess and clean up child processes"

    @classmethod
    def poll(cls, context):
        settings = getattr(context.scene, "motionsmith_mocap_video", None)
        return _bridge.is_busy or bool(settings and settings.is_running)

    def execute(self, context):
        _bridge.cancel()
        settings = getattr(context.scene, "motionsmith_mocap_video", None)
        if settings:
            settings.is_running = False
            settings.status_message = "Capture cancelled."
        if bpy.app.timers.is_registered(_poll_mocap):
            bpy.app.timers.unregister(_poll_mocap)
        _redraw()
        self.report({"WARNING"}, "Video Mocap capture cancelled.")
        return {"FINISHED"}


def draw_video_mocap_ui(layout, context, *, embedded: bool = False) -> None:
    """Draw the 6-model Video Mocap interface (used by both Mocap panel and Animate's Mocap tab)."""
    mocap_setup.schedule_initial_check()
    settings = context.scene.motionsmith_mocap_video
    prefs = mocap_setup.get_prefs(context)
    paths = prefs.mocap_video_paths()
    problems = mocap_runtime.validate(paths, label="Video Mocap")

    if embedded:
        hdr = layout.row(align=True)
        hdr.label(text="MotionSmith Mocap (Free)", icon="FILE_MOVIE")
        hdr.operator("motionsmith_mocap.preferences", text="Mocap Prefs", icon="PREFERENCES")

    # Runtime & model status
    sbox = layout.box()
    row = sbox.row(align=True)
    row.label(
        text="Video Runtime: Ready" if not problems else "Video Runtime: Missing",
        icon="CHECKMARK" if not problems else "ERROR",
    )
    row.operator("motionsmith_mocap.check_models", text="Check", icon="FILE_REFRESH")
    if problems:
        sbox.label(text="Install runtime or set folder in Mocap Preferences", icon="INFO")
        sbox.operator("wm.url_open", text="Download Mocap Runtime", icon="URL").url = (
            mocap_runtime.MOCAP_DOCS_URL
        )
    else:
        readiness = mocap_setup.task().readiness
        if settings.model == "gemx" and readiness.get("gemx") is False:
            sbox.operator("motionsmith_mocap.download_gemx", text="Download GEM-X", icon="IMPORT")
        elif settings.model != "gemx" and readiness.get(settings.model) is False:
            sbox.operator("wm.url_open", text="Optional Models Guide", icon="URL").url = (
                mocap_runtime.OPTIONAL_MODELS_GUIDE_URL
            )

    # Target Rig
    tbox = layout.box()
    tcol = tbox.column(align=True)
    tcol.prop(settings, "target_rig", text="Target Rig")
    resolved_rig = _resolve_target_rig(context)
    if resolved_rig is not None and settings.target_rig is None:
        tcol.label(text=f"Using Animate Target: {resolved_rig.name}", icon="ARMATURE_DATA")
    elif resolved_rig is None:
        tcol.label(text="No Target Rig: imports SOMA77 armature directly", icon="INFO")

    # Video & Model
    vbox = layout.box()
    col = vbox.column(align=True)
    col.enabled = not settings.is_running
    col.prop(settings, "video", text="Video")
    col.prop(settings, "capture_name", text="Name")
    if settings.model == "mamma":
        for idx, item in enumerate(settings.extra_videos):
            erow = col.row(align=True)
            erow.prop(item, "path", text=f"Cam {idx + 2}")
            op = erow.operator("motionsmith_mocap.video_remove_cam", text="", icon="X")
            op.index = idx
        col.operator("motionsmith_mocap.video_add_cam", text="Add Camera Video", icon="ADD")

    col.separator()
    col.prop(settings, "model", text="Model")
    rrow = col.row(align=True)
    rrow.prop(settings, "clip_start")
    rrow.prop(settings, "clip_end")

    # Model-specific options
    if settings.model == "gemx":
        mbox = layout.box()
        mbox.enabled = not settings.is_running
        mbox.label(text="GEM-X Settings", icon="PREFERENCES")
        mbox.prop(settings, "gemx_smoothing")
    elif settings.model == "exmr":
        mbox = layout.box()
        mbox.enabled = not settings.is_running
        mbox.label(text="ExMR Settings", icon="PREFERENCES")
        mbox.prop(settings, "exmr_static_camera")
        mbox.prop(settings, "exmr_smooth_motion")
    elif settings.model == "flowhmr":
        mbox = layout.box()
        mbox.enabled = not settings.is_running
        mbox.label(text="FlowHMR Settings", icon="PREFERENCES")
        mbox.prop(settings, "camera_interval")
        mbox.prop(settings, "refine_camera")
        mbox.prop(settings, "fast_sam")
        mbox.prop(settings, "adaptive_batching")
        mbox.prop(settings, "gpu_hand_crops")
        mbox.prop(settings, "sparse_hands")
        mbox.prop(settings, "hamer")

    # Find People
    if settings.model in mocap_runtime.PEOPLE_MODELS:
        pbox = layout.box()
        prow = pbox.row(align=True)
        prow.operator("motionsmith_mocap.video_find_people", text="Find People", icon="COMMUNITY")
        if settings.selected_person_id > 0:
            prow.label(text=f"Person #{settings.selected_person_id}")
        for person in settings.people:
            b = pbox.row(align=True)
            selected = (person.person_id == settings.selected_person_id)
            op = b.operator(
                "motionsmith_mocap.video_pick_person",
                text=f"{person.name} ({person.frames}f)",
                icon="CHECKMARK" if selected else "USER",
                depress=selected,
            )
            op.person_id = person.person_id

    # Motion Correction (collapsible)
    cbox = layout.box()
    crow = cbox.row(align=True)
    crow.prop(
        settings, "show_correction",
        icon="TRIA_DOWN" if settings.show_correction else "TRIA_RIGHT",
        emboss=False,
    )
    crow.prop(settings, "correction", text="")
    if settings.show_correction:
        ccol = cbox.column(align=True)
        ccol.enabled = settings.correction and not settings.is_running
        ccol.prop(settings, "foot_lock")
        ccol.prop(settings, "hand_lock")
        ccol.prop(settings, "multi_level")
        ccol.prop(settings, "auto_floor")
        if not settings.auto_floor:
            ccol.prop(settings, "floor_height")
        ccol.prop(settings, "pelvis_offset")
        ccol.prop(settings, "correction_preset")

    # Resource & Output
    obox = layout.box()
    ocol = obox.column(align=True)
    ocol.enabled = not settings.is_running
    ocol.prop(settings, "resource_mode")
    ocol.prop(settings, "resource_safety")
    ocol.prop(settings, "save_to_library")

    # Actions
    abox = layout.box()
    arow = abox.row(align=True)
    arow.scale_y = 1.3
    if settings.is_running or _bridge.is_busy:
        arow.operator("motionsmith_mocap.video_cancel", text="Cancel Capture", icon="CANCEL")
    else:
        arow.operator("motionsmith_mocap.video_capture", text="Capture Video", icon="PLAY")
        if settings.last_job_dir and settings.last_model == settings.model:
            arow.operator("motionsmith_mocap.video_apply_correction", text="Apply Correction", icon="MODIFIER")

    if settings.last_bvh_path and Path(settings.last_bvh_path).is_file() and not settings.is_running:
        if _animate_module() is not None:
            op_send = abox.operator("motionsmith_mocap.send_to_animate", text="Add to Animate Library", icon="IMPORT")
            op_send.filepath = settings.last_bvh_path
            op_send.motion_name = settings.capture_name.strip() or Path(settings.last_bvh_path).parent.name

    if settings.status_message:
        abox.label(text=settings.status_message[:140], icon="TIME" if settings.is_running else "INFO")


def _cleanup_on_exit():
    try:
        _bridge.cancel()
    except Exception:
        pass


_CLASSES = (
    MOCAP_VideoItem,
    MOCAP_PersonItem,
    MOCAP_VideoSettings,
    MOCAP_OT_video_add_cam,
    MOCAP_OT_video_remove_cam,
    MOCAP_OT_video_find_people,
    MOCAP_OT_video_pick_person,
    MOCAP_OT_video_capture,
    MOCAP_OT_video_apply_correction,
    MOCAP_OT_video_cancel,
)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(_CLASSES)


def register():
    _register_classes()
    bpy.types.Scene.motionsmith_mocap_video = PointerProperty(type=MOCAP_VideoSettings)
    atexit.register(_cleanup_on_exit)


def unregister():
    try:
        atexit.unregister(_cleanup_on_exit)
    except Exception:
        pass
    if bpy.app.timers.is_registered(_poll_mocap):
        bpy.app.timers.unregister(_poll_mocap)
    _bridge.cancel()
    if hasattr(bpy.types.Scene, "motionsmith_mocap_video"):
        del bpy.types.Scene.motionsmith_mocap_video
    _unregister_classes()
