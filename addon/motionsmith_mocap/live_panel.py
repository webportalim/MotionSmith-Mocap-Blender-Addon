# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone Live Link / Live Camera (PEAR) UI, 60 Hz timer, and Take Recording for MotionSmith Mocap."""

import atexit
import logging
import secrets
import time
from typing import Optional

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from . import live_link, live_retarget, mocap_runtime, mocap_setup

log = logging.getLogger("motionsmith_mocap.live_panel")

_server = live_link.LiveLinkServer()
_external = live_link.ExternalBoneStreamClient()
_process = live_link.LiveCameraProcess()
_session: Optional[live_retarget.LiveRetargetSession] = None
_recorder = live_retarget.LiveTakeRecorder()
_mode_active: str = ""  # "" | "CAMERA" | "EXTERNAL"
_last_action_applied = None
_last_slot_applied = None

_SOURCE_ITEMS = [
    ("WEBCAM", "PC Webcam", "Local webcam via PEAR Live Camera"),
    ("ANDROID", "Android IP Camera", "IP camera HTTP/RTSP stream via PEAR Live Camera"),
    ("EXTERNAL", "RGB MoCap Desktop Stream", "Connect to standalone RGB MoCap app on 127.0.0.1:49168"),
]


def is_active() -> bool:
    return bool(_mode_active)


def _redraw():
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _resolve_target_rig(context):
    settings = getattr(context.scene, "motionsmith_mocap_live", None)
    rig = getattr(settings, "target_rig", None) if settings else None
    if rig is not None and rig.type == "ARMATURE":
        return rig
    ms = getattr(context.scene, "motionsmith", None)
    a_rig = getattr(ms, "target_rig", None) if ms else None
    if a_rig is not None and a_rig.type == "ARMATURE":
        return a_rig
    return None


def _on_smoothing_changed(self, _context):
    if _mode_active == "CAMERA":
        _server.set_smoothing(self.smoothing)


def _stop_live(reason: str = "Live stream stopped.", keep_action=None, keep_slot=None):
    global _session, _mode_active
    if bpy.app.timers.is_registered(_poll_live):
        bpy.app.timers.unregister(_poll_live)
    _process.stop()
    _server.stop()
    _external.close()
    if _session is not None:
        _session.stop(keep_action=keep_action, keep_slot=keep_slot)
        _session = None
    _recorder.recording = False
    _mode_active = ""
    scene = getattr(bpy.context, "scene", None)
    settings = getattr(scene, "motionsmith_mocap_live", None) if scene else None
    if settings is not None:
        settings.is_streaming = False
        settings.is_recording = False
        settings.status_message = reason[:140]
    _redraw()


def _poll_live():
    global _session
    if not _mode_active:
        return None
    ctx = bpy.context
    scene = getattr(ctx, "scene", None)
    settings = getattr(scene, "motionsmith_mocap_live", None) if scene else None
    if settings is None:
        _stop_live("Scene unavailable.")
        return None

    now = time.monotonic()
    actor = None
    pose = None

    if _mode_active == "CAMERA":
        _process.poll_output()
        _server.poll(now)
        if _server.error:
            _stop_live(f"Stopped: {_server.error}")
            return None
        if _process.exit_code is not None and not _process.running:
            msg = _process.last_line or f"Live camera exited (code {_process.exit_code})."
            _stop_live(f"Stopped: {msg}")
            return None
        actor = next(iter(_server.actors.values()), None)
        if actor is None:
            settings.status_message = (_process.last_line or "Waiting for PEAR Live Camera...")[:140]
            return 1.0 / 30.0
        pose = _server.interpolated_pose(actor.subject, now)
    elif _mode_active == "EXTERNAL":
        _external.poll(now)
        if not _external.connected:
            msg = _external.error or "External RGB MoCap stream disconnected."
            _stop_live(msg)
            return None
        actor = next(iter(_external.actors.values()), None)
        if actor is None:
            settings.status_message = "Connected to RGB MoCap stream; waiting for pose..."
            return 1.0 / 30.0
        pose = _external.interpolated_pose(actor.subject, now)

    if actor is not None and pose is not None:
        if _session is None:
            _session = live_retarget.LiveRetargetSession(target=_resolve_target_rig(ctx))
        try:
            _session.apply_pose(
                ctx, actor, pose,
                apply_face=settings.apply_face_shapes,
                apply_fingers=settings.apply_fingers,
            )
            if _recorder.recording and _session.active_target is not None:
                _recorder.sample(_session.active_target, actor, pose, now=now)
                settings.status_message = f"Recording: {_recorder.frame_count} frames ({actor.subject})"
            else:
                tgt_name = _session.active_target.name if _session.active_target else "None"
                settings.status_message = f"Live -> {tgt_name} (frame {actor.frame})"
        except Exception as exc:
            log.exception("[MS][Live] stage=ApplyPose result=FAILED")
            _stop_live(f"Live retarget error: {exc}")
            return None
        _redraw()

    return 1.0 / 60.0


class MOCAP_LiveSettings(bpy.types.PropertyGroup):
    target_rig: PointerProperty(
        name="Target Rig",
        type=bpy.types.Object,
        poll=lambda _self, obj: obj.type == "ARMATURE",
        description="Character rig to drive live (Mixamo, Rigify, Quick Rig, or Animate profile). Empty creates MS_Live_Stream",
    )
    source_mode: EnumProperty(name="Source", items=_SOURCE_ITEMS, default="WEBCAM")
    camera_index: IntProperty(name="PC Camera Index", default=0, min=0, max=15)
    android_url: StringProperty(
        name="Android URL",
        default="",
        description="HTTP or RTSP camera stream URL with explicit port (e.g. http://192.168.1.20:8080/video)",
    )
    external_port: IntProperty(name="Stream Port", default=live_link.DEFAULT_EXTERNAL_PORT, min=1024, max=65535)
    smoothing: FloatProperty(
        name="Smoothing",
        default=50.0,
        min=1.0,
        max=100.0,
        precision=1,
        description="Higher removes more jitter but adds lag; adjustable live while streaming",
        update=_on_smoothing_changed,
    )
    save_to_library: BoolProperty(
        name="Save Take to Mocap Library",
        default=True,
        description="Also save recorded live takes as SOMA77 packages in Mocap Library",
    )
    apply_fingers: BoolProperty(
        name="Track Fingers",
        default=True,
        description="Drive finger bones using anatomical palm calibration (disable when camera is far away)",
    )
    apply_face_shapes: BoolProperty(
        name="Apply ARKit Face Shapes",
        default=True,
        description="Drive matching ARKit 52 shape keys when face weights are streamed",
    )
    is_streaming: BoolProperty(name="Streaming", default=False, options={"SKIP_SAVE"})
    is_recording: BoolProperty(name="Recording", default=False, options={"SKIP_SAVE"})
    status_message: StringProperty(name="Status", default="Ready. Press Start Live to stream.", options={"SKIP_SAVE"})


class MOCAP_OT_live_start(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.live_start"
    bl_label = "Start Live"
    bl_description = "Start PEAR Live Camera or connect to an external RGB MoCap BoneStream"

    @classmethod
    def poll(cls, context):
        return not is_active()

    def execute(self, context):
        global _session, _mode_active
        settings = context.scene.motionsmith_mocap_live
        target_rig = _resolve_target_rig(context)

        if settings.source_mode == "EXTERNAL":
            try:
                _external.connect(port=settings.external_port)
            except OSError as exc:
                self.report({"ERROR"}, f"Could not connect to 127.0.0.1:{settings.external_port}: {exc}")
                return {"CANCELLED"}
            _session = live_retarget.LiveRetargetSession(target=target_rig)
            _mode_active = "EXTERNAL"
            settings.is_streaming = True
            settings.status_message = f"Connected to RGB MoCap stream (port {settings.external_port})."
            bpy.app.timers.register(_poll_live, first_interval=1.0 / 60.0)
            _redraw()
            return {"FINISHED"}

        if settings.source_mode == "ANDROID":
            if not bpy.app.online_access:
                self.report({"ERROR"}, "Online access is off: enable Preferences > System > Network for IP camera")
                return {"CANCELLED"}
            try:
                cam_value = live_link.validate_android_url(settings.android_url)
            except ValueError as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            cam_kind = "network"
        else:
            cam_kind = "webcam"
            cam_value = str(int(settings.camera_index))

        prefs = mocap_setup.get_prefs(context)
        paths = prefs.mocap_live_paths()
        problems = mocap_runtime.validate(paths, label="Live Link")
        if problems:
            self.report({"ERROR"}, problems[0])
            return {"CANCELLED"}

        try:
            port, token = _server.start()
            _server.set_smoothing(settings.smoothing)
        except OSError as exc:
            self.report({"ERROR"}, f"Could not open local Live Link listener: {exc}")
            return {"CANCELLED"}

        actor_id = secrets.token_hex(32)
        cmd = live_link.live_camera_command(paths, actor_id, port, cam_kind, cam_value)
        try:
            _process.start(cmd, cwd=paths.root, token=token)
        except Exception as exc:
            _server.stop()
            self.report({"ERROR"}, f"Could not start PEAR Live Camera: {exc}")
            return {"CANCELLED"}

        _session = live_retarget.LiveRetargetSession(target=target_rig)
        _mode_active = "CAMERA"
        settings.is_streaming = True
        settings.status_message = "Starting PEAR Live Camera..."
        bpy.app.timers.register(_poll_live, first_interval=1.0 / 60.0)
        _redraw()
        self.report({"INFO"}, "Live Camera started.")
        return {"FINISHED"}


class MOCAP_OT_live_stop(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.live_stop"
    bl_label = "Stop Live"
    bl_description = "Stop Live Camera / stream and restore the Target Rig's previous Action and NLA state"

    @classmethod
    def poll(cls, context):
        return is_active()

    def execute(self, context):
        global _last_action_applied, _last_slot_applied
        keep_act, keep_slot = _last_action_applied, _last_slot_applied
        _last_action_applied = None
        _last_slot_applied = None
        _stop_live("Live stream stopped.", keep_action=keep_act, keep_slot=keep_slot)
        self.report({"INFO"}, "Live stream stopped.")
        return {"FINISHED"}


class MOCAP_OT_live_relevel(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.live_relevel"
    bl_label = "Re-Level"
    bl_description = "Reset upright gravity leveling while standing or sitting straight"

    @classmethod
    def poll(cls, context):
        return is_active() and _mode_active == "CAMERA"

    def execute(self, context):
        _server.send_relevel()
        settings = getattr(context.scene, "motionsmith_mocap_live", None)
        if settings is not None:
            settings.status_message = "Re-leveling upright orientation..."
        self.report({"INFO"}, "Re-leveling upright orientation...")
        _redraw()
        return {"FINISHED"}


class MOCAP_OT_live_record_toggle(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.live_record_toggle"
    bl_label = "Record Take"
    bl_description = "Record live performance into a native slotted Action (and optionally Mocap Library)"

    @classmethod
    def poll(cls, context):
        return is_active() and _session is not None and _session.active_target is not None

    def execute(self, context):
        global _last_action_applied, _last_slot_applied
        settings = context.scene.motionsmith_mocap_live
        target = _session.active_target
        if not _recorder.recording:
            tracked = [bm.control for bm in _session._bone_maps] if _session._bone_maps else None
            _recorder.start(target, tracked_bones=tracked)
            settings.is_recording = True
            settings.status_message = f"Recording live take on {target.name}..."
            _redraw()
            return {"FINISHED"}

        take_name = f"LiveTake_{target.name}_{int(time.time()) % 100000}"
        prefs = mocap_setup.get_prefs(context)
        try:
            action, slot, stats = _recorder.finish(
                context,
                target,
                action_name=take_name,
                library_root=prefs.resolved_library_dir(),
                output_root=prefs.resolved_output_dir() / "live_takes",
                save_to_library=settings.save_to_library,
            )
            _last_action_applied = action
            _last_slot_applied = slot
            settings.is_recording = False
            settings.status_message = (
                f"Saved take '{action.name}' ({stats['frames']}f, {stats['duration_s']:.2f}s)"
            )
            self.report({"INFO"}, settings.status_message)
        except Exception as exc:
            settings.is_recording = False
            settings.status_message = f"Record failed: {str(exc)[:90]}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _redraw()
        return {"FINISHED"}


def draw_live_link_ui(layout, context, *, embedded: bool = False) -> None:
    """Draw the PEAR Live Link interface (used by both Mocap panel and Animate's Live tab)."""
    mocap_setup.schedule_initial_check()
    settings = context.scene.motionsmith_mocap_live
    prefs = mocap_setup.get_prefs(context)
    paths = prefs.mocap_live_paths()
    problems = mocap_runtime.validate(paths, label="Live Link")

    if embedded:
        hdr = layout.row(align=True)
        hdr.label(text="MotionSmith Live Link (Free)", icon="CAMERA_DATA")
        hdr.operator("motionsmith_mocap.preferences", text="Mocap Prefs", icon="PREFERENCES")

    # Runtime & PEAR readiness
    sbox = layout.box()
    row = sbox.row(align=True)
    row.label(
        text="Live Runtime: Ready" if not problems else "Live Runtime: Missing",
        icon="CHECKMARK" if not problems else "ERROR",
    )
    row.operator("motionsmith_mocap.check_models", text="Check", icon="FILE_REFRESH")
    if problems:
        sbox.operator("wm.url_open", text="Download Mocap Runtime", icon="URL").url = (
            mocap_runtime.MOCAP_DOCS_URL
        )
    else:
        pear_ready = mocap_setup.task().readiness.get("pear")
        if pear_ready is False:
            sbox.operator("wm.url_open", text="Live Link Setup Guide", icon="URL").url = (
                mocap_runtime.LIVE_LINK_SETUP_URL
            )

    # Target rig
    tbox = layout.box()
    tcol = tbox.column(align=True)
    tcol.enabled = not is_active()
    tcol.prop(settings, "target_rig", text="Target Rig")
    resolved_rig = _resolve_target_rig(context)
    if resolved_rig is not None and settings.target_rig is None:
        tcol.label(text=f"Using Animate Target: {resolved_rig.name}", icon="ARMATURE_DATA")
    elif resolved_rig is None:
        tcol.label(text="No Target Rig: creates MS_Live_Stream armature", icon="INFO")

    # Source selection
    cbox = layout.box()
    col = cbox.column(align=True)
    col.enabled = not is_active()
    col.prop(settings, "source_mode", text="Source")
    if settings.source_mode == "WEBCAM":
        col.prop(settings, "camera_index")
    elif settings.source_mode == "ANDROID":
        col.prop(settings, "android_url", text="URL")
    else:
        col.prop(settings, "external_port")

    # Live controls
    fbox = layout.box()
    fbox.prop(settings, "smoothing", slider=True)
    fbox.prop(settings, "apply_fingers")
    fbox.prop(settings, "apply_face_shapes")
    fbox.prop(settings, "save_to_library")

    # Action buttons
    abox = layout.box()
    row = abox.row(align=True)
    row.scale_y = 1.3
    if not is_active():
        row.operator("motionsmith_mocap.live_start", text="Start Live", icon="PLAY")
    else:
        row.operator("motionsmith_mocap.live_stop", text="Stop Live", icon="CANCEL")
        rec_label = "Stop Record" if settings.is_recording else "Record Take"
        rec_icon = "SNAP_FACE" if settings.is_recording else "REC"
        row.operator(
            "motionsmith_mocap.live_record_toggle",
            text=rec_label,
            icon=rec_icon,
            depress=settings.is_recording,
        )
        if _mode_active == "CAMERA":
            r2 = abox.row(align=True)
            r2.operator("motionsmith_mocap.live_relevel", text="Re-Level Upright", icon="ORIENTATION_GLOBAL")

    if settings.status_message:
        abox.label(
            text=settings.status_message[:140],
            icon="REC" if settings.is_recording else ("PLAY" if is_active() else "INFO"),
        )


def _cleanup_on_exit():
    # Pure OS/socket teardown only: never touch bpy.context or bpy.data during WM_exit_ex atexit.
    for fn in (_process.stop, _server.stop, _external.close):
        try:
            fn()
        except Exception:
            pass


_CLASSES = (
    MOCAP_LiveSettings,
    MOCAP_OT_live_start,
    MOCAP_OT_live_stop,
    MOCAP_OT_live_relevel,
    MOCAP_OT_live_record_toggle,
)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(_CLASSES)


def register():
    _register_classes()
    bpy.types.Scene.motionsmith_mocap_live = PointerProperty(type=MOCAP_LiveSettings)
    atexit.register(_cleanup_on_exit)


def unregister():
    try:
        atexit.unregister(_cleanup_on_exit)
    except Exception:
        pass
    _stop_live("Add-on unregistered.")
    if hasattr(bpy.types.Scene, "motionsmith_mocap_live"):
        del bpy.types.Scene.motionsmith_mocap_live
    _unregister_classes()
