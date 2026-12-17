# SPDX-License-Identifier: GPL-3.0-or-later
"""Model readiness check and direct GEM-X download operators for MotionSmith Mocap."""

import logging

import bpy
from bpy.props import BoolProperty, IntProperty, StringProperty

from . import mocap_runtime

log = logging.getLogger("motionsmith_mocap.mocap_setup")

_task = mocap_runtime.MocapModelTask()
_initial_check_scheduled = False


def task() -> mocap_runtime.MocapModelTask:
    return _task


def get_prefs(context=None):
    ctx = context or bpy.context
    return ctx.preferences.addons[__package__].preferences


def _redraw():
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type in ("PREFERENCES", "VIEW_3D"):
                area.tag_redraw()


def _poll_task():
    _task.poll()
    _redraw()
    if _task.running:
        return 0.2
    return None


def _ensure_timer():
    if not bpy.app.timers.is_registered(_poll_task):
        bpy.app.timers.register(_poll_task, first_interval=0.1)


def readiness_steps(prefs):
    v_paths = prefs.mocap_video_paths()
    l_paths = prefs.mocap_live_paths()
    steps = []
    if not mocap_runtime.validate(v_paths, label="Video Mocap"):
        steps.append((
            mocap_runtime.model_action_command(v_paths, "model_readiness"),
            v_paths.root,
            mocap_runtime.OFFLINE_MODEL_KEYS,
        ))
    if not mocap_runtime.validate(l_paths, label="Live Link"):
        steps.append((
            mocap_runtime.model_action_command(l_paths, "model_readiness"),
            l_paths.root,
            mocap_runtime.REQUIRED_LIVE_MODELS,
        ))
    return steps, v_paths, l_paths


def schedule_initial_check() -> None:
    """Trigger one automatic readiness check in GUI mode so GEM-X and PEAR show Ready immediately."""
    global _initial_check_scheduled
    if _initial_check_scheduled or bpy.app.background or _task.running or _task.readiness:
        return
    _initial_check_scheduled = True

    def _run_once():
        if _task.running or _task.readiness:
            return None
        try:
            prefs = get_prefs()
        except Exception:
            return None
        steps, _, _ = readiness_steps(prefs)
        if steps:
            try:
                _task.start_readiness_batch(steps)
                _ensure_timer()
                _redraw()
            except (RuntimeError, ValueError):
                pass
        return None

    bpy.app.timers.register(_run_once, first_interval=0.05)


def on_mocap_root_changed(prefs) -> None:
    """Clear stale readiness when Mocap Root Directory changes and re-check if idle."""
    if _task.running:
        return
    _task.clear_readiness()
    if bpy.app.background:
        return
    steps, _, _ = readiness_steps(prefs)
    if steps:
        try:
            _task.start_readiness_batch(steps)
            _ensure_timer()
        except (RuntimeError, ValueError):
            pass
    _redraw()


class MOCAP_OT_check_models(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.check_models"
    bl_label = "Check"
    bl_description = "Check GEM-X (Video\\) and PEAR (Live\\) readiness under Mocap Root Directory"
    bl_options = {"INTERNAL"}

    model: StringProperty(default="", options={"HIDDEN", "SKIP_SAVE"})
    interval: IntProperty(default=0, options={"HIDDEN", "SKIP_SAVE"})
    hamer: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        if _task.running:
            cls.poll_message_set("A Mocap check or download is already running")
            return False
        return True

    def execute(self, context):
        prefs = get_prefs(context)
        if self.model:
            kind = mocap_runtime.runtime_kind_for_target(self.model)
            paths = prefs.mocap_live_paths() if kind == "live" else prefs.mocap_video_paths()
            label = "Live Link" if kind == "live" else "Video Mocap"
            problems = mocap_runtime.validate(paths, label=label)
            if problems:
                self.report({"ERROR"}, problems[0])
                return {"CANCELLED"}
            cmd = mocap_runtime.model_action_command(
                paths, "models", self.model, str(self.interval), "1" if self.hamer else "0",
            )
            try:
                _task.start(cmd, cwd=paths.root, action="models", target_model=self.model)
            except RuntimeError as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
        else:
            steps, v_paths, _ = readiness_steps(prefs)
            if not steps:
                self.report({"ERROR"}, mocap_runtime.validate(v_paths, label="Video Mocap")[0])
                return {"CANCELLED"}
            try:
                _task.start_readiness_batch(steps)
            except (RuntimeError, ValueError) as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
        _ensure_timer()
        _redraw()
        return {"FINISHED"}


class MOCAP_OT_download_gemx(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.download_gemx"
    bl_label = "Download"
    bl_description = "Download and verify GEM-X model files (about 7.3 GB) into the Video Mocap runtime (no account or key required)"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        if _task.running:
            cls.poll_message_set("A Mocap check or download is already running")
            return False
        return True

    def execute(self, context):
        if not bpy.app.online_access:
            self.report({"ERROR"}, "Online access is off: enable Preferences > System > Network, then retry")
            return {"CANCELLED"}
        prefs = get_prefs(context)
        v_paths = prefs.mocap_video_paths()
        problems = mocap_runtime.validate(v_paths, label="Video Mocap")
        if problems:
            self.report(
                {"ERROR"},
                f"RGB MoCap runtime was not found in: {v_paths.root}. "
                "Install RGB MoCap with Download Mocap Runtime, then click Download again.",
            )
            return {"CANCELLED"}
        download_cmd = mocap_runtime.model_action_command(v_paths, "download_bundle", "gemx")
        steps, _, _ = readiness_steps(prefs)
        try:
            _task.start_download_and_recheck(download_cmd, v_paths.root, steps, target_model="gemx")
        except RuntimeError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _ensure_timer()
        _redraw()
        self.report({"INFO"}, "Downloading and verifying GEM-X into Video Mocap runtime...")
        return {"FINISHED"}


class MOCAP_OT_cancel_model_task(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.cancel_model_task"
    bl_label = "Cancel"
    bl_description = "Cancel the running Mocap check or GEM-X download"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return _task.running

    def execute(self, context):
        _task.cancel()
        if bpy.app.timers.is_registered(_poll_task):
            bpy.app.timers.unregister(_poll_task)
        _redraw()
        self.report({"WARNING"}, "Mocap task cancelled")
        return {"FINISHED"}


_CLASSES = (
    MOCAP_OT_check_models,
    MOCAP_OT_download_gemx,
    MOCAP_OT_cancel_model_task,
)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(_CLASSES)


def register():
    _register_classes()


def unregister():
    global _initial_check_scheduled
    _initial_check_scheduled = False
    if bpy.app.timers.is_registered(_poll_task):
        bpy.app.timers.unregister(_poll_task)
    _task.cancel()
    _unregister_classes()
