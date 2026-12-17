# SPDX-License-Identifier: GPL-3.0-or-later
"""MotionSmith Mocap: markerless motion capture from video."""

import atexit
import importlib
import logging
from pathlib import Path
import uuid

import bpy

from .client import Client
from .installer import InstallTask, components
from . import library, live_panel, mocap_panel, mocap_runtime, mocap_setup

log = logging.getLogger("motionsmith_mocap")
client = Client()
installation = InstallTask()
_capture_name = ""
ANIMATE_URL = "https://www.motionsmithai.com/p/motionsmith-animate.html"


def _mocap_root_changed(self, _context):
    mocap_setup.on_mocap_root_changed(self)


def _active_tab_changed(self, context):
    self.library_open = (self.active_tab == "LIBRARY")
    if self.library_open:
        _library_changed(self, context)


def draw_embedded_mocap(layout, context):
    """Public bridge called by MotionSmith Animate's Mocap tab to show live Video Mocap controls."""
    mocap_panel.draw_video_mocap_ui(layout, context, embedded=True)


def draw_embedded_live(layout, context):
    """Public bridge called by MotionSmith Animate's Live tab to show live PEAR Live Link controls."""
    live_panel.draw_live_link_ui(layout, context, embedded=True)


def _runtime_changed(self, context):
    root = Path(bpy.path.abspath(self.runtime)) if self.runtime.strip() else None
    if root and (root / "worker/mocap_worker.py").is_file():
        self.backend = str(root)


def _absolute(value):
    return bpy.path.abspath(value.strip()) if value.strip() else ""


def _redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in {"VIEW_3D", "PREFERENCES"}:
                area.tag_redraw()


def _install_poll():
    result = installation.poll()
    if result:
        prefs = bpy.context.preferences.addons[__package__].preferences
        prefs.runtime = result
        prefs.backend = result
    _redraw()
    return 0.2 if installation.busy else None


def _animate_module():
    operator = getattr(bpy.types, "MOTIONSMITH_OT_library_import_bvh", None)
    return operator.__module__.rsplit(".", 1)[0] if operator else None


def _library_root(prefs):
    return Path(_absolute(prefs.library_folder)) if prefs.library_folder.strip() else Path(
        bpy.utils.extension_path_user(__package__, path="library", create=False))


def _library_refresh(context):
    wm = context.window_manager
    settings = wm.mocap
    if settings.library_source == "ANIMATE":
        module = _animate_module()
        if module:
            importlib.import_module(module + ".operators").library_items_refresh(context)
        return
    items = wm.mocap_library
    selected = items[settings.library_index].take_id if 0 <= settings.library_index < len(items) else ""
    prefs = mocap_setup.get_prefs(context)
    records = library.entries(_library_root(prefs), settings.library_search)
    items.clear()
    for record in records:
        item = items.add()
        item.take_id, item.name = record["id"], record["name"]
    ids = [item.take_id for item in items]
    settings.library_index = ids.index(selected) if selected in ids else 0


def _library_changed(self, context):
    try:
        _library_refresh(context)
    except (OSError, RuntimeError, ValueError) as exc:
        log.warning("Library refresh failed: %s", exc)


def _save_capture(context):
    prefs = context.preferences.addons[__package__].preferences
    identifier = library.save(_library_root(prefs), client.output,
                              context.window_manager.mocap.capture_name.strip() or _capture_name)
    _library_refresh(context)
    for index, item in enumerate(context.window_manager.mocap_library):
        if item.take_id == identifier:
            context.window_manager.mocap.library_index = index
            break
    return identifier


class MOCAP_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    page: bpy.props.EnumProperty(
        name="Page",
        items=(
            ("MODELS", "Mocap Models", "Video Mocap (GEM-X + optional models) and Live Link (PEAR) setup"),
            ("OUTPUT", "Library & Output", "Library folder, output folder, and MotionSmith Animate integration"),
            ("RUNTIME", "Legacy Runtime", "Legacy standalone GEM-X worker runtime settings"),
        ),
        default="MODELS",
    )
    mocap_root: bpy.props.StringProperty(
        name="Mocap Root Directory",
        subtype="DIR_PATH",
        update=_mocap_root_changed,
        description="Root folder holding Video and Live Mocap runtimes. "
                    "Empty uses %LOCALAPPDATA%\\MotionSmith\\Mocap (subfolders Video and Live)",
    )
    runtime: bpy.props.StringProperty(name="Runtime Root", subtype="DIR_PATH", update=_runtime_changed,
        description="Folder containing runtime, weights and soma; portable backend is detected automatically")
    backend: bpy.props.StringProperty(name="Backend Folder", subtype="DIR_PATH")
    output: bpy.props.StringProperty(name="Output Folder", subtype="DIR_PATH")
    library_folder: bpy.props.StringProperty(name="Mocap Library Folder", subtype="DIR_PATH", update=_library_changed,
        description="Empty uses the extension user-data library; independent of Animate's library")
    auto_save_library: bpy.props.BoolProperty(name="Save Captures to Mocap Library", default=True)
    ffmpeg: bpy.props.StringProperty(name="FFmpeg", subtype="FILE_PATH",
        description="Optional ffmpeg.exe override; leave empty to use system PATH")
    install_folder: bpy.props.StringProperty(name="Install Folder", subtype="DIR_PATH",
        description="New or empty folder outside AppData; existing runtime folders are never overwritten")

    def resolved_mocap_base_dir(self) -> Path:
        override = _absolute(self.mocap_root)
        return mocap_runtime.resolve_mocap_base_dir(override)

    def mocap_video_paths(self) -> mocap_runtime.MocapPaths:
        return mocap_runtime.resolve_video_mocap_paths(_absolute(self.mocap_root))

    def mocap_live_paths(self) -> mocap_runtime.MocapPaths:
        return mocap_runtime.resolve_live_mocap_paths(_absolute(self.mocap_root))

    def resolved_output_dir(self) -> Path:
        if self.output.strip():
            return Path(_absolute(self.output))
        return Path(bpy.utils.extension_path_user(__package__, path="jobs", create=True))

    def resolved_library_dir(self) -> Path:
        return _library_root(self)

    def _draw_animate_crosslink(self, layout):
        anim_mod = _animate_module()
        abox = layout.box()
        arow = abox.row(align=True)
        if anim_mod:
            arow.label(text="MotionSmith Animate — Installed & Connected", icon="CHECKMARK")
            arow.operator("motionsmith_mocap.open_animate_prefs", text="Open Animate Preferences", icon="PREFERENCES")
        else:
            acol = arow.column(align=True)
            acol.label(text="MotionSmith Animate (Optional Paid Add-on)", icon="ARMATURE_DATA")
            acol.label(text="Add AI Text-to-Motion, Quick Rig, Foot Lock, Paths & Motion Chains.")
            arow.operator("wm.url_open", text="Get MotionSmith Animate", icon="URL").url = ANIMATE_URL

    def draw(self, context):
        layout = self.layout
        layout.use_property_decorate = False
        layout.prop(self, "page", expand=True)
        if self.page == "MODELS":
            mocap_setup.schedule_initial_check()
            v_paths = self.mocap_video_paths()
            l_paths = self.mocap_live_paths()
            v_ok = not mocap_runtime.validate(v_paths, label="Video Mocap")
            l_ok = not mocap_runtime.validate(l_paths, label="Live Link")
            m_task = mocap_setup.task()

            box = layout.box()
            hrow = box.row(align=True)
            hrow.label(text="Mocap Models", icon="OUTLINER_OB_CAMERA")
            hrow.operator("motionsmith_mocap.check_models", text="Check", icon="FILE_REFRESH")
            if m_task.running:
                hrow.operator("motionsmith_mocap.cancel_model_task", text="Cancel", icon="X")

            col = box.column()
            col.use_property_split = True
            col.prop(self, "mocap_root")

            rbox = box.box()
            rrow = rbox.row(align=True)
            rcol = rrow.column(align=True)
            rcol.label(
                text=f"Video Mocap (RGB MoCap): {v_paths.root}",
                icon="CHECKMARK" if v_ok else "ERROR",
            )
            rcol.label(
                text=f"Live Link (RGB MoCap Live): {l_paths.root}",
                icon="CHECKMARK" if l_ok else "ERROR",
            )
            rbtn = rrow.column(align=True)
            rbtn.scale_y = 1.2
            rbtn.operator("wm.url_open", text="Download Mocap Runtime", icon="URL").url = (
                mocap_runtime.MOCAP_DOCS_URL
            )

            gemx_ready = m_task.readiness.get("gemx")
            gemx_box = box.box()
            grow = gemx_box.row(align=True)
            grow.label(text="GEM-X (Video Mocap)")
            if gemx_ready is True:
                grow.label(text="Ready", icon="CHECKMARK")
            elif gemx_ready is False:
                grow.label(text="Missing model", icon="ERROR")
            elif m_task.running:
                grow.label(text="Checking...", icon="TIME")
            elif not v_ok:
                grow.label(text="Runtime not installed", icon="ERROR")
            else:
                grow.label(text="Not checked", icon="INFO")
            dl_row = grow.row(align=True)
            dl_row.enabled = (not m_task.running) and (gemx_ready is not True)
            dl_row.operator("motionsmith_mocap.download_gemx", text="Download", icon="IMPORT")

            opt_box = box.box()
            orow = opt_box.row(align=True)
            ocol = orow.column(align=True)
            ocol.label(text="GEM-X is all you need for video Mocap. ExMR, FlowHMR, GVHMR, PromptHMR and MAMMA are optional;")
            ocol.label(text="they need provider accounts and license approval, so they are installed by following the guide on our website.")
            orow.operator("wm.url_open", text="Optional Models Guide", icon="URL").url = (
                mocap_runtime.OPTIONAL_MODELS_GUIDE_URL
            )

            pear_ready = m_task.readiness.get("pear")
            pear_box = box.box()
            prow = pear_box.row(align=True)
            prow.label(text="PEAR (Live Link)")
            if pear_ready is True:
                prow.label(text="Ready", icon="CHECKMARK")
            elif pear_ready is False:
                prow.label(text="Missing model", icon="ERROR")
            elif m_task.running:
                prow.label(text="Checking...", icon="TIME")
            elif not l_ok:
                prow.label(text="Runtime not installed", icon="ERROR")
            else:
                prow.label(text="Not checked", icon="INFO")
            prow.operator("wm.url_open", text="Live Link Setup Guide", icon="URL").url = (
                mocap_runtime.LIVE_LINK_SETUP_URL
            )

            if m_task.message:
                sbox = box.box()
                icon = {"running": "TIME", "done": "CHECKMARK", "failed": "ERROR", "cancelled": "CANCEL"}.get(
                    m_task.state, "INFO"
                )
                for line in m_task.message.splitlines()[:4]:
                    sbox.label(text=line[:160], icon=icon)
                    icon = "BLANK1"

            self._draw_animate_crosslink(layout)
        elif self.page == "RUNTIME":
            box = layout.box()
            box.label(text="Legacy Runtime 1.0.0 · Windows x64", icon="PACKAGE")
            controls = box.column()
            controls.enabled = not installation.busy and not client.alive
            controls.prop(self, "install_folder")
            row = controls.row(align=True)
            row.operator("motionsmith_mocap.install_runtime", text="Download & Install (3.14 GB)", icon="IMPORT")
            row.operator("motionsmith_mocap.install_runtime", text="Install from ZIP", icon="FILE_FOLDER").local = True
            if installation.busy:
                box.progress(factor=installation.progress, text=installation.status)
                box.operator("motionsmith_mocap.cancel_install", icon="CANCEL")
            elif installation.status != "Not started":
                box.label(text=installation.status)
            box = layout.box()
            box.label(text="Existing Legacy Installation", icon="PREFERENCES")
            box.enabled = not client.alive and not installation.busy
            for name in ("runtime", "backend", "ffmpeg"):
                box.prop(self, name)
            box = layout.box()
            box.label(text="Legacy Installation Checks", icon="CHECKMARK")
            for label, ready in components(_absolute(self.runtime), _absolute(self.backend), _absolute(self.ffmpeg)):
                row = box.row()
                row.alert = not ready
                row.label(text=label, icon="CHECKMARK" if ready else "ERROR")
        else:
            layout.prop(self, "output")
            layout.prop(self, "library_folder")
            layout.prop(self, "auto_save_library")
            layout.label(text="Empty output uses this extension's user data folder.")
            self._draw_animate_crosslink(layout)
            layout.label(text="3D Viewport > Sidebar (N) > MotionSmith Mocap")


class MOCAP_Settings(bpy.types.PropertyGroup):
    active_tab: bpy.props.EnumProperty(
        name="Mode",
        items=(
            ("VIDEO", "Video Mocap", "Offline video motion capture (6 AI models, GEM-X included)"),
            ("LIVE", "Live Link", "Real-time PEAR webcam / Android IP camera & Take Recording"),
            ("LIBRARY", "Library", "Browse saved Mocap captures or Animate's Motion Library"),
        ),
        default="VIDEO",
        update=_active_tab_changed,
    )
    library_open: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE"})
    show_grounding: bpy.props.BoolProperty(name="Ground Retargeted Character", default=False)
    library_source: bpy.props.EnumProperty(name="Library", items=(("MOCAP", "Mocap", "Captured motion packages"),
        ("ANIMATE", "Animate", "Use MotionSmith Animate's existing motion library")), update=_library_changed)
    library_search: bpy.props.StringProperty(name="Search", update=_library_changed, options={"TEXTEDIT_UPDATE"})
    library_index: bpy.props.IntProperty(default=0, min=0)
    capture_name: bpy.props.StringProperty(name="Capture Name", description="Optional name for the saved motion")
    video: bpy.props.StringProperty(name="Video", subtype="FILE_PATH")
    smooth_upper_body: bpy.props.BoolProperty(
        name="Smooth Upper Body", default=True,
        description="Reduce rapid upper-body rotation changes; preserve hips and legs")
    smooth_lower_body: bpy.props.BoolProperty(
        name="Smooth Lower Body", default=True,
        description="Reduce hips and leg jitter; planted feet keep their position")
    lock_toe: bpy.props.BoolProperty(name="Lock Toe Interval", default=False)
    lock_side: bpy.props.EnumProperty(name="Foot", items=(("Right", "Right", ""), ("Left", "Left", "")))
    lock_first: bpy.props.IntProperty(name="First Frame", default=1, min=1)
    lock_last: bpy.props.IntProperty(name="Last Frame", default=1, min=1)

    trim: bpy.props.BoolProperty(name="Video Range", default=False)
    start_seconds: bpy.props.FloatProperty(name="Start (seconds)", default=0, min=0)
    duration_seconds: bpy.props.FloatProperty(name="Duration (0 = to end)", default=0, min=0)
    show_logs: bpy.props.BoolProperty(name="Capture Log", default=False)
    ground_first: bpy.props.IntProperty(name="First Scene Frame", default=1)
    ground_last: bpy.props.IntProperty(name="Last Scene Frame", default=1)
    ground_side: bpy.props.EnumProperty(name="Foot", items=(("Both", "Both", ""), ("Left", "Left", ""), ("Right", "Right", "")))
    ground_floor: bpy.props.FloatProperty(name="Ground Z", subtype="DISTANCE", unit="LENGTH", default=0)


class MOCAP_LibraryItem(bpy.types.PropertyGroup):
    take_id: bpy.props.StringProperty()
    name: bpy.props.StringProperty()


class MOCAP_UL_library(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.label(text=item.name, icon="ACTION")


class MOCAP_OT_open_animate_prefs(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.open_animate_prefs"
    bl_label = "Open Animate Preferences"
    bl_description = "Open MotionSmith Animate add-on preferences"

    def execute(self, context):
        module = _animate_module()
        if not module:
            return bpy.ops.wm.url_open(url=ANIMATE_URL)
        bpy.ops.preferences.addon_show(module=module)
        return {"FINISHED"}


def _switch_sidebar_category(context, category: str) -> bool:
    """Switch the 3D Viewport N-panel sidebar to `category` (writable in Blender 4.2+ GUI)."""
    area = getattr(context, "area", None)
    if area is None or area.type != "VIEW_3D":
        screen = getattr(context, "screen", None)
        area = next((a for a in screen.areas if a.type == "VIEW_3D"), None) if screen else None
    if area is None:
        return False
    area.spaces.active.show_region_ui = True
    ui_region = next((r for r in area.regions if r.type == "UI"), None)
    if ui_region is None:
        return False

    def _try_set() -> bool:
        try:
            ui_region.active_panel_category = category
            area.tag_redraw()
            return True
        except (AttributeError, TypeError, ValueError):
            return False

    if _try_set():
        return True

    # Newly enabled add-ons populate their category on the next redraw; retry once shortly after.
    area.tag_redraw()
    if not bpy.app.background:
        def _retry():
            _try_set()
            return None
        bpy.app.timers.register(_retry, first_interval=0.05)
    return False


class MOCAP_OT_open_animate(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.open_animate"
    bl_label = "Animate"
    bl_description = "Switch to MotionSmith Animate; if installed but disabled, enable it; otherwise visit its product page"

    def execute(self, context):
        module = _animate_module()
        if not module:
            import addon_utils
            for addon in addon_utils.modules(refresh=True):
                if addon.bl_info.get("name") == "MotionSmith Animate":
                    enabled = addon_utils.enable(addon.__name__, default_set=True)
                    if enabled is None:
                        self.report({"ERROR"}, "MotionSmith Animate could not be enabled; see Blender's console")
                        return {"CANCELLED"}
                    module = _animate_module()
                    break
            else:
                self.report({"WARNING"}, "MotionSmith Animate is not installed; opening product page.")
                return bpy.ops.wm.url_open(url=ANIMATE_URL)
        if not module:
            self.report({"ERROR"}, "Installed Animate does not expose its motion library")
            return {"CANCELLED"}
        switched = _switch_sidebar_category(context, "MotionSmith Animate")
        if not switched:
            self.report({"INFO"}, "MotionSmith Animate is in the sidebar's \"MotionSmith Animate\" tab")
        return {"FINISHED"}


class MOCAP_OT_library(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.library"
    bl_label = "Library"
    bl_description = "Browse the Mocap library or use the Animate library"
    action: bpy.props.EnumProperty(items=(("OPEN", "Open Library", ""), ("REFRESH", "Refresh", ""),
        ("SAVE", "Save Capture", ""), ("FOLDER", "Open Capture Folder", ""), ("PATH", "Copy BVH Path", ""),
        ("SEND", "Add to Animate Library", "")))

    def execute(self, context):
        settings = context.window_manager.mocap
        try:
            if self.action == "OPEN":
                settings.library_open = not settings.library_open
                settings.active_tab = "LIBRARY" if settings.library_open else "VIDEO"
                if settings.library_open:
                    _library_refresh(context)
            elif self.action == "REFRESH":
                _library_refresh(context)
            elif self.action == "SAVE":
                if client.alive or not client.output:
                    raise ValueError("Wait for a completed capture")
                _save_capture(context)
                self.report({"INFO"}, "Capture saved to Mocap Library")
            else:
                items = context.window_manager.mocap_library
                if not 0 <= settings.library_index < len(items):
                    raise ValueError("Select a saved Mocap capture")
                prefs = context.preferences.addons[__package__].preferences
                path = library.motion_path(_library_root(prefs), items[settings.library_index].take_id)
                if self.action == "FOLDER":
                    return bpy.ops.wm.path_open(filepath=str(path.parent))
                if self.action == "PATH":
                    context.window_manager.clipboard = str(path)
                elif self.action == "SEND":
                    return bpy.ops.motionsmith_mocap.send_to_animate(filepath=str(path), motion_name=items[settings.library_index].name)
        except (OSError, RuntimeError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


def _draw_library(layout, context):
    settings = context.window_manager.mocap
    layout.operator("motionsmith_mocap.library", text="Back to Capture", icon="BACK").action = "OPEN"
    layout.prop(settings, "library_source", expand=True)
    if settings.library_source == "ANIMATE":
        module = _animate_module()
        if not module:
            layout.label(text="Enable Animate to use its motion library.", icon="INFO")
            layout.operator("motionsmith_mocap.open_animate", text="Enable / Get Animate", icon="ARMATURE_DATA")
            return
        layout.prop(context.scene.motionsmith, "target_rig")
        # Reuse Animate's existing browser and operators, including apply/clip tools.
        panel = importlib.import_module(module + ".ui").VIEW3D_PT_motionsmith_library
        panel.draw(type("LibraryDraw", (), {"layout": layout})(), context)
        return
    row = layout.row(align=True)
    row.prop(settings, "library_search", text="", icon="VIEWZOOM")
    row.operator("motionsmith_mocap.library", text="", icon="FILE_REFRESH").action = "REFRESH"
    layout.template_list("MOCAP_UL_library", "", context.window_manager, "mocap_library",
                         settings, "library_index", rows=5)
    items = context.window_manager.mocap_library
    if not items:
        layout.label(text="No matching captures. New captures are saved automatically.", icon="INFO")
    row = layout.row()
    row.enabled = 0 <= settings.library_index < len(items) and not client.alive and _animate_module() is not None
    row.operator("motionsmith_mocap.library", text="Add to Animate Library", icon="IMPORT").action = "SEND"
    row = layout.row(align=True)
    row.enabled = 0 <= settings.library_index < len(items)
    row.operator("motionsmith_mocap.library", text="Open Folder", icon="FILE_FOLDER").action = "FOLDER"
    row.operator("motionsmith_mocap.library", text="Copy BVH Path", icon="COPYDOWN").action = "PATH"


class MOCAP_OT_install(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.install_runtime"
    bl_label = "Install Mocap Runtime"
    bl_description = "Install the verified runtime into a new or empty folder; models are not downloaded"
    local: bpy.props.BoolProperty(default=False, options={"HIDDEN"})
    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(default="*.zip", options={"HIDDEN"})

    def invoke(self, context, event):
        if self.local:
            context.window_manager.fileselect_add(self)
            return {"RUNNING_MODAL"}
        return self.execute(context)

    def execute(self, context):
        prefs = context.preferences.addons[__package__].preferences
        try:
            if client.alive:
                raise RuntimeError("Stop capture before installing a runtime")
            if not prefs.install_folder.strip():
                raise ValueError("Choose an install folder first")
            if not self.local and not bpy.app.online_access:
                raise RuntimeError("Enable Allow Online Access in Blender Preferences, or install from a local ZIP")
            installation.start(_absolute(prefs.install_folder), _absolute(self.filepath) if self.local else None)
            if not bpy.app.timers.is_registered(_install_poll):
                bpy.app.timers.register(_install_poll, first_interval=0.2)
        except (OSError, RuntimeError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class MOCAP_OT_cancel_install(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.cancel_install"
    bl_label = "Cancel Installation"

    def execute(self, context):
        installation.cancelled.set()
        installation.status = "Cancelling installation"
        return {"FINISHED"}


class MOCAP_OT_result(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.result"
    bl_label = "Capture Result"
    action: bpy.props.EnumProperty(items=(("FOLDER", "Open Output Folder", ""),
        ("PATH", "Copy BVH Path", ""), ("LOG", "Copy Capture Log", ""),
        ("RANGE", "Use Scene Range", "")))

    def execute(self, context):
        if self.action == "RANGE":
            context.window_manager.mocap.ground_first = context.scene.frame_start
            context.window_manager.mocap.ground_last = context.scene.frame_end
        elif self.action == "LOG":
            context.window_manager.clipboard = client.status + "\n" + "\n".join(client.logs)
        elif not client.output or not Path(client.output).is_file():
            self.report({"ERROR"}, "No completed capture file")
            return {"CANCELLED"}
        elif self.action == "PATH":
            context.window_manager.clipboard = client.output
        else:
            return bpy.ops.wm.path_open(filepath=str(Path(client.output).parent))
        return {"FINISHED"}


def _poll():
    try:
        events = client.poll()
        if any(event.get("event") == "job_completed" for event in events):
            prefs = bpy.context.preferences.addons[__package__].preferences
            if prefs.auto_save_library:
                try:
                    _save_capture(bpy.context)
                except (OSError, RuntimeError, ValueError) as exc:
                    client.logs.append("Mocap Library save failed: " + str(exc))
                    log.exception("Cannot save completed capture to library")
    except (OSError, RuntimeError) as exc:
        log.exception("Worker communication failed")
        client.status = str(exc)
        client.stop()
    _redraw()
    if not client.alive:
        client.stop()
        return None
    return 0.2


class MOCAP_OT_start(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.start"
    bl_label = "Start Capture"

    def execute(self, context):
        global _capture_name
        prefs = context.preferences.addons[__package__].preferences
        if not prefs.runtime.strip() or not prefs.backend.strip():
            self.report({"ERROR"}, "Set Runtime root and Backend folder in add-on preferences")
            return {"CANCELLED"}
        try:
            if installation.busy:
                raise RuntimeError("Wait for runtime installation to finish")
            settings = context.window_manager.mocap
            _capture_name = settings.capture_name.strip() or Path(_absolute(settings.video)).stem
            contact_lock = None
            if settings.lock_toe:
                if settings.lock_last < settings.lock_first:
                    raise ValueError("Last frame must be at least the first frame")
                contact_lock = [f"{settings.lock_side}ToeBase:{settings.lock_first}-{settings.lock_last}"]
            output = (bpy.path.abspath(prefs.output.strip()) if prefs.output.strip() else
                      bpy.utils.extension_path_user(__package__, path="jobs", create=True))
            client.start(bpy.path.abspath(prefs.runtime.strip()), bpy.path.abspath(prefs.backend.strip()), output,
                         bpy.path.abspath(context.window_manager.mocap.video.strip()), uuid.uuid4().hex,
                         context.window_manager.mocap.smooth_upper_body,
                         context.window_manager.mocap.smooth_lower_body, contact_lock=contact_lock,
                         start=settings.start_seconds if settings.trim else None,
                         duration=settings.duration_seconds if settings.trim and settings.duration_seconds > 0 else None,
                         ffmpeg=_absolute(prefs.ffmpeg))
            if not bpy.app.timers.is_registered(_poll):
                bpy.app.timers.register(_poll, first_interval=0.2, persistent=True)
        except (OSError, RuntimeError, ValueError) as exc:
            client.stop()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class MOCAP_OT_preferences(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.preferences"
    bl_label = "Mocap Preferences"
    bl_description = "Configure the capture runtime, backend and output folder"

    def execute(self, context):
        bpy.ops.preferences.addon_show(module=__package__)
        return {"FINISHED"}


class MOCAP_OT_cancel(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.cancel"
    bl_label = "Cancel Capture"

    def execute(self, context):
        try:
            client.cancel()
        except (OSError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class MOCAP_OT_animate(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.send_to_animate"
    bl_label = "Add to Animate Library"
    bl_description = "Import the completed SOMA77 motion into Animate; retarget from its Motion Library"

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    motion_name: bpy.props.StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        path = _absolute(self.filepath) if self.filepath else client.output
        if client.alive or not Path(path).is_file():
            self.report({"ERROR"}, "Wait for a completed capture and worker shutdown")
            return {"CANCELLED"}
        try:
            previous = {item.take_id for item in context.window_manager.motionsmith_library}
            result = bpy.ops.motionsmith.library_import_bvh("EXEC_DEFAULT", filepath=path)
            if result == {"FINISHED"}:
                settings = context.window_manager.mocap
                settings.library_source = "ANIMATE"
                settings.library_open = True
                for index, item in enumerate(context.window_manager.motionsmith_library):
                    if item.take_id not in previous:
                        context.window_manager.motionsmith_library_index = index
                        name = self.motion_name.strip() or _capture_name
                        if name:
                            module = _animate_module()
                            importlib.import_module(module + ".motion_library").current().update(item.take_id, name=name)
                            importlib.import_module(module + ".operators").library_items_refresh(context)
                        break
            return result
        except (AttributeError, RuntimeError) as exc:
            self.report({"ERROR"}, "Enable MotionSmith Animate to import this motion: " + str(exc))
            return {"CANCELLED"}


class MOCAP_OT_ground(bpy.types.Operator):
    bl_idname = "motionsmith_mocap.ground_feet"
    bl_label = "Ground Feet on Character"
    bl_description = "Place skinned soles on a horizontal ground during a manually chosen planted interval; creates a new Action"
    bl_options = {"REGISTER", "UNDO"}

    first: bpy.props.IntProperty(name="First Scene Frame", default=1)
    last: bpy.props.IntProperty(name="Last Scene Frame", default=1)
    side: bpy.props.EnumProperty(name="Foot", items=(("Both", "Both", ""), ("Left", "Left", ""),
                                                    ("Right", "Right", "")))
    floor: bpy.props.FloatProperty(name="Ground Z", subtype="DISTANCE", unit="LENGTH", default=0.0)

    @staticmethod
    def target(context):
        obj = context.active_object
        return obj if obj and obj.type == "ARMATURE" else obj.find_armature() if obj and obj.type == "MESH" else None

    @classmethod
    def poll(cls, context):
        obj = cls.target(context)
        return context.mode == "OBJECT" and obj is not None and obj.animation_data is not None and obj.animation_data.action is not None

    def invoke(self, context, event):
        self.first, self.last = (round(f) for f in self.target(context).animation_data.action.frame_range)
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        self.layout.label(text="Choose an interval where the selected feet are planted.")
        for name in ("side", "first", "last", "floor"):
            self.layout.prop(self, name)

    def execute(self, context):
        try:
            from .grounding import ground_feet
            operator = getattr(bpy.types, "MOTIONSMITH_OT_library_apply", None)
            if operator is None:
                raise RuntimeError("Enable MotionSmith Animate first")
            edits = importlib.import_module(operator.__module__.rsplit(".", 1)[0] + ".edits")
            target = self.target(context)
            if target is None or edits.retarget.is_soma(target):
                raise RuntimeError("Select the retargeted character, not the source motion rig")
            previous = target.animation_data.action
            action, error = ground_feet(context, target, edits, self.first, self.last, self.side, self.floor)
        except (AttributeError, ImportError, OSError, RuntimeError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        status = "PASS_TRIVIAL: already grounded" if action == previous else "Grounded Action created"
        self.report({"INFO"}, f"{status}; residual {error * 1000:.2f} mm")
        return {"FINISHED"}


class MOCAP_PT_panel(bpy.types.Panel):
    bl_label = "MotionSmith Mocap"
    bl_idname = "MOCAP_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MotionSmith Mocap"

    def draw(self, context):
        layout = self.layout
        settings = context.window_manager.mocap
        top = layout.row(align=True)
        top.prop(settings, "active_tab", expand=True)
        top.operator("motionsmith_mocap.open_animate", text="Animate", icon="ARMATURE_DATA")
        layout.operator("motionsmith_mocap.preferences", icon="PREFERENCES")

        if settings.library_open or settings.active_tab == "LIBRARY":
            _draw_library(layout, context)
            return

        if settings.active_tab == "LIVE":
            live_panel.draw_live_link_ui(layout, context, embedded=False)
        else:
            mocap_panel.draw_video_mocap_ui(layout, context, embedded=False)

            # Grounding helper (collapsible)
            gbox = layout.box()
            gbox.prop(
                settings,
                "show_grounding",
                icon="TRIA_DOWN" if settings.show_grounding else "TRIA_RIGHT",
                emboss=False,
            )
            if settings.show_grounding:
                gbox.enabled = not client.alive
                gbox.label(text="Select your character; choose a planted interval.")
                gbox.operator("motionsmith_mocap.result", text="Use Scene Range").action = "RANGE"
                for name in ("ground_side", "ground_first", "ground_last", "ground_floor"):
                    gbox.prop(settings, name)
                gbox.operator_context = "EXEC_DEFAULT"
                op = gbox.operator("motionsmith_mocap.ground_feet", icon="CON_LOCLIKE")
                op.first, op.last = settings.ground_first, settings.ground_last
                op.side, op.floor = settings.ground_side, settings.ground_floor

        # Cross-promotion footer when Animate is not installed
        if _animate_module() is None:
            pbox = layout.box()
            pbox.label(text="Want AI Text-to-Motion & Quick Rig?", icon="ARMATURE_DATA")
            pbox.operator("wm.url_open", text="Get MotionSmith Animate", icon="URL").url = ANIMATE_URL


_CLASSES = (MOCAP_Preferences, MOCAP_Settings, MOCAP_LibraryItem, MOCAP_UL_library, MOCAP_OT_open_animate_prefs,
            MOCAP_OT_open_animate, MOCAP_OT_library, MOCAP_OT_install, MOCAP_OT_cancel_install, MOCAP_OT_result,
            MOCAP_OT_start, MOCAP_OT_preferences, MOCAP_OT_cancel, MOCAP_OT_animate, MOCAP_OT_ground, MOCAP_PT_panel)


def register():
    mocap_setup.register()
    mocap_panel.register()
    live_panel.register()
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.mocap = bpy.props.PointerProperty(type=MOCAP_Settings)
    bpy.types.WindowManager.mocap_library = bpy.props.CollectionProperty(type=MOCAP_LibraryItem)
    atexit.register(client.stop)
    atexit.register(installation.stop)
    log.debug("registered")


def unregister():
    if bpy.app.timers.is_registered(_install_poll):
        bpy.app.timers.unregister(_install_poll)
    installation.stop()
    atexit.unregister(installation.stop)
    if bpy.app.timers.is_registered(_poll):
        bpy.app.timers.unregister(_poll)
    client.stop()
    atexit.unregister(client.stop)
    del bpy.types.WindowManager.mocap_library
    del bpy.types.WindowManager.mocap
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    live_panel.unregister()
    mocap_panel.unregister()
    mocap_setup.unregister()
    log.debug("unregistered")
