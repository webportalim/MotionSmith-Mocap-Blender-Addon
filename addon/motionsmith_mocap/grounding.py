# SPDX-License-Identifier: GPL-3.0-or-later
"""Manual planted-foot correction using Animate's existing IK and protected Action bake."""

import logging
import math

import bpy
from mathutils import Matrix, Vector

from .temporal import lower_envelope

log = logging.getLogger("motionsmith_mocap.grounding")

# The reach-limited pelvis drop is solved per frame and is noisy (ISS-010, 2026-11-25); a smooth
# lower envelope of it keeps grounding from adding vertical pelvis/upper-body jitter. Smoothing
# the sole height was measured and made knee jitter worse, so soles stay pinned per frame.
PELVIS_WINDOW = 6
PELVIS_SIGMA = 2.0


def _sole_vertices(target, legs):
    """Bind-mesh vertices below each ankle, weighted to that side's lower leg/foot."""
    supports = {side: [] for side in legs}
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or not any(m.type == "ARMATURE" and m.object == target for m in obj.modifiers):
            continue
        for side, leg in legs.items():
            names = {leg[key] for key in ("shin", "foot", "toe")}
            names.update(b.name for b in target.data.bones if any(p.name == leg["foot"] for p in b.parent_recursive))
            groups = {g.index for g in obj.vertex_groups if g.name in names}
            ankle = target.matrix_world @ target.data.bones[leg["foot"]].head_local
            toe = target.matrix_world @ target.data.bones[leg["toe"]].head_local
            ceiling = ankle.z + (toe - ankle).length * 0.5
            indices = [v.index for v in obj.data.vertices
                       if (obj.matrix_world @ v.co).z <= ceiling and
                       sum(g.weight for g in v.groups if g.group in groups) > 0.5]
            if indices:
                supports[side].append((obj, indices))
    if any(not meshes for meshes in supports.values()):
        raise RuntimeError("Could not identify skinned foot geometry on both sides of this rig")
    return supports


def _heights(context, supports):
    result = {}
    for side, meshes in supports.items():
        height = math.inf
        for obj, indices in meshes:
            evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
            data = evaluated.to_mesh()
            try:
                if len(data.vertices) != len(obj.data.vertices):
                    raise RuntimeError("Ground Feet needs a mesh without topology-changing modifiers")
                height = min(height, min((evaluated.matrix_world @ data.vertices[i].co).z for i in indices))
            finally:
                evaluated.to_mesh_clear()
        result[side] = height
    return result


def ground_feet(context, target, edits, first, last, side="Both", floor=0.0):
    """Ground an explicitly selected planted interval; copy its Action, keep the original.

    The clip's edges get full correction. Interior interval edges fade over four frames.
    The pelvis drop is a smooth lower envelope of the per-frame reach limit.
    No contact inference or new retarget implementation is involved.
    """
    rt = edits.retarget
    found, action_frames = edits._edit_preconditions(context, target)
    if not action_frames.start <= first <= last < action_frames.stop:
        raise ValueError("Choose a frame interval within the target Action")
    if side not in ("Both", "Left", "Right") or not math.isfinite(floor):
        raise ValueError("Invalid foot or ground height")
    if found.profile.follows:
        raise RuntimeError("Ground Feet currently supports FK rigs such as Quick Rig and Mixamo")
    legs = edits._leg_bones(found, target)
    supports = _sole_vertices(target, legs)
    selected = tuple(legs) if side == "Both" else (side,)
    frames = range(first, last + 1)
    animation = target.animation_data
    original, original_slot = animation.action, animation.action_slot
    if original.get("motionsmith_origin_base") is not None:
        raise RuntimeError("Ground Feet currently requires a pose-only Action without an animated origin")
    original_fake_user = original.use_fake_user
    original_signature = rt.action_signature(original, original_slot)
    current, subframe = context.scene.frame_current, context.scene.frame_subframe
    pelvis = found.bone(found.profile.pelvis_control or found.profile.pelvis)
    world = target.matrix_world.copy()
    inverse = world.inverted()
    controls = [pelvis, *(legs[s]["controls"][legs[s][key]]
                         for s in legs for key in ("thigh", "shin", "foot"))]
    offsets = {legs[s][key]: (target.data.bones[legs[s][key]].matrix_local.inverted() @
                              target.data.bones[legs[s]["controls"][legs[s][key]]].matrix_local).to_quaternion()
               for s in legs for key in ("thigh", "shin", "foot")}
    desired_heights = {}
    made = []
    try:
        initial_error = 0.0
        for frame in frames:
            context.scene.frame_set(frame)
            heights = _heights(context, supports)
            weight = 1.0
            if first > action_frames.start:
                weight = min(weight, (frame - first) / 4.0)
            if last < action_frames.stop - 1:
                weight = min(weight, (last - frame) / 4.0)
            weight = weight * weight * (3.0 - 2.0 * weight)
            desired_heights[frame] = {s: heights[s] + (floor - heights[s]) * weight if s in selected else heights[s]
                                      for s in legs}
            initial_error = max(initial_error, *(abs(heights[s] - desired_heights[frame][s]) for s in legs))
        if initial_error <= 0.0005:
            log.info("Ground Feet result=PASS_TRIVIAL target=%s residual_m=%.6f", target.name, initial_error)
            return original, initial_error
        error = math.inf
        for iteration in range(5):
            poses = edits._read_legs(context, target, legs, frames)
            read = {}
            for frame in frames:
                context.scene.frame_set(frame)
                read[frame] = (_heights(context, supports), target.pose.bones[pelvis].matrix.copy())

            plans = {}
            for frame in frames:
                heights = read[frame][0]
                shift = 0.0
                goals = {}
                for s, pose in poses[frame].items():
                    hip, knee, ankle = (world @ pose[key][0] for key in ("thigh", "shin", "foot"))
                    goal = ankle + Vector((0, 0, desired_heights[frame][s] - heights[s]))
                    length = (hip - knee).length + (knee - ankle).length
                    planar = (hip.xy - goal.xy).length
                    if planar >= length - 0.0005:
                        raise RuntimeError("The requested ground position is beyond this leg's reach")
                    shift = min(shift, goal.z + math.sqrt((length - 0.0005) ** 2 - planar ** 2) - hip.z)
                    goals[s] = inverse @ goal
                plans[frame] = (shift, goals)
            # Never above the per-frame reach limit, so the leg IK stays reachable.
            shifts = dict(zip(frames, lower_envelope([plans[f][0] for f in frames], PELVIS_WINDOW, PELVIS_SIGMA)))

            def pose_frame(frame):
                pelvis_matrix = read[frame][1]
                goals = plans[frame][1]
                shift = shifts[frame]
                delta = inverse.to_3x3() @ Vector((0, 0, shift))
                target.pose.bones[pelvis].matrix = inverse @ Matrix.Translation(Vector((0, 0, shift))) @ world @ pelvis_matrix
                context.view_layer.update()
                desired = {}
                for s, pose in poses[frame].items():
                    hip, thigh = pose["thigh"]
                    knee, shin = pose["shin"]
                    ankle, foot = pose["foot"]
                    new_knee, new_ankle, clamped = edits._two_bone(hip + delta, knee + delta, ankle + delta,
                                                                goals[s], knee - hip)
                    if clamped:
                        raise RuntimeError("Ground correction exceeded the leg IK limit")
                    swing = edits._swing(knee - hip, new_knee - hip - delta)
                    lower = edits._swing(swing @ (ankle - knee), new_ankle - new_knee)
                    desired[legs[s]["thigh"]] = swing @ thigh
                    desired[legs[s]["shin"]] = lower @ swing @ shin
                    desired[legs[s]["foot"]] = foot
                edits._solve_levels(context, target, legs, desired, offsets)

            action, _protected = edits._rekey(context, target, original.name + "_Grounded", controls, frames,
                                             pose_frame, locations={pelvis}, create=True)
            made.append(action)
            error = 0.0
            for frame in frames:
                context.scene.frame_set(frame)
                heights = _heights(context, supports)
                error = max(error, *(abs(heights[s] - desired_heights[frame][s]) for s in legs))
            if error <= 0.0005:
                break
        if error > 0.001:
            raise RuntimeError(f"Ground correction did not converge: residual {error * 100:.2f} cm")
        if rt.action_signature(original, original_slot) != original_signature:
            raise RuntimeError("Original Action changed during ground correction")
        edits._update_motion_metadata(action)
        action["motionsmith_mocap_grounding"] = f"manual_mesh_sole_v2:{side}:{first}-{last}"
        action.use_fake_user = True
        log.info("Ground Feet target=%s frames=%d-%d side=%s residual_m=%.6f original=%s",
                 target.name, first, last, side, error, original.name)
        return action, error
    except Exception:
        animation.action, animation.action_slot = original, original_slot
        original.use_fake_user = original_fake_user
        raise
    finally:
        keep = animation.action
        for action in made:
            if action != keep:
                action.use_fake_user = False
                bpy.data.actions.remove(action)
        context.scene.frame_set(current, subframe=subframe)
