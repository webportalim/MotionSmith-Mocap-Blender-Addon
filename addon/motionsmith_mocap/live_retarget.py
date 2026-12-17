# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone real-time Live Link retargeting, Action/NLA hold, and Take Recording for MotionSmith Mocap.

Works independently without MotionSmith Animate (supports Mixamo, Quick Rig, Rigify, and
fallback MS_Live_Stream armature; automatically uses Animate's extended rig profiles when
MotionSmith Animate is also installed).
"""

from dataclasses import dataclass
import importlib
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bpy
from bpy_extras import anim_utils
from mathutils import Euler, Matrix, Quaternion, Vector

from . import coords, library, live_link, soma77, soma77_bvh, soma77_tpose

log = logging.getLogger("motionsmith_mocap.live_retarget")

# Map SOMA77 bone names -> 52-joint Mixamo stream bone names (and native SOMA fallback).
_SOMA_TO_MIXAMO52: Dict[str, str] = {
    "Hips": "Hips",
    "Spine1": "Spine",
    "Spine2": "Spine1",
    "Chest": "Spine2",
    "Neck1": "Neck",
    "Neck2": "Neck",
    "Head": "Head",
    "LeftShoulder": "LeftShoulder",
    "LeftArm": "LeftArm",
    "LeftForeArm": "LeftForeArm",
    "LeftHand": "LeftHand",
    "RightShoulder": "RightShoulder",
    "RightArm": "RightArm",
    "RightForeArm": "RightForeArm",
    "RightHand": "RightHand",
    "LeftLeg": "LeftUpLeg",
    "LeftShin": "LeftLeg",
    "LeftFoot": "LeftFoot",
    "LeftToeBase": "LeftToeBase",
    "RightLeg": "RightUpLeg",
    "RightShin": "RightLeg",
    "RightFoot": "RightFoot",
    "RightToeBase": "RightToeBase",
}

for _side in ("Left", "Right"):
    for _finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        _base = _side + "Hand" + _finger
        if _finger == "Thumb":
            for _k in (1, 2, 3):
                _SOMA_TO_MIXAMO52[_base + str(_k)] = _base + str(_k)
        else:
            for _k in (2, 3, 4):
                _SOMA_TO_MIXAMO52[_base + str(_k)] = _base + str(_k - 1)

# Built-in standalone Mixamo/Quick Rig pairs (semantic_bone, soma_name) in parent-first order.
_STANDALONE_MIXAMO_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("Hips", "Hips"),
    ("Spine", "Spine1"),
    ("Spine1", "Spine2"),
    ("Spine2", "Chest"),
    ("Neck", "Neck1"),
    ("Head", "Head"),
    ("LeftShoulder", "LeftShoulder"),
    ("LeftArm", "LeftArm"),
    ("LeftForeArm", "LeftForeArm"),
    ("LeftHand", "LeftHand"),
    ("RightShoulder", "RightShoulder"),
    ("RightArm", "RightArm"),
    ("RightForeArm", "RightForeArm"),
    ("RightHand", "RightHand"),
    ("LeftUpLeg", "LeftLeg"),
    ("LeftLeg", "LeftShin"),
    ("LeftFoot", "LeftFoot"),
    ("LeftToeBase", "LeftToeBase"),
    ("RightUpLeg", "RightLeg"),
    ("RightLeg", "RightShin"),
    ("RightFoot", "RightFoot"),
    ("RightToeBase", "RightToeBase"),
)

_STANDALONE_MIXAMO_FINGER_PAIRS: Tuple[Tuple[str, str], ...] = tuple(
    (f"{side}Hand{finger}{j}", f"{side}Hand{finger}{j if finger == 'Thumb' else j + 1}")
    for side in ("Left", "Right")
    for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky")
    for j in (1, 2, 3)
)

_SOMA_FINGER_NAMES = frozenset(
    f"{side}Hand{finger}{j}"
    for side in ("Left", "Right")
    for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky")
    for j in ((1, 2, 3) if finger == "Thumb" else (1, 2, 3, 4))
)

# Limb segments aligned by shortest-arc swing so A-pose target rigs match T-pose/live streams
# while preserving axial twist (matches MotionSmith V2 RGBMoCapSolver).
_AIM_CHILD_BY_SOMA: Dict[str, str] = {
    "LeftShoulder": "LeftArm",
    "LeftArm": "LeftForeArm",
    "LeftForeArm": "LeftHand",
    "RightShoulder": "RightArm",
    "RightArm": "RightForeArm",
    "RightForeArm": "RightHand",
    "LeftLeg": "LeftShin",
    "LeftShin": "LeftFoot",
    "RightLeg": "RightShin",
    "RightShin": "RightFoot",
}

# Built-in standalone Rigify Human pairs: (semantic_org_bone, fk_control_bone, soma_name)
_STANDALONE_RIGIFY_TUPLES: Tuple[Tuple[str, str, str], ...] = (
    ("ORG-spine", "torso", "Hips"),
    ("ORG-spine.001", "spine_fk.001", "Spine1"),
    ("ORG-spine.002", "spine_fk.002", "Spine2"),
    ("ORG-spine.003", "spine_fk.003", "Chest"),
    ("ORG-spine.004", "neck", "Neck1"),
    ("ORG-spine.006", "head", "Head"),
    ("ORG-shoulder.L", "shoulder.L", "LeftShoulder"),
    ("ORG-upper_arm.L", "upper_arm_fk.L", "LeftArm"),
    ("ORG-forearm.L", "forearm_fk.L", "LeftForeArm"),
    ("ORG-hand.L", "hand_fk.L", "LeftHand"),
    ("ORG-shoulder.R", "shoulder.R", "RightShoulder"),
    ("ORG-upper_arm.R", "upper_arm_fk.R", "RightArm"),
    ("ORG-forearm.R", "forearm_fk.R", "RightForeArm"),
    ("ORG-hand.R", "hand_fk.R", "RightHand"),
    ("ORG-thigh.L", "thigh_fk.L", "LeftLeg"),
    ("ORG-shin.L", "shin_fk.L", "LeftShin"),
    ("ORG-foot.L", "foot_fk.L", "LeftFoot"),
    ("ORG-toe.L", "toe_fk.L", "LeftToeBase"),
    ("ORG-thigh.R", "thigh_fk.R", "RightLeg"),
    ("ORG-shin.R", "shin_fk.R", "RightShin"),
    ("ORG-foot.R", "foot_fk.R", "RightFoot"),
    ("ORG-toe.R", "toe_fk.R", "RightToeBase"),
)
_RIGIFY_SWITCHES: Tuple[Tuple[str, str, float], ...] = (
    ("upper_arm_parent.L", "IK_FK", 1.0),
    ("upper_arm_parent.R", "IK_FK", 1.0),
    ("thigh_parent.L", "IK_FK", 1.0),
    ("thigh_parent.R", "IK_FK", 1.0),
)


def _animate_module() -> Optional[str]:
    op = getattr(bpy.types, "MOTIONSMITH_OT_library_import_bvh", None)
    return op.__module__.rsplit(".", 1)[0] if op else None


def _mat34_to_matrix(vals: Sequence[float]) -> Matrix:
    return Matrix((
        (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])),
        (float(vals[4]), float(vals[5]), float(vals[6]), float(vals[7])),
        (float(vals[8]), float(vals[9]), float(vals[10]), float(vals[11])),
        (0.0, 0.0, 0.0, 1.0),
    ))


def _make_basis_xy(forward: Vector, across: Vector) -> Optional[Matrix]:
    """Build a right-handed orthonormal 3x3 basis with +X=forward and +Z=forward x across."""
    if forward.length_squared < 1e-10 or across.length_squared < 1e-10:
        return None
    x = forward.normalized()
    z = x.cross(across)
    if z.length_squared < 1e-10:
        return None
    z.normalize()
    y = z.cross(x)
    return Matrix(((x.x, y.x, z.x), (x.y, y.y, z.y), (x.z, y.z, z.z)))


def _make_basis_xz(forward: Vector, up: Vector) -> Optional[Matrix]:
    """Build a right-handed orthonormal 3x3 basis with +X=forward and +Z aligned toward up."""
    if forward.length_squared < 1e-10 or up.length_squared < 1e-10:
        return None
    x = forward.normalized()
    y = up.cross(x)
    if y.length_squared < 1e-10:
        return None
    y.normalize()
    z = x.cross(y)
    return Matrix(((x.x, y.x, z.x), (x.y, y.y, z.y), (x.z, y.z, z.z)))


def _source_index_for_soma(soma_name: str, source_by_name: Dict[str, int]) -> Optional[int]:
    if soma_name in source_by_name:
        return source_by_name[soma_name]
    alias = _SOMA_TO_MIXAMO52.get(soma_name)
    if alias and alias in source_by_name:
        return source_by_name[alias]
    for candidate in (soma_name, alias):
        if not candidate:
            continue
        for k, idx in source_by_name.items():
            if k.rsplit(":", 1)[-1] == candidate:
                return idx
    return None


def _find_mixamo_prefix(bone_names: set) -> Optional[str]:
    for name in bone_names:
        if name == "Hips" or name.endswith(":Hips"):
            prefix = name[:-4]
            if all((prefix + req) in bone_names for req in ("Hips", "Spine", "LeftUpLeg", "RightUpLeg", "LeftArm", "RightArm")):
                return prefix
    return None


@dataclass
class _BoneMap:
    control: str
    semantic: str
    soma_name: str
    parent_semantic: Optional[str]
    source_index: int
    rest_sem_rot: Matrix
    rot_ref: Matrix
    rest_ctrl_rot: Matrix
    rest_ctrl_mat: Matrix
    ctrl_parent_rest_mat: Optional[Matrix]
    ctrl_offset: Matrix
    is_pelvis: bool = False
    is_finger: bool = False
    aim_src_idx: Optional[int] = None
    aim_tgt_rest_dir: Optional[Vector] = None


class TargetHold:
    """Non-destructively suspends an armature's Action, NLA, Rigify switches, and shape keys."""

    def __init__(self, target) -> None:
        self.target = target
        self._restored = False
        self._saved_action = None
        self._saved_slot = None
        self._saved_nla_mutes: List[Tuple[Any, bool]] = []
        self._saved_switches: List[Tuple[str, str, Any]] = []
        self._saved_pose: Dict[str, Tuple[Vector, Quaternion, Euler, Tuple[float, ...], Vector, str]] = {}
        self._saved_shapes: List[Tuple[Any, float]] = []

        if target is None or target.type != "ARMATURE":
            return

        ad = target.animation_data
        if ad is not None:
            self._saved_action = ad.action
            self._saved_slot = getattr(ad, "action_slot", None)
            for track in ad.nla_tracks:
                self._saved_nla_mutes.append((track, bool(track.mute)))
                track.mute = True
            ad.action = None

        for pb in target.pose.bones:
            self._saved_pose[pb.name] = (
                pb.location.copy(),
                pb.rotation_quaternion.copy(),
                pb.rotation_euler.copy(),
                tuple(pb.rotation_axis_angle),
                pb.scale.copy(),
                pb.rotation_mode,
            )
            pb.matrix_basis = Matrix.Identity(4)

        for obj in bpy.data.objects:
            if obj.type != "MESH" or not obj.data or not obj.data.shape_keys:
                continue
            bound = obj.parent == target or any(
                m.type == "ARMATURE" and m.object == target for m in obj.modifiers
            )
            if bound:
                for kb in obj.data.shape_keys.key_blocks:
                    self._saved_shapes.append((kb, float(kb.value)))

    def apply_switches(self, switches: Sequence[Tuple[str, str, float]]) -> None:
        if self.target is None:
            return
        for bone_name, prop_name, value in switches:
            pb = self.target.pose.bones.get(bone_name)
            if pb is not None and prop_name in pb:
                self._saved_switches.append((bone_name, prop_name, pb[prop_name]))
                pb[prop_name] = value

    def restore(self, keep_action=None, keep_slot=None) -> None:
        if self._restored or self.target is None:
            return
        self._restored = True
        try:
            if self.target.name not in bpy.data.objects:
                return
        except ReferenceError:
            return

        for pb in self.target.pose.bones:
            saved = self._saved_pose.get(pb.name)
            if saved is not None:
                loc, quat, euler, aa, scl, mode = saved
                pb.rotation_mode = mode
                pb.location = loc
                pb.rotation_quaternion = quat
                pb.rotation_euler = euler
                pb.rotation_axis_angle = aa
                pb.scale = scl

        for bone_name, prop_name, orig_val in reversed(self._saved_switches):
            pb = self.target.pose.bones.get(bone_name)
            if pb is not None and prop_name in pb:
                pb[prop_name] = orig_val

        for kb, val in self._saved_shapes:
            try:
                kb.value = val
            except ReferenceError:
                pass

        ad = self.target.animation_data
        if keep_action is not None:
            if ad is None:
                ad = self.target.animation_data_create()
            if self._saved_action is not None and self._saved_action != keep_action and self._saved_action.users == 0:
                self._saved_action.use_fake_user = True
            ad.action = keep_action
            if keep_slot is not None and hasattr(ad, "action_slot"):
                ad.action_slot = keep_slot
        elif ad is not None:
            ad.action = self._saved_action
            if self._saved_slot is not None and hasattr(ad, "action_slot"):
                try:
                    ad.action_slot = self._saved_slot
                except Exception:
                    pass
            for track, was_muted in self._saved_nla_mutes:
                try:
                    track.mute = was_muted
                except ReferenceError:
                    pass


def _create_fallback_armature(context, actor: live_link.LiveActorFrame):
    arm_data = bpy.data.armatures.new("MS_Live_Stream")
    obj = bpy.data.objects.new("MS_Live_Stream", arm_data)
    context.collection.objects.link(obj)

    prev_active = context.view_layer.objects.active
    prev_mode = prev_active.mode if prev_active else "OBJECT"
    if prev_active and prev_mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")

    rest_mats = [_mat34_to_matrix(v) for v in actor.rest]
    children_map: Dict[int, List[int]] = {}
    for i, p in enumerate(actor.parents):
        if p >= 0:
            children_map.setdefault(p, []).append(i)

    edit_bones = []
    for i, name in enumerate(actor.names):
        eb = arm_data.edit_bones.new(name)
        head = rest_mats[i].translation
        kids = children_map.get(i, [])
        if kids:
            tail = sum((rest_mats[k].translation for k in kids), Vector()) / len(kids)
            if (tail - head).length < 0.01:
                tail = head + Vector((0.0, 0.0, 0.08))
        else:
            tail = head + Vector((0.0, 0.0, 0.08))
        eb.head = head
        eb.tail = tail
        edit_bones.append(eb)

    for i, p in enumerate(actor.parents):
        if 0 <= p < len(edit_bones):
            edit_bones[i].parent = edit_bones[p]

    bpy.ops.object.mode_set(mode="OBJECT")
    if prev_active and prev_active.name in bpy.data.objects:
        context.view_layer.objects.active = prev_active
    obj.show_in_front = True
    return obj


class LiveRetargetSession:
    """Drives a target rig (or fallback stream armature) in real time from Live Link frames."""

    def __init__(self, target=None) -> None:
        self.requested_target = target
        self.active_target = target
        self.created_fallback: bool = False
        self.hold: Optional[TargetHold] = None
        self._calibrated_rig: str = ""
        self._bone_maps: List[_BoneMap] = []
        self._bone_maps_by_ctrl: Dict[str, _BoneMap] = {}
        self._topo_bones: List[Tuple[str, Optional[str], Matrix, Matrix]] = []
        self._source_rest_rots_inv: List[Matrix] = []
        self._source_rest_hips: Vector = Vector()
        self._source_hips_idx: int = 0
        self._align_mat: Matrix = Matrix.Identity(3)
        self._travel_scale: float = 1.0
        self._target_rest_hips: Vector = Vector()
        self._shape_lookup: Dict[str, List[Any]] = {}
        self._fallback_bind_inv: List[Matrix] = []
        self._fallback_names: Tuple[str, ...] = ()
        self._fallback_parents: Tuple[int, ...] = ()

    def _collect_shape_keys(self, target) -> None:
        self._shape_lookup.clear()
        if target is None:
            return
        for obj in bpy.data.objects:
            if obj.type != "MESH" or not obj.data or not obj.data.shape_keys:
                continue
            bound = obj.parent == target or any(
                m.type == "ARMATURE" and m.object == target for m in obj.modifiers
            )
            if bound:
                for kb in obj.data.shape_keys.key_blocks:
                    self._shape_lookup.setdefault(kb.name.lower(), []).append(kb)

    def _detect_target_mapping(self, target):
        """Return (display_name, pelvis_sem, legs_pair, ground_bones, switches, semantic_control_soma_list) or None."""
        # 1. Prefer MotionSmith Animate's full profile detector if Animate is installed
        anim_mod = _animate_module()
        if anim_mod:
            try:
                rt = importlib.import_module(anim_mod + ".retarget")
                prof = importlib.import_module(anim_mod + ".profiles")
                found = rt.detect(target)
                if found is not None:
                    pelvis_sem = found.bone(found.profile.pelvis)
                    legs = (found.bone(found.profile.legs[0]), found.bone(found.profile.legs[1]))
                    ground = tuple(found.bone(n) for n in (*found.profile.ground_bones, *found.profile.feet))
                    switches = tuple((found.bone(b), prop, val) for b, prop, val in found.profile.switches)
                    pairs = prof.bone_pairs(found, rt.rig_parents(target), include_fingers=bool(found.profile.finger_chains))
                    triples = []
                    for semantic, soma_name in pairs:
                        if semantic == pelvis_sem and found.profile.pelvis_control:
                            ctrl_key = found.profile.pelvis_control
                        else:
                            ctrl_key = found.profile.control_of(semantic[len(found.prefix):])
                        if not ctrl_key:
                            continue
                        triples.append((semantic, found.bone(ctrl_key), soma_name))
                    return found.profile.display_name, pelvis_sem, legs, ground, switches, triples
            except Exception as exc:
                log.debug("Animate profile lookup skipped (%s); using standalone matcher", exc)

        bone_names = set(target.data.bones.keys())

        # 2. Standalone Rigify detection
        if all(b in bone_names for b in ("ORG-spine", "torso", "ORG-thigh.L", "ORG-thigh.R", "upper_arm_fk.L")):
            triples = [
                (sem, ctrl, soma)
                for sem, ctrl, soma in _STANDALONE_RIGIFY_TUPLES
                if sem in bone_names and ctrl in bone_names
            ]
            return (
                "Rigify (Standalone)",
                "ORG-spine",
                ("ORG-thigh.L", "ORG-thigh.R"),
                ("ORG-toe.L", "ORG-toe.R", "ORG-foot.L", "ORG-foot.R"),
                _RIGIFY_SWITCHES,
                triples,
            )

        # 3. Standalone Mixamo / Quick Rig detection (prefixed or unprefixed)
        prefix = _find_mixamo_prefix(bone_names)
        if prefix is not None:
            triples = [
                (prefix + sem, prefix + sem, soma)
                for sem, soma in (*_STANDALONE_MIXAMO_PAIRS, *_STANDALONE_MIXAMO_FINGER_PAIRS)
                if (prefix + sem) in bone_names
            ]
            return (
                "Mixamo (Standalone)",
                prefix + "Hips",
                (prefix + "LeftUpLeg", prefix + "RightUpLeg"),
                (prefix + "LeftToeBase", prefix + "RightToeBase", prefix + "LeftFoot", prefix + "RightFoot"),
                (),
                triples,
            )

        return None

    def calibrate(self, context, actor: live_link.LiveActorFrame) -> None:
        self._calibrated_rig = actor.rig
        rest_mats = [_mat34_to_matrix(v) for v in actor.rest]
        self._source_rest_rots_inv = [m.to_3x3().transposed() for m in rest_mats]
        source_by_name = {name: i for i, name in enumerate(actor.names)}

        target = self.requested_target
        mapping = self._detect_target_mapping(target) if (target is not None and target.type == "ARMATURE") else None

        if mapping is None:
            if not self.created_fallback or self.active_target is None or self.active_target.name not in bpy.data.objects:
                self.active_target = _create_fallback_armature(context, actor)
                self.created_fallback = True
            self._bone_maps = []
            self._fallback_names = actor.names
            self._fallback_parents = actor.parents
            self._fallback_bind_inv = []
            for i, name in enumerate(actor.names):
                bone = self.active_target.data.bones.get(name)
                if bone is None:
                    self._fallback_bind_inv.append(Matrix.Identity(4))
                elif bone.parent is not None:
                    self._fallback_bind_inv.append((bone.parent.matrix_local.inverted() @ bone.matrix_local).inverted())
                else:
                    self._fallback_bind_inv.append(bone.matrix_local.inverted())
            return

        profile_name, pelvis_sem, (l_leg_bone, r_leg_bone), ground_bones, switches, triples = mapping
        self.active_target = target
        if self.hold is None:
            self.hold = TargetHold(target)
        if switches:
            self.hold.apply_switches(switches)
        self._collect_shape_keys(target)

        # Facing alignment between source stream rest and target rig rest (Blender Z-up)
        src_l_idx = _source_index_for_soma("LeftLeg", source_by_name)
        src_r_idx = _source_index_for_soma("RightLeg", source_by_name)
        if src_l_idx is not None and src_r_idx is not None:
            src_facing = coords.snap_to_axis(coords.facing_from_legs(
                tuple(rest_mats[src_l_idx].translation), tuple(rest_mats[src_r_idx].translation),
            ))
        else:
            src_facing = coords.BLENDER_FORWARD

        tgt_l = target.data.bones[l_leg_bone].head_local
        tgt_r = target.data.bones[r_leg_bone].head_local
        tgt_facing = coords.snap_to_axis(coords.facing_from_legs(tuple(tgt_l), tuple(tgt_r)))
        yaw = coords.yaw_between(src_facing, tgt_facing)
        self._align_mat = Quaternion((0.0, 0.0, 1.0), yaw).to_matrix()

        # Pelvis travel scale from hip height above feet
        self._source_hips_idx = _source_index_for_soma("Hips", source_by_name) or 0
        self._source_rest_hips = rest_mats[self._source_hips_idx].translation.copy()
        src_foot_vals = [
            rest_mats[idx].translation.z
            for name in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")
            if (idx := _source_index_for_soma(name, source_by_name)) is not None
        ]
        src_foot_z = min(src_foot_vals) if src_foot_vals else 0.0
        tgt_pelvis_bone = target.data.bones[pelvis_sem]
        self._target_rest_hips = tgt_pelvis_bone.head_local.copy()
        tgt_foot_vals = [
            target.data.bones[name].head_local.z
            for name in ground_bones
            if name in target.data.bones
        ]
        tgt_foot_z = min(tgt_foot_vals) if tgt_foot_vals else 0.0
        try:
            self._travel_scale = coords.hip_height_ratio(
                self._target_rest_hips.z, tgt_foot_z, self._source_rest_hips.z, src_foot_z,
            )
        except ValueError:
            self._travel_scale = 1.0

        self._bone_maps = []
        self._bone_maps_by_ctrl = {}
        soma_to_semantic: Dict[str, str] = {}
        soma_to_bm: Dict[str, _BoneMap] = {}
        tb = target.data.bones
        for semantic, ctrl_name, soma_name in triples:
            src_idx = _source_index_for_soma(soma_name, source_by_name)
            if src_idx is None or semantic not in tb or ctrl_name not in tb or ctrl_name in self._bone_maps_by_ctrl:
                continue
            sem_bone = tb[semantic]
            ctrl_bone = tb[ctrl_name]
            rest_sem_rot = sem_bone.matrix_local.to_3x3()
            rest_ctrl_mat = ctrl_bone.matrix_local.copy()
            rest_ctrl_rot = rest_ctrl_mat.to_3x3()
            parent_mat = ctrl_bone.parent.matrix_local.copy() if ctrl_bone.parent else None
            bm = _BoneMap(
                control=ctrl_name,
                semantic=semantic,
                soma_name=soma_name,
                parent_semantic=sem_bone.parent.name if sem_bone.parent else None,
                source_index=src_idx,
                rest_sem_rot=rest_sem_rot,
                rot_ref=rest_sem_rot.copy(),
                rest_ctrl_rot=rest_ctrl_rot,
                rest_ctrl_mat=rest_ctrl_mat,
                ctrl_parent_rest_mat=parent_mat,
                ctrl_offset=rest_sem_rot.transposed() @ rest_ctrl_rot,
                is_pelvis=(semantic == pelvis_sem),
                is_finger=(soma_name in _SOMA_FINGER_NAMES),
            )
            self._bone_maps.append(bm)
            self._bone_maps_by_ctrl[ctrl_name] = bm
            soma_to_semantic.setdefault(soma_name, semantic)
            soma_to_bm.setdefault(soma_name, bm)

        # Aim-swing targets for limbs (aligns A-pose target rigs cleanly to live/T-pose stream).
        for bm in self._bone_maps:
            child_soma = _AIM_CHILD_BY_SOMA.get(bm.soma_name)
            if not child_soma:
                continue
            child_src = _source_index_for_soma(child_soma, source_by_name)
            child_sem = soma_to_semantic.get(child_soma)
            if child_src is not None and child_sem in tb:
                vec = tb[child_sem].head_local - tb[bm.semantic].head_local
                if vec.length_squared > 1e-10:
                    bm.aim_src_idx = child_src
                    bm.aim_tgt_rest_dir = vec

        # 3-DOF anatomical palm & finger basis calibration (matches V2 RGBMoCapSolver):
        # ignores unrelated bone-roll and maps source/target palm planes & phalanx axes directly.
        palm_sides = 0
        for side in ("Left", "Right"):
            sh = _source_index_for_soma(f"{side}Hand", source_by_name)
            si = _source_index_for_soma(f"{side}HandIndex2", source_by_name)
            sm = _source_index_for_soma(f"{side}HandMiddle2", source_by_name)
            sp = _source_index_for_soma(f"{side}HandPinky2", source_by_name)
            hand_bm = soma_to_bm.get(f"{side}Hand")
            ti = soma_to_semantic.get(f"{side}HandIndex2")
            tm = soma_to_semantic.get(f"{side}HandMiddle2")
            tp = soma_to_semantic.get(f"{side}HandPinky2")
            if None in (sh, si, sm, sp, hand_bm, ti, tm, tp):
                continue
            src_palm = _make_basis_xy(
                rest_mats[sm].translation - rest_mats[sh].translation,
                rest_mats[si].translation - rest_mats[sp].translation,
            )
            tgt_palm = _make_basis_xy(
                tb[tm].head_local - tb[hand_bm.semantic].head_local,
                tb[ti].head_local - tb[tp].head_local,
            )
            if src_palm is None or tgt_palm is None:
                continue
            palm_sides += 1
            hand_bm.rot_ref = self._align_mat @ src_palm @ tgt_palm.transposed() @ hand_bm.rest_sem_rot
            sn = Vector(src_palm.col[2])
            tn = Vector(tgt_palm.col[2])
            for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                nums = (1, 2, 3) if finger == "Thumb" else (2, 3, 4)
                for idx_in_f, k in enumerate(nums):
                    f_bm = soma_to_bm.get(f"{side}Hand{finger}{k}")
                    if f_bm is None:
                        continue
                    f_bone = tb[f_bm.semantic]
                    next_sem = soma_to_semantic.get(f"{side}Hand{finger}{nums[idx_in_f + 1]}") if idx_in_f + 1 < len(nums) else None
                    if next_sem and next_sem in tb:
                        t_fwd = tb[next_sem].head_local - f_bone.head_local
                    else:
                        t_fwd = f_bone.tail_local - f_bone.head_local
                        if t_fwd.length_squared < 1e-10 and f_bone.parent is not None:
                            t_fwd = f_bone.head_local - f_bone.parent.head_local

                    next_src = _source_index_for_soma(f"{side}Hand{finger}{nums[idx_in_f + 1]}", source_by_name) if idx_in_f + 1 < len(nums) else None
                    if next_src is not None:
                        s_fwd = rest_mats[next_src].translation - rest_mats[f_bm.source_index].translation
                    else:
                        prev_src = _source_index_for_soma(f"{side}Hand{finger}{nums[idx_in_f - 1]}", source_by_name) if idx_in_f > 0 else None
                        if prev_src is not None:
                            s_fwd = rest_mats[f_bm.source_index].translation - rest_mats[prev_src].translation
                        else:
                            s_fwd = Vector(rest_mats[f_bm.source_index].to_3x3().col[1])

                    s_bone = _make_basis_xz(s_fwd, sn)
                    t_bone = _make_basis_xz(t_fwd, tn)
                    if s_bone is not None and t_bone is not None:
                        f_bm.rot_ref = self._align_mat @ s_bone @ t_bone.transposed() @ f_bm.rest_sem_rot

        # Parent-first traversal of ALL bones so unmapped intermediate bones (e.g. Quick Rig
        # metacarpals, twist bones, breasts) propagate ancestor rotations accurately to children.
        self._topo_bones = []
        visited = set()

        def _visit(bone) -> None:
            if bone.name in visited:
                return
            if bone.parent is not None:
                _visit(bone.parent)
                p_name = bone.parent.name
                p_rot = bone.parent.matrix_local.to_3x3()
                r_rot = bone.matrix_local.to_3x3()
                rel_rot = p_rot.transposed() @ r_rot
            else:
                p_name = None
                r_rot = bone.matrix_local.to_3x3()
                rel_rot = r_rot.copy()
            visited.add(bone.name)
            self._topo_bones.append((bone.name, p_name, r_rot, rel_rot))

        for bone in tb:
            _visit(bone)

        log.info(
            "[MS][Live] stage=Calibrate target=%s profile=%s mapped=%d palms=%d topo=%d yaw_deg=%.1f scale=%.3f",
            target.name, profile_name, len(self._bone_maps), palm_sides, len(self._topo_bones),
            math.degrees(yaw), self._travel_scale,
        )

    def apply_pose(
        self,
        context,
        actor: live_link.LiveActorFrame,
        pose_mats: Sequence[Tuple[float, ...]],
        apply_face: bool = True,
        apply_fingers: bool = True,
    ) -> None:
        if actor.rig != self._calibrated_rig or self.active_target is None or self.active_target.name not in bpy.data.objects:
            self.calibrate(context, actor)

        target = self.active_target
        if target is None:
            return

        mats = [_mat34_to_matrix(v) for v in pose_mats]

        if not self._bone_maps:
            inverses = [m.inverted() for m in mats]
            for i, (name, parent) in enumerate(zip(self._fallback_names, self._fallback_parents)):
                pb = target.pose.bones.get(name)
                if pb is None:
                    continue
                rel = inverses[parent] @ mats[i] if parent >= 0 else mats[i]
                pb.matrix_basis = self._fallback_bind_inv[i] @ rel
            return

        align = self._align_mat
        align_t = align.transposed()
        world_rot: Dict[str, Matrix] = {}
        pbones = target.pose.bones
        by_ctrl = self._bone_maps_by_ctrl
        ident3 = Matrix.Identity(3)
        ident4 = Matrix.Identity(4)

        for name, parent_name, rest_rot, rest_rel_rot in self._topo_bones:
            parent_rot = world_rot[parent_name] if parent_name is not None else ident3
            bm = by_ctrl.get(name)
            if bm is None:
                world_rot[name] = parent_rot @ rest_rel_rot
                continue

            pb = pbones.get(name)
            if pb is None:
                world_rot[name] = parent_rot @ rest_rel_rot
                continue

            if bm.is_finger and not apply_fingers:
                pb.matrix_basis = ident4
                world_rot[name] = parent_rot @ rest_rel_rot
                continue

            src_pose_rot = mats[bm.source_index].to_3x3()
            delta_world = align @ (src_pose_rot @ self._source_rest_rots_inv[bm.source_index]) @ align_t
            des_sem_rot = delta_world @ bm.rot_ref
            if bm.aim_src_idx is not None and bm.aim_tgt_rest_dir is not None:
                before = delta_world @ bm.aim_tgt_rest_dir
                after = align @ (mats[bm.aim_src_idx].translation - mats[bm.source_index].translation)
                if before.length_squared > 1e-10 and after.length_squared > 1e-10:
                    swing = before.normalized().rotation_difference(after.normalized()).to_matrix()
                    des_sem_rot = swing @ des_sem_rot

            des_ctrl_rot = des_sem_rot @ bm.ctrl_offset
            world_rot[name] = des_ctrl_rot

            local_rot_mat = rest_rel_rot.transposed() @ (parent_rot.transposed() @ des_ctrl_rot)
            q = local_rot_mat.to_quaternion()
            if pb.rotation_mode == "QUATERNION":
                pb.rotation_quaternion = q
            elif pb.rotation_mode == "AXIS_ANGLE":
                axis, angle = q.to_axis_angle()
                pb.rotation_axis_angle = (angle, axis.x, axis.y, axis.z)
            else:
                pb.rotation_euler = q.to_euler(pb.rotation_mode, pb.rotation_euler)

            if bm.is_pelvis:
                disp_src = mats[self._source_hips_idx].translation - self._source_rest_hips
                disp_tgt = (align @ disp_src) * self._travel_scale
                basis_rot = (parent_rot @ rest_rel_rot) if parent_name is not None else rest_rot
                pb.location = basis_rot.transposed() @ disp_tgt

        if apply_face and actor.face:
            for key_name, weight in actor.face.items():
                for sk in self._shape_lookup.get(key_name.lower(), ()):
                    try:
                        sk.value = max(0.0, min(1.0, float(weight)))
                    except ReferenceError:
                        pass

    def stop(self, keep_action=None, keep_slot=None) -> None:
        if self.hold is not None:
            self.hold.restore(keep_action=keep_action, keep_slot=keep_slot)
            self.hold = None
        self._calibrated_rig = ""
        self._bone_maps = []
        self._bone_maps_by_ctrl = {}
        self._topo_bones = []


def _stream_frames_to_soma77_bvh(
    raw_frames: Sequence[Tuple[float, live_link.LiveActorFrame, Sequence[Tuple[float, ...]]]],
    bvh_path: Path,
    fps: float = 30.0,
) -> int:
    """Convert recorded Blender Z-up stream frames to a canonical SOMA77 BVH for Mocap/Animate Libraries."""
    if not raw_frames:
        raise ValueError("No frames recorded.")
    first_actor = raw_frames[0][1]
    src_by_name = {name: i for i, name in enumerate(first_actor.names)}
    rest_mats = [_mat34_to_matrix(v) for v in first_actor.rest]
    rest_rots_inv = [m.to_3x3().transposed() for m in rest_mats]
    hips_idx = _source_index_for_soma("Hips", src_by_name) or 0
    rest_hips_pos = rest_mats[hips_idx].translation

    l_idx = _source_index_for_soma("LeftLeg", src_by_name)
    r_idx = _source_index_for_soma("RightLeg", src_by_name)
    if l_idx is not None and r_idx is not None:
        src_facing = coords.snap_to_axis(coords.facing_from_legs(
            tuple(rest_mats[l_idx].translation), tuple(rest_mats[r_idx].translation),
        ))
    else:
        src_facing = coords.BLENDER_FORWARD
    yaw = coords.yaw_between(src_facing, coords.BLENDER_FORWARD)
    align = Quaternion((0.0, 0.0, 1.0), yaw).to_matrix()
    align_t = align.transposed()
    tpose = soma77_tpose.tpose_kimodo(soma77_bvh.PARENTS)

    bvh_frames = []
    for _t, _actor, pose_vals in raw_frames:
        mats = [_mat34_to_matrix(v) for v in pose_vals]
        hips_bl = align @ (mats[hips_idx].translation - Vector((rest_hips_pos.x, rest_hips_pos.y, 0.0)))
        hips_k = coords.blender_to_kimodo_position((hips_bl.x, hips_bl.y, hips_bl.z))
        hips_cm = (hips_k[0] * 100.0, hips_k[1] * 100.0, hips_k[2] * 100.0)

        delta_k: Dict[str, Any] = {}
        rot_dict: Dict[str, Any] = {soma77.BVH_ROOT: soma77_bvh.IDENTITY}
        for j, soma_name in enumerate(soma77.BONE_NAMES):
            src_idx = _source_index_for_soma(soma_name, src_by_name)
            if src_idx is not None:
                delta_bl = align @ (mats[src_idx].to_3x3() @ rest_rots_inv[src_idx]) @ align_t
                delta_bl_t = tuple(tuple(float(delta_bl[r][c]) for c in range(3)) for r in range(3))
                d_k = coords.blender_to_kimodo_matrix(delta_bl_t)
            else:
                parent_idx = soma77.PARENT_INDICES[j]
                d_k = delta_k[soma77.BONE_NAMES[parent_idx]] if parent_idx >= 0 else soma77_bvh.IDENTITY
            delta_k[soma_name] = d_k
            rot_dict[soma_name] = soma77_tpose.matmul(d_k, tpose[soma_name][0])
        bvh_frames.append((hips_cm, rot_dict))

    bvh_path.parent.mkdir(parents=True, exist_ok=True)
    soma77_bvh.write(bvh_path, bvh_frames, fps=fps)
    return len(bvh_frames)


class LiveTakeRecorder:
    """Buffers live frames and bakes a native Blender 5.2 slotted Action (+ optional Mocap Library take)."""

    def __init__(self) -> None:
        self.recording: bool = False
        self.start_time: float = 0.0
        self._last_frame_num: int = -1
        self._pose_samples: List[Tuple[float, Dict[str, Tuple[str, Tuple[float, ...], Tuple[float, ...]]]]] = []
        self._raw_frames: List[Tuple[float, live_link.LiveActorFrame, List[Tuple[float, ...]]]] = []
        self._tracked_bones: List[str] = []

    @property
    def frame_count(self) -> int:
        return len(self._pose_samples)

    def start(self, target, tracked_bones: Optional[Sequence[str]] = None) -> None:
        self.recording = True
        self.start_time = time.monotonic()
        self._last_frame_num = -1
        self._pose_samples.clear()
        self._raw_frames.clear()
        self._tracked_bones = list(tracked_bones) if tracked_bones else [pb.name for pb in target.pose.bones]

    def sample(
        self,
        target,
        actor: live_link.LiveActorFrame,
        pose_mats: Sequence[Tuple[float, ...]],
        now: Optional[float] = None,
    ) -> None:
        if not self.recording or target is None:
            return
        if actor.frame == self._last_frame_num and self._pose_samples:
            return
        self._last_frame_num = actor.frame
        elapsed = (time.monotonic() if now is None else now) - self.start_time
        snap: Dict[str, Tuple[str, Tuple[float, ...], Tuple[float, ...]]] = {}
        for name in self._tracked_bones:
            pb = target.pose.bones.get(name)
            if pb is None:
                continue
            mode = pb.rotation_mode
            if mode == "QUATERNION":
                rot = tuple(float(v) for v in pb.rotation_quaternion)
            elif mode == "AXIS_ANGLE":
                rot = tuple(float(v) for v in pb.rotation_axis_angle)
            else:
                rot = tuple(float(v) for v in pb.rotation_euler)
            loc = tuple(float(v) for v in pb.location)
            snap[name] = (mode, rot, loc)
        self._pose_samples.append((max(0.0, elapsed), snap))
        self._raw_frames.append((max(0.0, elapsed), actor, [tuple(m) for m in pose_mats]))

    def finish(
        self,
        context,
        target,
        action_name: str = "MS_LiveTake",
        library_root: Optional[Path] = None,
        output_root: Optional[Path] = None,
        save_to_library: bool = True,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        self.recording = False
        if not self._pose_samples:
            raise ValueError("No frames were recorded.")

        fps = context.scene.render.fps / (context.scene.render.fps_base or 1.0)
        start_frame = float(context.scene.frame_current)

        action = bpy.data.actions.new(name=action_name)
        slot = action.slots.new(id_type="OBJECT", name=target.name)
        cbag = anim_utils.action_ensure_channelbag_for_slot(action, slot)

        prev_quat: Dict[str, Tuple[float, float, float, float]] = {}
        fcurves: Dict[Tuple[str, int], Any] = {}

        def _fc(data_path: str, index: int):
            key = (data_path, index)
            fc = fcurves.get(key)
            if fc is None:
                fc = cbag.fcurves.new(data_path, index=index)
                fcurves[key] = fc
            return fc

        n_frames = len(self._pose_samples)
        for sample_i, (elapsed, snap) in enumerate(self._pose_samples):
            frame_num = start_frame + (elapsed * fps if elapsed > 0.0 else float(sample_i))
            for bone_name, (mode, rot, loc) in snap.items():
                base = f'pose.bones["{bone_name}"]'
                if mode == "QUATERNION":
                    q = rot
                    pq = prev_quat.get(bone_name)
                    if pq is not None and sum(a * b for a, b in zip(pq, q)) < 0.0:
                        q = (-q[0], -q[1], -q[2], -q[3])
                    prev_quat[bone_name] = q
                    for i, v in enumerate(q):
                        _fc(f"{base}.rotation_quaternion", i).keyframe_points.insert(frame_num, v, options={"FAST"})
                elif mode == "AXIS_ANGLE":
                    for i, v in enumerate(rot):
                        _fc(f"{base}.rotation_axis_angle", i).keyframe_points.insert(frame_num, v, options={"FAST"})
                else:
                    for i, v in enumerate(rot):
                        _fc(f"{base}.rotation_euler", i).keyframe_points.insert(frame_num, v, options={"FAST"})
                if any(abs(v) > 1e-6 for v in loc):
                    for i, v in enumerate(loc):
                        _fc(f"{base}.location", i).keyframe_points.insert(frame_num, v, options={"FAST"})

        for fc in fcurves.values():
            fc.update()

        duration_s = float(self._pose_samples[-1][0]) if n_frames > 1 else 0.0
        library_id = ""
        bvh_out = ""
        if save_to_library and self._raw_frames and library_root is not None:
            try:
                take_dir = (output_root or library_root / "_staging") / f"live_{int(time.time())}"
                bvh_path = take_dir / "motion.bvh"
                saved_frames = _stream_frames_to_soma77_bvh(self._raw_frames, bvh_path, fps=30.0)
                meta = {
                    "format": "motionsmith_mocap_job_v1",
                    "skeleton": "somaskel77",
                    "space": "kimodo_y_up_cm",
                    "frames": saved_frames,
                    "fps": 30.0,
                    "source": "live_link_pear",
                    "model": "pear",
                }
                (take_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                library_id = library.save(library_root, str(bvh_path), action_name)
                bvh_out = str(bvh_path)
            except Exception as exc:
                log.warning("[MS][Live] stage=SaveLibrary result=FAILED error=%s", exc)

        stats = {
            "action": action.name,
            "frames": n_frames,
            "curves": len(fcurves),
            "duration_s": duration_s,
            "library_id": library_id,
            "bvh_path": bvh_out,
        }
        log.info(
            "[MS][Live] stage=RecordFinish target=%s action=%s frames=%d curves=%d library_id=%s",
            target.name, action.name, n_frames, len(fcurves), library_id,
        )
        return action, slot, stats
