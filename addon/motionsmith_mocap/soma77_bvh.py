# SPDX-License-Identifier: GPL-3.0-or-later
"""Writes SOMA77 motion as a worker-style motion.bvh (Phase 16). Pure Python: no bpy or mathutils.

The file matches the worker's: ROOT "Root" (6 channels, at the origin), Hips with 6 channels (its position is the
absolute pelvis position), every other joint 3 channels Zrotation Yrotation Xrotation, the joint OFFSETs of
soma77_tpose, Kimodo space, centimetres. A frame gives each joint's global rotation in Kimodo space; its BVH
channels are the rotation relative to the parent joint.
"""

import math

from . import soma77, soma77_tpose

JOINTS = tuple(soma77_tpose.OFFSETS_CM)  # BVH order: Root, then soma77.BONE_NAMES
PARENTS = {soma77.BVH_ROOT: None, soma77.PELVIS: soma77.BVH_ROOT,
           **{name: soma77.parent_of(name) for name in soma77.BONE_NAMES if name != soma77.PELVIS}}
IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_ROTATION = "Zrotation Yrotation Xrotation"


def transpose(m):
    return tuple(tuple(m[j][i] for j in range(3)) for i in range(3))


def zyx_degrees(m):
    """(z, y, x) degrees with m = Rz * Ry * Rx: the inverse of soma77_tpose.zyx_matrix."""
    y = math.asin(max(-1.0, min(1.0, -m[2][0])))
    if abs(m[2][0]) < 1.0 - 1e-9:
        x = math.atan2(m[2][1], m[2][2])
        z = math.atan2(m[1][0], m[0][0])
    else:  # gimbal lock: put the whole turn on z
        x = 0.0
        z = math.atan2(-m[0][1], m[1][1])
    return tuple(math.degrees(angle) for angle in (z, y, x))


def header() -> str:
    children = {name: [child for child in JOINTS if PARENTS[child] == name] for name in JOINTS}
    lines = ["HIERARCHY"]

    def joint(name, depth):
        pad = "  " * depth
        lines.append(f"{pad}{'ROOT' if depth == 0 else 'JOINT'} {name}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}  OFFSET {' '.join(repr(float(v)) for v in soma77_tpose.OFFSETS_CM[name])}")
        if name in (soma77.BVH_ROOT, soma77.PELVIS):
            lines.append(f"{pad}  CHANNELS 6 Xposition Yposition Zposition {_ROTATION}")
        else:
            lines.append(f"{pad}  CHANNELS 3 {_ROTATION}")
        for child in children[name]:
            joint(child, depth + 1)
        lines.append(f"{pad}}}")

    joint(soma77.BVH_ROOT, 0)
    return "\n".join(lines) + "\n"


def frame_line(hips_cm, rotations) -> str:
    """One MOTION line. `rotations`: global 3x3 rotation (rows, Kimodo space) of every joint; Root's is optional.

    Root stays at the origin; its rotation, when given, is the source's root heading (Phase 16), and the joints
    below it keep their global pose."""
    root = rotations.get(soma77.BVH_ROOT, IDENTITY)
    values = [0.0, 0.0, 0.0, *zyx_degrees(root)]
    for name in JOINTS[1:]:
        parent = rotations.get(PARENTS[name], IDENTITY)
        local = soma77_tpose.matmul(transpose(parent), rotations[name])
        if name == soma77.PELVIS:
            values += list(soma77_tpose.apply(transpose(root), hips_cm))
        values += zyx_degrees(local)
    return " ".join(f"{v:.6f}" for v in values)


def write(path, frames, fps: float) -> None:
    """`frames`: (hips position in cm, rotations) per frame, see frame_line."""
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(header())
        stream.write(f"MOTION\nFrames: {len(frames)}\nFrame Time: {1.0 / fps!r}\n")
        for hips_cm, rotations in frames:
            stream.write(frame_line(hips_cm, rotations) + "\n")
