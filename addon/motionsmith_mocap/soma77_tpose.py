# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by MotionSmith AI.
"""SOMA77 standard T-pose in the worker's BVH convention. Pure Python: no bpy or mathutils.

Data: the joint OFFSETs and the single frame of reference/soma77/somaskel77_standard_tpose.bvh, made by
Kimodo's BVH exporter from its somaskel77 assets (kimodo/assets/skeletons/somaskel77, Apache-2.0).
Kimodo space, centimetres; every joint rotates Zrotation, Yrotation, Xrotation (degrees). The motion BVHs share
these offsets. The T-pose frame's Root and Hips position channels are zero; tpose_kimodo() stands the pose on the
OFFSETs instead (Hips 1 m up, feet on the ground), whereas an importer that applies the channels as absolute
positions puts that frame's hips at the origin.
"""

import math

# Joint offset from its parent, in its parent's frame (cm). Keys are in BVH order: Root, then soma77.BONE_NAMES.
OFFSETS_CM = {
    "Root": (0.0, 0.0, 0.0),
    "Hips": (0.0, 100.0, 0.0),
    "Spine1": (5.003913, -0.037094, -0.013727),
    "Spine2": (7.125363, -0.000001, 0.0),
    "Chest": (7.594027, 0.000001, 0.0),
    "Neck1": (26.313086, -0.460272, -0.181672),
    "Neck2": (8.045911, 0.0, 0.0),
    "Head": (6.432774, 0.0, 0.0),
    "HeadEnd": (16.169773, 0.06451, 0.00362),
    "Jaw": (0.108741, 3.12938, 0.002639),
    "LeftEye": (4.45173, 8.166359, 3.206392),
    "RightEye": (4.436895, 8.135758, -3.222429),
    "LeftShoulder": (23.218927, 5.195579, 1.621656),
    "LeftArm": (15.902118, 0.000002, -0.000002),
    "LeftForeArm": (28.739307, 0.0, -0.000001),
    "LeftHand": (27.093981, -0.000004, 0.0),
    "LeftHandThumb1": (2.276781, 3.380274, 0.83384),
    "LeftHandThumb2": (4.705309, -0.000001, -0.000001),
    "LeftHandThumb3": (2.798515, 0.0, 0.000003),
    "LeftHandThumbEnd": (3.180793, 0.000004, -0.000004),
    "LeftHandIndex1": (3.247786, 2.352677, 0.137192),
    "LeftHandIndex2": (6.367095, 0.000001, 0.0),
    "LeftHandIndex3": (3.662364, 0.0, 0.0),
    "LeftHandIndex4": (2.329242, 0.000004, -0.000004),
    "LeftHandIndexEnd": (2.767823, 0.000001, 0.0),
    "LeftHandMiddle1": (3.163612, 0.945023, -0.406112),
    "LeftHandMiddle2": (6.276789, 0.000003, 0.0),
    "LeftHandMiddle3": (4.35652, -0.000001, 0.000004),
    "LeftHandMiddle4": (2.996877, 0.0, 0.000008),
    "LeftHandMiddleEnd": (2.323256, 0.000003, -0.000004),
    "LeftHandRing1": (2.882606, -0.309162, 0.107445),
    "LeftHandRing2": (6.033198, 0.0, 0.000004),
    "LeftHandRing3": (4.350578, 0.000003, 0.0),
    "LeftHandRing4": (2.651321, 0.000002, -0.000007),
    "LeftHandRingEnd": (1.937663, 0.000001, -0.000004),
    "LeftHandPinky1": (2.865315, -1.525436, 0.575687),
    "LeftHandPinky2": (5.54936, 0.000001, -0.000008),
    "LeftHandPinky3": (3.070974, 0.0, -0.000004),
    "LeftHandPinky4": (1.549672, 0.000001, 0.0),
    "LeftHandPinkyEnd": (1.952123, 0.0, 0.0),
    "RightShoulder": (23.161716, 5.296122, -1.380114),
    "RightArm": (-16.027195, -0.000002, 0.000011),
    "RightForeArm": (-28.736639, 0.000004, 0.000002),
    "RightHand": (-27.133619, 0.000006, 0.0),
    "RightHandThumb1": (-2.274328, -3.351035, -0.83067),
    "RightHandThumb2": (-4.703594, -0.000003, 0.000002),
    "RightHandThumb3": (-2.794935, -0.000004, -0.000003),
    "RightHandThumbEnd": (-3.183852, 0.000004, 0.000001),
    "RightHandIndex1": (-3.253496, -2.33755, -0.127667),
    "RightHandIndex2": (-6.344434, 0.0, 0.0),
    "RightHandIndex3": (-3.654871, 0.0, -0.000008),
    "RightHandIndex4": (-2.327586, -0.000001, 0.0),
    "RightHandIndexEnd": (-2.770001, 0.000003, 0.000008),
    "RightHandMiddle1": (-3.168223, -0.944764, 0.411762),
    "RightHandMiddle2": (-6.266691, -0.000001, -0.000004),
    "RightHandMiddle3": (-4.348901, 0.0, 0.0),
    "RightHandMiddle4": (-3.00024, 0.000002, -0.000004),
    "RightHandMiddleEnd": (-2.321477, -0.000004, -0.000004),
    "RightHandRing1": (-2.885654, 0.293261, -0.119232),
    "RightHandRing2": (-6.032835, -0.000001, -0.000004),
    "RightHandRing3": (-4.33881, 0.0, -0.000004),
    "RightHandRing4": (-2.654903, -0.000004, -0.000004),
    "RightHandRingEnd": (-1.935122, 0.0, 0.000004),
    "RightHandPinky1": (-2.866241, 1.503904, -0.60527),
    "RightHandPinky2": (-5.553177, -0.000002, 0.0),
    "RightHandPinky3": (-3.062664, -0.000001, -0.000004),
    "RightHandPinky4": (-1.546529, 0.000002, 0.000004),
    "RightHandPinkyEnd": (-1.952341, 0.0, -0.000004),
    "LeftLeg": (-8.443107, 2.567604, 10.043214),
    "LeftShin": (43.229198, 0.000001, -0.000001),
    "LeftFoot": (42.298611, 0.000001, 0.000001),
    "LeftToeBase": (14.165858, 0.000001, 0.0),
    "LeftToeEnd": (6.7141, -0.234461, 0.0),
    "RightLeg": (-8.303923, 2.592729, -10.047278),
    "RightShin": (-43.369682, 0.0, 0.000001),
    "RightFoot": (-42.260784, 0.000004, 0.000002),
    "RightToeBase": (-14.222245, -0.000002, -0.000001),
    "RightToeEnd": (-6.660062, 0.232574, -0.000002),
}

# T-pose joint rotations, (Z, Y, X) degrees, applied in that order.
TPOSE_ZYX_DEG = {
    "Root": (0.0, 0.0, 0.0),
    "Hips": (90.000015, 0.190447, 90.000015),
    "Spine1": (-0.049367, 0.000002, -0.000003),
    "Spine2": (-5.928476, 0.000003, 0.0),
    "Chest": (5.965617, 0.000005, 0.0),
    "Neck1": (16.832123, 0.00001, 0.000002),
    "Neck2": (1.051227, 0.000021, -0.000002),
    "Head": (-24.426714, 0.00004, -0.00002),
    "HeadEnd": (0.0, -0.000074, 0.000031),
    "Jaw": (0.0, 0.000079, 0.0),
    "LeftEye": (10.591609, -0.254813, 3.786458),
    "RightEye": (10.59161, 0.254972, -3.786428),
    "LeftShoulder": (-89.797417, -69.756432, 90.000076),
    "LeftArm": (20.238441, -0.000003, -0.000001),
    "LeftForeArm": (0.010685, 0.0, 0.0),
    "LeftHand": (0.000705, 0.001974, 9.711929),
    "LeftHandThumb1": (25.63982, -18.913752, 54.189365),
    "LeftHandThumb2": (-29.888294, -10.371932, 24.530975),
    "LeftHandThumb3": (0.0, 0.0, 0.0),
    "LeftHandThumbEnd": (0.0, 0.0, 0.0),
    "LeftHandIndex1": (1.560241, 0.375095, -1.404785),
    "LeftHandIndex2": (-1.574872, -0.339447, -8.297391),
    "LeftHandIndex3": (0.0, 0.0, 0.0),
    "LeftHandIndex4": (-2.345345, -3.739903, -2.252273),
    "LeftHandIndexEnd": (0.0, 0.0, 0.0),
    "LeftHandMiddle1": (-8.67981, -3.882551, -3.141247),
    "LeftHandMiddle2": (8.888707, 3.354878, -6.01506),
    "LeftHandMiddle3": (0.0, 0.0, 0.0),
    "LeftHandMiddle4": (-0.789248, -7.284322, -3.385599),
    "LeftHandMiddleEnd": (0.0, 0.0, 0.0),
    "LeftHandRing1": (-12.265104, -6.770747, -3.830508),
    "LeftHandRing2": (12.748801, 5.780301, -4.506843),
    "LeftHandRing3": (0.0, 0.0, 0.0),
    "LeftHandRing4": (-0.002127, 2.297661, 1.077049),
    "LeftHandRingEnd": (0.0, 0.0, 0.0),
    "LeftHandPinky1": (-16.652967, -16.877594, -5.817379),
    "LeftHandPinky2": (18.860149, 14.337932, 0.986289),
    "LeftHandPinky3": (0.0, 0.0, 0.0),
    "LeftHandPinky4": (1.685145, -4.636631, -1.80503),
    "LeftHandPinkyEnd": (0.0, 0.0, 0.0),
    "RightShoulder": (90.202728, -69.756447, 90.000023),
    "RightArm": (20.238436, -0.000004, 0.000001),
    "RightForeArm": (0.0107, 0.0, 0.0),
    "RightHand": (0.000699, 0.001974, 9.711931),
    "RightHandThumb1": (25.637877, -18.914114, 54.191185),
    "RightHandThumb2": (-29.887173, -10.371042, 24.529083),
    "RightHandThumb3": (0.0, 0.0, 0.0),
    "RightHandThumbEnd": (0.0, 0.0, 0.0),
    "RightHandIndex1": (1.56225, 0.379596, -1.402192),
    "RightHandIndex2": (-1.57698, -0.343967, -8.29985),
    "RightHandIndex3": (0.0, 0.0, 0.0),
    "RightHandIndex4": (-2.34452, -3.739571, -2.252151),
    "RightHandIndexEnd": (0.0, 0.0, 0.0),
    "RightHandMiddle1": (-8.679464, -3.882223, -3.141389),
    "RightHandMiddle2": (8.888346, 3.354553, -6.014992),
    "RightHandMiddle3": (0.0, 0.0, 0.0),
    "RightHandMiddle4": (-0.789031, -7.284787, -3.385969),
    "RightHandMiddleEnd": (0.0, 0.0, 0.0),
    "RightHandRing1": (-12.264912, -6.770303, -3.830586),
    "RightHandRing2": (12.748574, 5.779867, -4.506887),
    "RightHandRing3": (0.0, 0.0, 0.0),
    "RightHandRing4": (-0.001554, 2.295927, 1.076246),
    "RightHandRingEnd": (0.0, 0.0, 0.0),
    "RightHandPinky1": (-16.652271, -16.877382, -5.817612),
    "RightHandPinky2": (18.859449, 14.337789, 0.986268),
    "RightHandPinky3": (0.0, 0.0, 0.0),
    "RightHandPinky4": (1.684734, -4.633514, -1.80377),
    "RightHandPinkyEnd": (0.0, 0.0, 0.0),
    "LeftLeg": (-178.745316, 0.0, 0.0),
    "LeftShin": (3.657017, 0.0, 0.0),
    "LeftFoot": (-73.795441, 0.0, 0.0),
    "LeftToeBase": (-4.72939, 0.081156, 0.023572),
    "LeftToeEnd": (-1.000001, 0.0, 0.0),
    "RightLeg": (1.254733, 0.0, 0.0),
    "RightShin": (3.656961, 0.0, 0.0),
    "RightFoot": (-73.79541, 0.000003, 0.0),
    "RightToeBase": (-4.729202, 0.081191, 0.023583),
    "RightToeEnd": (-1.000001, 0.0, 0.0),
}


def _axis_matrix(axis, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    if axis == "X":
        return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))
    if axis == "Y":
        return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def matmul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def apply(m, v):
    return tuple(sum(m[i][k] * v[k] for k in range(3)) for i in range(3))


def zyx_matrix(z, y, x):
    """BVH channel order Zrotation Yrotation Xrotation: R = Rz * Ry * Rx."""
    return matmul(matmul(_axis_matrix("Z", z), _axis_matrix("Y", y)), _axis_matrix("X", x))


def tpose_kimodo(parents):
    """Global rotation (3x3) and position (metres) of every joint in the T-pose, Kimodo space.

    `parents` maps each BVH joint name to its parent name (None for Root).
    """
    result = {}
    for name in OFFSETS_CM:  # BVH order: parents come first
        local = zyx_matrix(*TPOSE_ZYX_DEG[name])
        offset = tuple(v * 0.01 for v in OFFSETS_CM[name])
        parent = parents[name]
        if parent is None:
            result[name] = (local, offset)
        else:
            parent_rot, parent_pos = result[parent]
            moved = apply(parent_rot, offset)
            result[name] = (matmul(parent_rot, local), tuple(p + m for p, m in zip(parent_pos, moved)))
    return result
