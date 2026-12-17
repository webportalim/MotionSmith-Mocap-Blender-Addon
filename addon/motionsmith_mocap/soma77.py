# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by MotionSmith AI.
"""SOMA77, the skeleton Kimodo-SOMA writes to motion.bvh and motion_data.npz. Pure Python.

Names and parents come from KimodoSomaCanonicalData.inl; its rest transforms are in
reference/soma77/soma77_canonical.json. The worker's BVH wraps these 77 joints in an extra
ROOT "Root" (6 channels, stays at the origin); Hips also has 6 channels, every other joint
3 (Zrotation Yrotation Xrotation), in centimeters at 30 fps.
"""

BVH_ROOT = "Root"

BONE_NAMES = (
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2",
    "Head", "HeadEnd", "Jaw", "LeftEye", "RightEye", "LeftShoulder",
    "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumb1", "LeftHandThumb2", "LeftHandThumb3",
    "LeftHandThumbEnd", "LeftHandIndex1", "LeftHandIndex2", "LeftHandIndex3", "LeftHandIndex4", "LeftHandIndexEnd",
    "LeftHandMiddle1", "LeftHandMiddle2", "LeftHandMiddle3", "LeftHandMiddle4", "LeftHandMiddleEnd", "LeftHandRing1",
    "LeftHandRing2", "LeftHandRing3", "LeftHandRing4", "LeftHandRingEnd", "LeftHandPinky1", "LeftHandPinky2",
    "LeftHandPinky3", "LeftHandPinky4", "LeftHandPinkyEnd", "RightShoulder", "RightArm", "RightForeArm",
    "RightHand", "RightHandThumb1", "RightHandThumb2", "RightHandThumb3", "RightHandThumbEnd", "RightHandIndex1",
    "RightHandIndex2", "RightHandIndex3", "RightHandIndex4", "RightHandIndexEnd", "RightHandMiddle1", "RightHandMiddle2",
    "RightHandMiddle3", "RightHandMiddle4", "RightHandMiddleEnd", "RightHandRing1", "RightHandRing2", "RightHandRing3",
    "RightHandRing4", "RightHandRingEnd", "RightHandPinky1", "RightHandPinky2", "RightHandPinky3", "RightHandPinky4",
    "RightHandPinkyEnd", "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "LeftToeEnd",
    "RightLeg", "RightShin", "RightFoot", "RightToeBase", "RightToeEnd",
)

PARENT_INDICES = (
    -1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 3, 11, 12, 13, 14,
    15, 16, 17, 14, 19, 20, 21, 22, 14, 24, 25, 26, 27, 14, 29, 30,
    31, 32, 14, 34, 35, 36, 37, 3, 39, 40, 41, 42, 43, 44, 45, 42,
    47, 48, 49, 50, 42, 52, 53, 54, 55, 42, 57, 58, 59, 60, 42, 62,
    63, 64, 65, 0, 67, 68, 69, 70, 0, 72, 73, 74, 75,
)

PELVIS = "Hips"

# Kimodo's end-effector constraints (worker/constraint_builder.py).
END_EFFECTORS = ("LeftHand", "RightHand", "LeftFoot", "RightFoot")

# Source chains of the UE retarget rig IK_Soma77: the chain names are read from the asset,
# their start/end bones are inferred (the asset is binary). Kimodo animates no fingers.
RETARGET_CHAINS = {
    "Spine": ("Spine1", "Chest"),
    "Neck": ("Neck1", "Neck2"),
    "Head": ("Head", "Head"),
    "LeftClavicle": ("LeftShoulder", "LeftShoulder"),
    "LeftArm": ("LeftArm", "LeftHand"),
    "LeftLeg": ("LeftLeg", "LeftFoot"),
    "LeftToes": ("LeftToeBase", "LeftToeBase"),
    "RightClavicle": ("RightShoulder", "RightShoulder"),
    "RightArm": ("RightArm", "RightHand"),
    "RightLeg": ("RightLeg", "RightFoot"),
    "RightToes": ("RightToeBase", "RightToeBase"),
}

FINGER_CHAINS = {
    "LeftThumb": ("LeftHandThumb1", "LeftHandThumb3"),
    "LeftIndex": ("LeftHandIndex2", "LeftHandIndex4"),
    "LeftMiddle": ("LeftHandMiddle2", "LeftHandMiddle4"),
    "LeftRing": ("LeftHandRing2", "LeftHandRing4"),
    "LeftPinky": ("LeftHandPinky2", "LeftHandPinky4"),
    "RightThumb": ("RightHandThumb1", "RightHandThumb3"),
    "RightIndex": ("RightHandIndex2", "RightHandIndex4"),
    "RightMiddle": ("RightHandMiddle2", "RightHandMiddle4"),
    "RightRing": ("RightHandRing2", "RightHandRing4"),
    "RightPinky": ("RightHandPinky2", "RightHandPinky4"),
}


def parent_of(name: str) -> str | None:
    parent = PARENT_INDICES[BONE_NAMES.index(name)]
    return BONE_NAMES[parent] if parent >= 0 else None
