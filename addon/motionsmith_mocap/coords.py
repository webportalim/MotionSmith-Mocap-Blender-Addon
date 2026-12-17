# SPDX-License-Identifier: GPL-3.0-or-later
"""Kimodo <-> Blender coordinate conventions. Pure Python: no bpy or mathutils.

Kimodo: meters (its BVH: centimeters), +X anatomical left, +Y up, +Z forward.
Blender: meters, +Z up, the character faces -Y, so its left is +X.

    Blender = M * Kimodo,  M = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]   (+90 degrees about X)

Blender's BVH importer applies the same M with BVH_AXIS_FORWARD / BVH_AXIS_UP: its
axis_conversion maps the file's -Z to Blender +Y, so Kimodo's +Z (forward) lands on -Y.
Quaternions here are (w, x, y, z), mathutils order; Kimodo, the UE plugin and pose.json
store (x, y, z, w).
The UE plugin's own basis is in reference/ue_source/ThirdParty/KimodoCoordinateConverterTypes.h.
"""

import math

BVH_TO_METERS = 0.01
BVH_AXIS_FORWARD = "-Z"
BVH_AXIS_UP = "Y"


def kimodo_to_blender_position(p):
    x, y, z = p
    return (x, -z, y)


def blender_to_kimodo_position(p):
    x, y, z = p
    return (x, z, -y)


def kimodo_to_blender_quat(q):
    w, x, y, z = q
    return (w, x, -z, y)


def blender_to_kimodo_quat(q):
    w, x, y, z = q
    return (w, x, z, -y)


def kimodo_to_blender_matrix(m):
    """A 3x3 rotation (rows) from Kimodo space to Blender space: M * m * M^T."""
    columns = [kimodo_to_blender_position((m[0][j], m[1][j], m[2][j])) for j in range(3)]  # M * m
    rows = [tuple(columns[j][i] for j in range(3)) for i in range(3)]
    return tuple(kimodo_to_blender_position(row) for row in rows)  # (M * m) * M^T, row by row


def blender_to_kimodo_matrix(m):
    """A 3x3 rotation (rows) from Blender space to Kimodo space: M^T * m * M."""
    columns = [blender_to_kimodo_position((m[0][j], m[1][j], m[2][j])) for j in range(3)]  # M^T * m
    rows = [tuple(columns[j][i] for j in range(3)) for i in range(3)]
    return tuple(blender_to_kimodo_position(row) for row in rows)  # (M^T * m) * M, row by row


def yaw_between(from_xy, to_xy):
    """Signed angle (radians, counter-clockwise about +Z) that turns horizontal direction from_xy onto to_xy."""
    return math.atan2(from_xy[0] * to_xy[1] - from_xy[1] * to_xy[0], from_xy[0] * to_xy[0] + from_xy[1] * to_xy[1])


def hip_height_ratio(target_hips_z, target_feet_z, source_hips_z, source_feet_z):
    """Scale from source to target root travel: hip height above the feet, target over source."""
    source = source_hips_z - source_feet_z
    if source <= 1e-6:
        raise ValueError("Source hips are not above its feet.")
    return (target_hips_z - target_feet_z) / source


def facing_from_legs(left, right):
    """Horizontal facing (x, y) of a Blender-space body from its left and right hip joints.

    Facing = (left - right) x up: a body whose left hip is on +X faces -Y.
    """
    dx, dy = left[0] - right[0], left[1] - right[1]
    length = (dx * dx + dy * dy) ** 0.5
    if length < 1e-9:
        raise ValueError("Left and right joints coincide horizontally.")
    return (dy / length, -dx / length)


BLENDER_FORWARD = (0.0, -1.0)
AXIS_SNAP_DEG = 5.0


def snap_to_axis(facing, tolerance_deg=AXIS_SNAP_DEG):
    """A rest facing within `tolerance_deg` of a world axis, put on that axis.

    A facing estimated from the hip joints carries the model's small left/right asymmetry (1 degree on a Mixamo
    character), and a retarget turns the whole clip, travel included, by it: 18 cm of drift over a 10 m run.
    """
    angle = math.atan2(facing[1], facing[0])
    axis = round(angle / (math.pi / 2)) * (math.pi / 2)
    if abs(angle - axis) > math.radians(tolerance_deg):
        return tuple(facing)
    return (round(math.cos(axis)), round(math.sin(axis)))


def mean_facing(facings, travel=(0.0, 0.0)):
    """Unit mean of horizontal facings (x, y). Opposite facings can cancel (a half turn inside the window): then
    the last facing, then the travel direction decides; None when none of them has a direction."""
    x = sum(f[0] for f in facings)
    y = sum(f[1] for f in facings)
    for dx, dy in ((x, y), facings[-1] if facings else (0.0, 0.0), travel):
        length = (dx * dx + dy * dy) ** 0.5
        if length >= 1e-6:
            return (dx / length, dy / length)
    return None


def forward_xy(yaw):
    """Blender ground direction a body faces after turning `yaw` radians about +Z from the rest facing (-Y).

    Positive yaw turns to the body's left: forward_xy(pi / 2) is +X, the left of a body facing -Y."""
    return (math.sin(yaw), -math.cos(yaw))


def straight_idle_pose(position, facing, anchor_position, anchor_facing):
    """Continue along Blender's straight route while retaining the incoming body's heading.

    In the source armature's Blender basis, the route is -Y. Keep braking/idle motion along Y and height;
    remove lateral displacement and unintended yaw. Object placement supplies any world-route transform.
    """
    return (anchor_position[0], position[1], position[2]), yaw_between(facing, anchor_facing)


def redirected_ground_position(position, anchor, yaw):
    """Turn newly generated travel around the retained boundary in Blender ground space."""
    dx, dy = position[0] - anchor[0], position[1] - anchor[1]
    c, s = math.cos(yaw), math.sin(yaw)
    return (anchor[0] + c * dx - s * dy,
            anchor[1] + s * dx + c * dy, position[2])


def calibrated_rig_facing(facing, rest_facing):
    """Remove the rig's static hip-marker skew; a rest character's forward is Blender -Y."""
    return forward_xy(yaw_between(rest_facing, facing))


def canonical_pose_ground(pelvis_xy, facing_xy):
    """(yaw, (dx, dy)) that makes a pose canonical: move it by (dx, dy), which puts the pelvis over the origin,
    then turn it by `yaw` (radians, about +Z through the origin), which puts its facing onto Blender's -Y."""
    return yaw_between(facing_xy, BLENDER_FORWARD), (-pelvis_xy[0], -pelvis_xy[1])


def blender_ground_to_root2d_target(x, y):
    """A Blender ground point (meters) as the worker's Root2D target_ground_pos.

    The worker still takes the UE plugin's [X_UE, Y_UE] centimeters and maps them with
    X_k = -Y_UE / 100, Z_k = +X_UE / 100 (worker/constraint_builder.py).
    """
    return (-100.0 * y, -100.0 * x)


def world_route_to_local(points, origin, yaw: float = 0.0, scale: float = 1.0):
    """Express world XY waypoints around an origin in the source motion's local ground plane."""
    if not math.isfinite(yaw) or not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("Route orientation and scale must be finite and positive.")
    cosine, sine = math.cos(yaw), math.sin(yaw)
    result = []
    for x, y in points:
        dx, dy = float(x) - origin[0], float(y) - origin[1]
        result.append(((cosine * dx + sine * dy) / scale,
                       (-sine * dx + cosine * dy) / scale))
    return result


def local_route_object_matrix(origin, yaw: float, scale: float):
    """Blender 4x4 object transform placing a local route at world XY origin with yaw and uniform scale."""
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return ((scale * cosine, -scale * sine, 0.0, origin[0]),
            (scale * sine, scale * cosine, 0.0, origin[1]),
            (0.0, 0.0, scale, 0.0),
            (0.0, 0.0, 0.0, 1.0))


def root2d_route_constraints(points: list[tuple[float, float]], frames: int) -> tuple[list[tuple[float, float]], list[dict]]:
    """Sample a Blender XY route by distance at every worker frame and encode Root2D targets."""
    if frames < 2 or len(points) < 2:
        raise ValueError("A route needs at least two points and two frames.")
    points = [(float(x), float(y)) for x, y in points]
    if any(not math.isfinite(value) for point in points for value in point):
        raise ValueError("Route coordinates must be finite.")
    distances = [0.0]
    for before, after in zip(points, points[1:]):
        distances.append(distances[-1] + math.dist(before, after))
    total = distances[-1]
    if total < 1e-6:
        raise ValueError("The route has no horizontal length.")
    dense = []
    segment = 0
    for frame in range(frames):
        travel = total * frame / (frames - 1)
        while segment + 1 < len(distances) - 1 and distances[segment + 1] < travel:
            segment += 1
        span = distances[segment + 1] - distances[segment]
        ratio = (travel - distances[segment]) / span if span > 1e-9 else 0.0
        a, b = points[segment], points[segment + 1]
        dense.append((a[0] + (b[0] - a[0]) * ratio, a[1] + (b[1] - a[1]) * ratio))
    constraints = [{"frame_index": frame, "enabled": True,
                    "target_ground_pos": list(blender_ground_to_root2d_target(*point))}
                   for frame, point in enumerate(dense)]
    return dense, constraints


def root2d_timed_constraints(timed_points, frames):
    """Root2D targets from a route recorded with its timing (one Blender XY point per recorded frame).

    The recording is spread over the job's `frames` by time, not by distance: where the recording stood still,
    the job stands still too. Returns (dense points, constraints) like root2d_route_constraints."""
    if frames < 2 or len(timed_points) < 2:
        raise ValueError("A recorded route needs at least two frames, and the job at least two frames.")
    points = [(float(x), float(y)) for x, y in timed_points]
    if any(not math.isfinite(value) for point in points for value in point):
        raise ValueError("Route coordinates must be finite.")
    last = len(points) - 1
    dense = []
    for frame in range(frames):
        position = last * frame / (frames - 1)
        index = min(int(position), last - 1)
        ratio = position - index
        a, b = points[index], points[index + 1]
        dense.append((a[0] + (b[0] - a[0]) * ratio, a[1] + (b[1] - a[1]) * ratio))
    constraints = [{"frame_index": frame, "enabled": True,
                    "target_ground_pos": list(blender_ground_to_root2d_target(*point))}
                   for frame, point in enumerate(dense)]
    return dense, constraints

# ---------------------------------------------------------------------------
# Non-Humanoid (UniMate) coordinate conversions
# ---------------------------------------------------------------------------
# UniMate canonical space: Y is up, +Z is forward (character faces +Z),
# +X is anatomical left.
# Blender space: Z is up, -Y is forward (character faces -Y), +X is left.
# Therefore: Blender = M * UniMate, where M = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
# Quaternions are (w, x, y, z).


def unimate_to_blender_position(p, scale_factor: float = 1.0):
    """Converts a UniMate canonical position to Blender space, optionally scaled."""
    x, y, z = p
    return (x * scale_factor, -z * scale_factor, y * scale_factor)


def blender_to_unimate_position(p, scale_factor: float = 1.0):
    """Converts a Blender space position to UniMate canonical space, optionally unscaled."""
    x, y, z = p
    inv_s = 1.0 / scale_factor if abs(scale_factor) > 1e-9 else 1.0
    return (x * inv_s, z * inv_s, -y * inv_s)


def unimate_to_blender_quat(q):
    """Converts a UniMate canonical quaternion (w, x, y, z) to Blender space."""
    w, x, y, z = q
    return (w, x, -z, y)


def blender_to_unimate_quat(q):
    """Converts a Blender space quaternion (w, x, y, z) to UniMate canonical space."""
    w, x, y, z = q
    return (w, x, z, -y)


def resample_frame_indices(num_frames: int, source_fps: float, target_fps: float):
    """Computes target scene frame times for an animation authored at source_fps, preserving duration."""
    if num_frames <= 0 or source_fps <= 0 or target_fps <= 0:
        return []
    ratio = target_fps / source_fps
    return [i * ratio for i in range(num_frames)]


def fit_rest_similarity(source_points, target_points):
    """Return a uniform source-rest -> target-rest transform; reject other rigs."""
    import numpy as np
    source = np.asarray(source_points, dtype=float)
    target = np.asarray(target_points, dtype=float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("Rest skeleton point arrays differ")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Non-finite rest skeleton")
    if np.allclose(source, target, atol=1e-6, rtol=1e-6):
        return np.eye(4)
    x, y = source - source.mean(0), target - target.mean(0)
    if np.linalg.matrix_rank(x, tol=1e-6) < 2:
        raise ValueError("Ambiguous collinear rest skeleton; cannot recover facing")
    u, values, vt = np.linalg.svd(x.T @ y)
    signs = np.ones(3)
    signs[-1] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ np.diag(signs) @ u.T
    scale = float((values * signs).sum() / (x * x).sum())
    translation = target.mean(0) - scale * rotation @ source.mean(0)
    residual = np.linalg.norm(source @ (scale * rotation).T + translation - target, axis=1).max()
    tolerance = max(1e-5, float(np.ptp(target, axis=0).max()) * 1e-4)
    if scale <= 0 or residual > tolerance:
        raise ValueError(f"Rest skeleton mismatch: residual={residual:.6g}, tolerance={tolerance:.6g}")
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = scale * rotation, translation
    return matrix
