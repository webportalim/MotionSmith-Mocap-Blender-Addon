# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin PEAR Live Camera runner executed inside the external RGB MoCap Python runtime.

Runs inside %LOCALAPPDATA%\\MotionSmith\\Mocap\\runtime\\python.exe (never inside Blender).
Preserves all verified MotionSmith V2 2026-12-16 live camera stability fixes:
- Floor-aligned calibrated SMPL-X rest (prevents 1 m float)
- FACE_CAMERA 180 deg Y-turn (faces camera instead of showing back)
- 2 s standing gravity-level lock with 15-frame seated torso fallback
- Supporting-foot pitch flattening and ankle-height pin
- Adaptive One Euro filter on whole-body position + stronger depth-axis filter
- Live Smoothing control over TCP backchannel ("smoothing <val>\\n")

Streams directly in Blender Z-up metres (`Y_TO_Z == coords.M`) over authenticated loopback TCP.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import select
import socket
import struct
import sys
from threading import Event, Thread
import time
from urllib.parse import urlsplit

LEVEL_FRAMES = 15
LEVEL_SECONDS = 2.0
STANDING_LEGS = 0.9
BODY_CUTOFF, BODY_BETA = 0.5, 0.4
DEPTH_CUTOFF, DEPTH_BETA = 0.15, 0.3
FACE_CAMERA = ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0))
SUPPORT_BLEND = 0.02
PACKET_LIMIT = 4 * 1024 * 1024


def rotation_between(a, b):
    """Smallest rotation taking direction a onto direction b (no twist about either)."""
    import numpy as np

    a = np.asarray(a, dtype=float) / np.linalg.norm(a)
    b = np.asarray(b, dtype=float) / np.linalg.norm(b)
    axis, cosine = np.cross(a, b), float(np.dot(a, b))
    if cosine < -1.0 + 1e-9:
        return np.eye(3)
    k = np.array(((0.0, -axis[2], axis[1]), (axis[2], 0.0, -axis[0]), (-axis[1], axis[0], 0.0)))
    return np.eye(3) + k + k @ k / (1.0 + cosine)


def encode_packet(payload: dict) -> bytes:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if not body or len(body) > PACKET_LIMIT:
        raise ValueError("Snapshot packet exceeds size limit.")
    return struct.pack("<I", len(body)) + body


class BlenderEditorStream:
    """Sends Blender Z-up metre snapshots (protocol v1) to Animate's loopback TCP listener."""

    def __init__(self, port: int, token: str):
        self.latest = ()
        self.changed = Event()
        self.stopping = Event()
        self.errors: "Queue[str]" = Queue(maxsize=1)
        self.smoothing = 50.0
        self.relevel_requested = Event()
        self.socket = socket.create_connection(("127.0.0.1", port), timeout=5)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.socket.sendall((token + "\n").encode("ascii"))
        self.thread = Thread(target=self._send, name="Blender Live Link", daemon=True)
        self.thread.start()

    def publish(self, actors) -> None:
        self.latest = actors
        self.changed.set()

    def error(self):
        try:
            return self.errors.get_nowait()
        except Empty:
            return None

    def close(self) -> None:
        self.stopping.set()
        self.changed.set()

    def _send(self) -> None:
        last = None
        sent = 0.0
        incoming = bytearray()
        try:
            while not self.stopping.is_set():
                self.changed.wait(0.5)
                self.changed.clear()
                while select.select([self.socket], [], [], 0)[0]:
                    data = self.socket.recv(256)
                    if not data:
                        raise OSError("Blender closed the live camera connection.")
                    incoming.extend(data)
                    if len(incoming) > 4096:
                        raise ValueError("Invalid control data from Blender.")
                while b"\n" in incoming:
                    line, _, incoming = incoming.partition(b"\n")
                    key, _, value = line.decode("ascii", "replace").partition(" ")
                    if key == "smoothing":
                        self.smoothing = min(100.0, max(1.0, float(value)))
                    elif key == "relevel":
                        self.relevel_requested.set()
                latest = self.latest
                if latest is last and time.monotonic() - sent < 1.0:
                    continue
                payload = {"version": 1, "space": "blender_z_up_m", "actors": list(latest)}
                self.socket.sendall(encode_packet(payload))
                last = latest
                sent = time.monotonic()
        except (OSError, ValueError) as error:
            if not self.stopping.is_set():
                try:
                    self.errors.put_nowait("Blender Live Link connection ended: " + str(error))
                except Full:
                    pass
        finally:
            self.socket.close()


def capture(root: Path, actor: str, port: str, kind: str, value: str) -> None:
    from mocap.models import BY_KEY, ready

    missing = [BY_KEY[key].name for key in ("pear", "pear_yolo", "pear_geometry") if not ready(BY_KEY[key])]
    if missing:
        raise RuntimeError(
            "Missing: " + ", ".join(missing) + ". Download PEAR and import assets.zip in Preferences > 7 Mocap."
        )
    if kind == "network":
        url = urlsplit(value)
        if url.scheme not in ("http", "https", "rtsp") or not url.hostname or not url.port or url.username:
            raise ValueError("Enter an HTTP or RTSP camera URL with an explicit port and no credentials.")

    from mocap.bone_stream import StreamRig, Y_TO_Z
    from mocap.flow_export import finger_mapping
    from mocap.mixamo_rig import BODY_NAMES
    from mocap.pear.bone_roll import JOINTS
    from mocap.pear.core import Pear, cv2, np, torch
    from mocap.pear.projection import Placement
    from mocap.pear.temporal_filter import AdaptiveFilter, ParameterFilter, strength_scale

    if not torch.cuda.is_available():
        raise RuntimeError("PEAR requires a compatible NVIDIA CUDA GPU.")
    print("Opening camera stream...", flush=True)
    cv2.setNumThreads(2)
    if kind == "network":
        camera = cv2.VideoCapture(
            value, cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000],
        )
    else:
        camera = cv2.VideoCapture(int(value), cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open the camera. Check the camera index or Android stream address.")
    print("Camera opened. Loading PEAR body tracking model...", flush=True)

    sender = None
    reader = None
    stop = Event()
    latest: "Queue[object]" = Queue(maxsize=1)

    def capture_latest():
        try:
            while not stop.is_set():
                ok, image = camera.read()
                item = (image, time.monotonic()) if ok else None
                try:
                    latest.put_nowait(item)
                except Full:
                    try:
                        latest.get_nowait()
                    except Empty:
                        pass
                    latest.put_nowait(item)
                if not ok:
                    break
        finally:
            camera.release()

    try:
        model = Pear(mesh=False, fixed_rig=True, profile="fast", progress=lambda msg: print(msg, flush=True))
        token = os.environ.pop("RGB_MOCAP_STREAM_TOKEN", "")
        if len(token) != 64:
            raise RuntimeError("Start Live Camera from MotionSmith Animate's Live tab.")
        sender = BlenderEditorStream(int(port), token)
        placement, smoothing = Placement(), ParameterFilter()
        stream_rig = None
        rest_bl = None
        rig_key = ""
        names = list(BODY_NAMES)
        names += [
            f"{side}Hand{finger}{joint}"
            for side in ("Left", "Right")
            for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky")
            for joint in (1, 2, 3)
        ]
        order = finger_mapping()
        reverse = np.argsort(order)
        frame = 0
        hips, neck = names.index("Hips"), names.index("Neck")
        feet = [(names.index(side + "Foot"), names.index(side + "ToeBase")) for side in ("Left", "Right")]
        torso, level = np.zeros(3), np.eye(3, dtype=np.float32)
        upright, level_time, standing_time = None, 0.0, 0.0
        body_filter, body_time = AdaptiveFilter(BODY_CUTOFF, BODY_BETA, vector=True), None
        depth_filter = AdaptiveFilter(DEPTH_CUTOFF, DEPTH_BETA, vector=True)
        subject = f"RGBMoCap_Live_Camera_{actor[:8]}"

        reader = Thread(target=capture_latest, daemon=True)
        reader.start()
        print("Camera ready. Waiting for a person in frame...", flush=True)
        while True:
            error = sender.error()
            if error:
                raise RuntimeError(error)
            try:
                item = latest.get(timeout=6)
            except Empty:
                raise RuntimeError("The camera stopped delivering frames.") from None
            if item is None:
                raise RuntimeError("The camera stopped delivering frames.")
            image, now = item
            if sender.smoothing != smoothing.strength:
                smoothing.set_strength(sender.smoothing)
            result = model.run(image, parameter_filter=smoothing, timestamp=now)
            if not result:
                sender.publish(())
                continue
            rig = model.rig
            if stream_rig is None:
                rig.calibrate(result["body"], result["flame"])
                floor = min(
                    float(rig.rest[JOINTS][:, 1].min()),
                    min(float(rig.rest[native][1] + offset[1]) for native, offset in rig.tip_offsets.items()),
                )
                rest = rig.rest[JOINTS][order] - np.array((0.0, floor, 0.0), dtype=np.float32)
                parents = [int(reverse[p]) if p >= 0 else -1 for p in rig.parents[order]]
                lengths = np.full(len(names), 0.05)
                for joint, parent in enumerate(parents):
                    if parent >= 0:
                        lengths[parent] = max(0.01, float(np.linalg.norm(rest[joint] - rest[parent])))
                basis = rig.basis[order]
                rest_legs = float(np.linalg.norm(rest[hips] - 0.5 * (rest[feet[0][0]] + rest[feet[1][0]])))
                foot_pitch = {
                    ankle: float(np.arcsin(np.clip(
                        (rest[toe][1] - rest[ankle][1]) / np.linalg.norm(rest[toe] - rest[ankle]), -1.0, 1.0,
                    )))
                    for ankle, toe in feet
                }
                stream_rig = StreamRig(names, parents, rest, basis, basis, lengths)
                rest_bl = [b[2] for b in stream_rig.bones]
                rig_key = stream_rig.key if len(stream_rig.key) == 64 else sha256(stream_rig.key.encode()).hexdigest()
                # Level towards the calibrated rest pose's own anatomical directions, not pure vertical
                # (matches MotionSmith V2 LiveMocap.py: avoids leaning the body backward/sideways).
                stand_up = rest[neck] - 0.5 * (rest[feet[0][0]] + rest[feet[1][0]])
                stand_up = stand_up / np.linalg.norm(stand_up)
                torso_up = rest[neck] - rest[hips]
                torso_up = torso_up / np.linalg.norm(torso_up)

            if sender.relevel_requested.is_set():
                sender.relevel_requested.clear()
                upright = None
                torso[:] = 0.0
                standing_time = 0.0
                level = np.eye(3, dtype=np.float32)
                frame = 0

            bounds, joints, rotations, _ = rig.pose(result["body"], result["camera"])
            _placed, positions = placement.points(
                bounds, joints, result["camera"], result["crop_bbox"],
                result["image_size"], smoothing=True, timestamp=now, strength=smoothing.strength,
            )
            world = np.empty((len(names), 3, 4), dtype=np.float32)
            world[:, :3, :3] = rotations[JOINTS][order]
            world[:, :3, 3] = positions[JOINTS][order] @ Y_TO_Z
            world = np.asarray(FACE_CAMERA, dtype=np.float32) @ world

            ankles = 0.5 * (world[feet[0][0], :3, 3] + world[feet[1][0], :3, 3])
            if standing_time < LEVEL_SECONDS and np.linalg.norm(world[hips, :3, 3] - ankles) > STANDING_LEGS * rest_legs:
                direction = world[neck, :3, 3] - ankles
                upright = (upright if upright is not None else 0.0) + direction / np.linalg.norm(direction)
                standing_time += min(max(now - level_time, 0.0), 0.25)
                level = rotation_between(upright, stand_up).astype(np.float32)
            elif upright is None and frame < LEVEL_FRAMES:
                direction = world[neck, :3, 3] - world[hips, :3, 3]
                if np.linalg.norm(direction) > 1e-6:
                    torso += direction / np.linalg.norm(direction)
                    level = rotation_between(torso, torso_up).astype(np.float32)
            level_time = now
            world[:, :3, :3] = level @ world[:, :3, :3]
            world[:, :3, 3] = world[:, :3, 3] @ level.T

            heights = np.array([world[ankle, 1, 3] for ankle, _ in feet])
            support = 1.0 / (1.0 + np.exp(np.clip((heights - heights[::-1]) / SUPPORT_BLEND, -50.0, 50.0)))
            for (ankle, toe), weight in zip(feet, support):
                current = world[toe, :3, 3] - world[ankle, :3, 3]
                planar = current.copy()
                planar[1] = 0.0
                if np.linalg.norm(planar) < 1e-6:
                    continue
                flat = (
                    planar / np.linalg.norm(planar) * np.cos(foot_pitch[ankle])
                    + np.array((0.0, np.sin(foot_pitch[ankle]), 0.0))
                )
                target_dir = (1.0 - weight) * current / np.linalg.norm(current) + weight * flat
                turn = rotation_between(current, target_dir).astype(np.float32)
                world[ankle, :3, :3] = turn @ world[ankle, :3, :3]
                world[toe, :3, :3] = turn @ world[toe, :3, :3]
                world[toe, :3, 3] = world[ankle, :3, 3] + turn @ current
            pin = float(sum(weight * (world[ankle, 1, 3] - rest[ankle][1]) for (ankle, _), weight in zip(feet, support)))
            world[:, 1, 3] -= pin

            scale = strength_scale(smoothing.strength)
            body_filter.min_cutoff, body_filter.beta = BODY_CUTOFF / scale, BODY_BETA / scale
            centre = world[hips, :3, 3].astype(np.float64)
            dt_body = now - body_time if body_time is not None else 0.0
            smoothed = body_filter.update(centre, dt_body)
            depth_filter.min_cutoff, depth_filter.beta = DEPTH_CUTOFF / scale, DEPTH_BETA / scale
            smoothed[2] = depth_filter.update(centre[2:], dt_body)[0]
            world[:, :3, 3] += (smoothed - centre).astype(np.float32)
            body_time = now

            pose_bl = np.frombuffer(stream_rig.pose(world, None), dtype="<f4").reshape(-1, 12).tolist()
            actor_payload = {
                "subject": subject,
                "rig": rig_key,
                "label": "Live Camera",
                "frame": frame,
                "names": names,
                "parents": parents,
                "lengths": [float(v) for v in lengths],
                "rest": rest_bl,
                "pose": pose_bl,
                "face": None,
            }
            sender.publish((actor_payload,))
            if frame == 0:
                print("Body detected. Streaming live to Blender...", flush=True)
            frame += 1
    finally:
        stop.set()
        if reader is None:
            camera.release()
        else:
            reader.join(6)
        if sender is not None:
            sender.close()
            sender.thread.join(8)


def main() -> None:
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(root))
    os.environ.update(RGB_MOCAP_DATA=str(root), RGB_MOCAP_MANAGED="1", PYTHONDONTWRITEBYTECODE="1")
    from mocap.runtime_registry import activate
    activate(root, "shared")
    if sys.argv[2] == "import-geometry":
        from mocap.models import import_model_file
        import_model_file("pear_geometry", Path(sys.argv[3]))
        print("PEAR geometry verified. Start Live Camera when ready.", flush=True)
    else:
        capture(root, *sys.argv[3:])


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        print(str(error), flush=True)
        raise SystemExit(1)
