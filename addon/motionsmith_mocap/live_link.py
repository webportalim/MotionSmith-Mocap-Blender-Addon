# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python Live Link TCP loopback receiver, pose interpolator and PEAR process bridge (Phase 26-T1).

No bpy or mathutils: unit-testable outside Blender.
Receives authenticated length-prefixed JSON snapshots in Blender Z-up metres directly from
`live_mocap_runner.py` (PEAR webcam / Android IP camera), or connects as a client to desktop
RGB MoCap's `BoneStream` (port 49168).
"""

from dataclasses import dataclass, field
import hmac
import json
import logging
import math
import os
from pathlib import Path
import queue
import secrets
import socket
import struct
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from . import mocap_runtime

log = logging.getLogger("motionsmith_mocap.live_link")

PACKET_LIMIT = 4 * 1024 * 1024
HEARTBEAT_TIMEOUT_S = 10.0
MIN_INTERP_DT = 0.010
MAX_INTERP_DT = 0.100
DEFAULT_EXTERNAL_PORT = 49168
LIVE_MOCAP_RUNNER = Path(__file__).resolve().with_name("live_mocap_runner.py")


def validate_android_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned or any(ch in cleaned for ch in ('@', '"', '\r', '\n')):
        raise ValueError("Enter an HTTP or RTSP camera URL with an explicit port and no credentials.")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in ("http", "https", "rtsp") or not parsed.hostname or not parsed.port or parsed.username:
        raise ValueError("Enter an HTTP or RTSP camera URL with an explicit port and no credentials.")
    return cleaned


def live_camera_command(
    paths: mocap_runtime.MocapPaths,
    actor_id: str,
    port: int,
    kind: str,
    value: str,
    runner: Optional[Path] = None,
    launcher: Optional[Path] = None,
) -> List[str]:
    """GPU-guarded command for PEAR Live Camera (acquires Global\\MotionSmith.GPU.Worker.v1)."""
    script = Path(runner) if runner is not None else LIVE_MOCAP_RUNNER
    guard = Path(launcher) if launcher is not None else mocap_runtime.GPU_LAUNCHER
    return [
        str(paths.python),
        "-I", "-B", "-X", "utf8", "-u",
        str(guard),
        "live_mocap",
        str(script),
        str(paths.root),
        "capture",
        str(actor_id),
        str(int(port)),
        str(kind),
        str(value),
    ]


def _mat3_to_quat_wxyz(m: Sequence[float]) -> Tuple[float, float, float, float]:
    """Convert row-major 3x4 transform's 3x3 rotation part to unit quaternion (w, x, y, z)."""
    r00, r01, r02 = m[0], m[1], m[2]
    r10, r11, r12 = m[4], m[5], m[6]
    r20, r21, r22 = m[8], m[9], m[10]
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r21 - r12) / s
        y = (r02 - r20) / s
        z = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(max(1e-12, 1.0 + r00 - r11 - r22)) * 2.0
        w = (r21 - r12) / s
        x = 0.25 * s
        y = (r01 + r10) / s
        z = (r02 + r20) / s
    elif r11 > r22:
        s = math.sqrt(max(1e-12, 1.0 + r11 - r00 - r22)) * 2.0
        w = (r02 - r20) / s
        x = (r01 + r10) / s
        y = 0.25 * s
        z = (r12 + r21) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + r22 - r00 - r11)) * 2.0
        w = (r10 - r01) / s
        x = (r02 + r20) / s
        y = (r12 + r21) / s
        z = 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / norm, x / norm, y / norm, z / norm)


def _quat_pos_to_mat34(q: Tuple[float, float, float, float], p: Tuple[float, float, float]) -> Tuple[float, ...]:
    w, x, y, z = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), p[0],
        2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), p[1],
        2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), p[2],
    )


def _slerp(q0: Tuple[float, float, float, float], q1: Tuple[float, float, float, float], alpha: float) -> Tuple[float, float, float, float]:
    dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3]
    if dot < 0.0:
        q1 = (-q1[0], -q1[1], -q1[2], -q1[3])
        dot = -dot
    if dot > 0.9995:
        res = tuple(q0[i] + alpha * (q1[i] - q0[i]) for i in range(4))
        n = math.sqrt(sum(c * c for c in res))
        return tuple(c / n for c in res) if n > 1e-12 else (1.0, 0.0, 0.0, 0.0)
    theta_0 = math.acos(min(1.0, max(-1.0, dot)))
    sin_0 = math.sin(theta_0)
    theta = theta_0 * alpha
    s0 = math.cos(theta) - dot * math.sin(theta) / sin_0
    s1 = math.sin(theta) / sin_0
    return tuple(s0 * q0[i] + s1 * q1[i] for i in range(4))


def interpolate_transforms(
    prev_mats: Sequence[Tuple[float, ...]],
    curr_mats: Sequence[Tuple[float, ...]],
    alpha: float,
) -> List[Tuple[float, ...]]:
    """Interpolate rigid 3x4 transforms using LERP on translation and SLERP on rotation."""
    if alpha <= 0.0:
        return list(prev_mats)
    if alpha >= 1.0 or len(prev_mats) != len(curr_mats):
        return list(curr_mats)
    out: List[Tuple[float, ...]] = []
    for a, b in zip(prev_mats, curr_mats):
        p = (
            a[3] + alpha * (b[3] - a[3]),
            a[7] + alpha * (b[7] - a[7]),
            a[11] + alpha * (b[11] - a[11]),
        )
        q = _slerp(_mat3_to_quat_wxyz(a), _mat3_to_quat_wxyz(b), alpha)
        out.append(_quat_pos_to_mat34(q, p))
    return out


def _validate_mat34_list(raw: Any, count: int) -> Optional[List[Tuple[float, ...]]]:
    if not isinstance(raw, list) or len(raw) != count:
        return None
    out: List[Tuple[float, ...]] = []
    for item in raw:
        if not isinstance(item, list) or len(item) != 12:
            return None
        vals: List[float] = []
        for v in item:
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                return None
            vals.append(float(v))
        # Rigid rotation check: determinant ~ +1
        r00, r01, r02 = vals[0], vals[1], vals[2]
        r10, r11, r12 = vals[4], vals[5], vals[6]
        r20, r21, r22 = vals[8], vals[9], vals[10]
        det = (
            r00 * (r11 * r22 - r12 * r21)
            - r01 * (r10 * r22 - r12 * r20)
            + r02 * (r10 * r21 - r11 * r20)
        )
        if abs(det - 1.0) > 0.02:
            return None
        out.append(tuple(vals))
    return out


@dataclass
class LiveActorFrame:
    subject: str
    rig: str
    label: str
    frame: int
    names: Tuple[str, ...]
    parents: Tuple[int, ...]
    lengths: Tuple[float, ...]
    rest: List[Tuple[float, ...]]  # row-major 3x4 world matrices in Blender Z-up metres
    pose: List[Tuple[float, ...]]  # row-major 3x4 world matrices in Blender Z-up metres
    received_at: float
    prev_pose: Optional[List[Tuple[float, ...]]] = None
    blend_start: float = 0.0
    blend_duration: float = 1.0 / 30.0
    face: Optional[Dict[str, float]] = None


def encode_snapshot_packet(payload: Dict[str, Any]) -> bytes:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if not body or len(body) > PACKET_LIMIT:
        raise ValueError("Live snapshot exceeds packet limit.")
    return struct.pack("<I", len(body)) + body


class LiveLinkServer:
    """Non-blocking loopback TCP receiver for `live_mocap_runner.py` (protocol v1, Blender Z-up m)."""

    def __init__(self) -> None:
        self._listener: Optional[socket.socket] = None
        self._client: Optional[socket.socket] = None
        self.port: int = 0
        self.token: str = ""
        self.authenticated: bool = False
        self.smoothing: float = 50.0
        self.error: str = ""
        self._incoming = bytearray()
        self.actors: Dict[str, LiveActorFrame] = {}
        self._last_input: float = 0.0

    def start(self) -> Tuple[int, str]:
        self.stop()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            sock.setblocking(False)
            self.port = sock.getsockname()[1]
        except OSError:
            sock.close()
            raise
        self._listener = sock
        self.token = secrets.token_hex(32)
        self.authenticated = False
        self.error = ""
        self._incoming.clear()
        self.actors.clear()
        self._last_input = time.monotonic()
        return self.port, self.token

    def stop(self) -> None:
        self._close_client()
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
            self._listener = None
        self.port = 0
        self.token = ""
        self.actors.clear()

    def _close_client(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except OSError:
                pass
            self._client = None
        self.authenticated = False
        self._incoming.clear()

    def set_smoothing(self, strength: float) -> None:
        self.smoothing = min(100.0, max(1.0, float(strength)))
        self._send_smoothing()

    def send_relevel(self) -> None:
        if self._client is None or not self.authenticated:
            return
        try:
            self._client.sendall(b"relevel\n")
        except OSError:
            pass

    def _send_smoothing(self) -> None:
        if self._client is None or not self.authenticated:
            return
        try:
            self._client.sendall(f"smoothing {self.smoothing:.1f}\n".encode("ascii"))
        except OSError:
            pass

    def _fail(self, message: str) -> None:
        self.error = message
        self._close_client()
        self.actors.clear()

    def poll(self, now: Optional[float] = None) -> bool:
        """Drain socket buffers on the main thread; returns True when new pose data arrived."""
        now = time.monotonic() if now is None else now
        if self._client is None and self._listener is not None:
            try:
                client, _ = self._listener.accept()
                client.setblocking(False)
                client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._client = client
                self._last_input = now
                self._incoming.clear()
                self.authenticated = False
            except BlockingIOError:
                return False
            except OSError as exc:
                self._fail(f"Live listener error: {exc}")
                return False

        if self._client is None:
            return False

        updated = False
        budget = PACKET_LIMIT * 2
        while budget > 0:
            try:
                chunk = self._client.recv(min(65536, budget))
            except BlockingIOError:
                break
            except OSError:
                self._fail("The camera worker connection ended.")
                return False
            if not chunk:
                self._fail("The camera worker disconnected.")
                return False
            self._incoming.extend(chunk)
            budget -= len(chunk)
            if len(self._incoming) > PACKET_LIMIT + 4:
                self._fail("The camera worker sent an oversized packet.")
                return False

            if not self.authenticated:
                if len(self._incoming) < 65:
                    continue
                received_token = bytes(self._incoming[:65])
                expected_token = (self.token + "\n").encode("ascii")
                if not hmac.compare_digest(received_token, expected_token):
                    # Drop unauthorized client; keep listener open.
                    self._close_client()
                    return False
                del self._incoming[:65]
                self.authenticated = True
                self._last_input = now
                self._send_smoothing()

            while len(self._incoming) >= 4:
                length = struct.unpack_from("<I", self._incoming, 0)[0]
                if length == 0 or length > PACKET_LIMIT:
                    self._fail("The camera worker sent an invalid packet.")
                    return False
                if len(self._incoming) < length + 4:
                    break
                raw_json = bytes(self._incoming[4:4 + length]).decode("utf-8", "strict")
                del self._incoming[:4 + length]
                if not self._parse_snapshot(raw_json, now):
                    self._fail("The camera worker sent an invalid pose snapshot.")
                    return False
                self._last_input = now
                updated = True

        if self._client is not None and (now - self._last_input) > HEARTBEAT_TIMEOUT_S:
            self._fail("The camera worker stopped sending poses.")
            return False
        return updated

    def _parse_snapshot(self, text: str, now: float) -> bool:
        try:
            root = json.loads(text)
        except ValueError:
            return False
        if not isinstance(root, dict) or root.get("version") != 1:
            return False
        if root.get("space") != "blender_z_up_m":
            return False
        people = root.get("actors")
        if not isinstance(people, list) or len(people) > 128:
            return False

        next_actors: Dict[str, LiveActorFrame] = {}
        for item in people:
            if not isinstance(item, dict):
                return False
            subject = item.get("subject")
            rig = item.get("rig")
            label = item.get("label")
            frame = item.get("frame")
            names = item.get("names")
            parents = item.get("parents")
            lengths = item.get("lengths")
            if (not isinstance(subject, str) or not subject.startswith("RGBMoCap_") or len(subject) > 90
                    or not isinstance(rig, str) or len(rig) != 64
                    or not isinstance(label, str) or len(label) > 120
                    or type(frame) is not int or frame < 0
                    or not isinstance(names, list) or not (1 <= len(names) <= 256)
                    or not isinstance(parents, list) or len(parents) != len(names)
                    or not isinstance(lengths, list) or len(lengths) != len(names)):
                return False
            if subject in next_actors:
                return False
            seen = set()
            clean_names: List[str] = []
            clean_parents: List[int] = []
            clean_lengths: List[float] = []
            for idx, (n, p, ln) in enumerate(zip(names, parents, lengths)):
                if (not isinstance(n, str) or not n or len(n) > 120 or n in seen
                        or type(p) is not int or (p != -1 if idx == 0 else not (0 <= p < idx))
                        or not isinstance(ln, (int, float)) or not math.isfinite(ln) or ln <= 0):
                    return False
                seen.add(n)
                clean_names.append(n)
                clean_parents.append(p)
                clean_lengths.append(float(ln))
            rest = _validate_mat34_list(item.get("rest"), len(clean_names))
            pose = _validate_mat34_list(item.get("pose"), len(clean_names))
            if rest is None or pose is None:
                return False

            face = item.get("face")
            if face is not None:
                if not isinstance(face, dict) or not all(
                    isinstance(k, str) and isinstance(v, (int, float)) and math.isfinite(v)
                    for k, v in face.items()
                ):
                    return False
                face = {k: float(v) for k, v in face.items()}

            old = self.actors.get(subject)
            if old is not None and old.rig == rig and len(old.pose) == len(pose):
                if frame != old.frame:
                    prev_pose = self.interpolated_pose(subject, now) or old.pose
                    dt = min(MAX_INTERP_DT, max(MIN_INTERP_DT, now - old.received_at))
                    actor = LiveActorFrame(
                        subject=subject, rig=rig, label=label, frame=frame,
                        names=tuple(clean_names), parents=tuple(clean_parents),
                        lengths=tuple(clean_lengths), rest=rest, pose=pose,
                        received_at=now, prev_pose=prev_pose, blend_start=now,
                        blend_duration=dt, face=face,
                    )
                else:
                    # Heartbeat resend of identical frame: keep current blend state.
                    actor = old
                    actor.received_at = now
            else:
                actor = LiveActorFrame(
                    subject=subject, rig=rig, label=label, frame=frame,
                    names=tuple(clean_names), parents=tuple(clean_parents),
                    lengths=tuple(clean_lengths), rest=rest, pose=pose,
                    received_at=now, prev_pose=None, blend_start=now,
                    blend_duration=1.0 / 30.0, face=face,
                )
            next_actors[subject] = actor

        self.actors = next_actors
        return True

    def interpolated_pose(self, subject: str, now: Optional[float] = None) -> Optional[List[Tuple[float, ...]]]:
        actor = self.actors.get(subject)
        if actor is None:
            return None
        if actor.prev_pose is None or actor.blend_duration <= 1e-6:
            return actor.pose
        now = time.monotonic() if now is None else now
        alpha = min(1.0, max(0.0, (now - actor.blend_start) / actor.blend_duration))
        return interpolate_transforms(actor.prev_pose, actor.pose, alpha)


class ExternalBoneStreamClient:
    """Optional loopback client for desktop RGB MoCap's `BoneStream` (port 49168, Blender Z-up m)."""

    def __init__(self) -> None:
        self._sock: Optional[socket.socket] = None
        self._incoming = bytearray()
        self._schemas: Dict[int, Dict[str, Any]] = {}
        self.actors: Dict[str, LiveActorFrame] = {}
        self.error: str = ""
        self.connected: bool = False

    def connect(self, port: int = DEFAULT_EXTERNAL_PORT, host: str = "127.0.0.1") -> None:
        self.close()
        sock = socket.create_connection((host, int(port)), timeout=2.0)
        sock.setblocking(False)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = sock
        self.connected = True
        self.error = ""

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._incoming.clear()
        self._schemas.clear()
        self.actors.clear()
        self.connected = False

    def poll(self, now: Optional[float] = None) -> bool:
        if self._sock is None:
            return False
        now = time.monotonic() if now is None else now
        updated = False
        while True:
            try:
                chunk = self._sock.recv(65536)
            except BlockingIOError:
                break
            except OSError as exc:
                self.error = f"External stream error: {exc}"
                self.close()
                return False
            if not chunk:
                self.error = "External RGB MoCap stream closed."
                self.close()
                return False
            self._incoming.extend(chunk)
            while len(self._incoming) >= 4:
                size = struct.unpack_from("<I", self._incoming, 0)[0]
                if size < 1 or size > PACKET_LIMIT:
                    self.error = "Invalid external stream packet."
                    self.close()
                    return False
                if len(self._incoming) < size + 4:
                    break
                tag = self._incoming[4:5]
                payload = bytes(self._incoming[5:4 + size])
                del self._incoming[:4 + size]
                if tag == b"R":
                    self._handle_rig(payload)
                elif tag == b"S":
                    if self._handle_snapshot(payload, now):
                        updated = True
        return updated

    def _handle_rig(self, payload: bytes) -> None:
        schema = json.loads(payload.decode("utf-8"))
        slot = int(schema["slot"])
        bones = schema["bones"]
        names = tuple(b[0] for b in bones)
        parents = tuple(int(b[1]) for b in bones)
        rest = [tuple(float(v) for v in b[2]) for b in bones]
        lengths = tuple(float(b[3]) for b in bones)
        subject = f"RGBMoCap_{schema.get('name', 'Actor')}_{str(schema['actor'])[:8]}"
        self._schemas[slot] = {
            "subject": subject,
            "rig": str(schema["actor"])[:64].ljust(64, "0"),
            "label": str(schema.get("name", "Actor")),
            "names": names,
            "parents": parents,
            "rest": rest,
            "lengths": lengths,
        }

    def _handle_snapshot(self, payload: bytes, now: float) -> bool:
        if len(payload) < 10:
            return False
        _seq, count = struct.unpack_from("<QH", payload, 0)
        offset = 10
        next_actors: Dict[str, LiveActorFrame] = {}
        for _ in range(count):
            if offset + 8 > len(payload):
                return False
            slot, frame = struct.unpack_from("<II", payload, offset)
            offset += 8
            schema = self._schemas.get(slot)
            if schema is None:
                return False
            n_bones = len(schema["names"])
            byte_len = n_bones * 48
            if offset + byte_len > len(payload):
                return False
            vals = struct.unpack_from(f"<{n_bones * 12}f", payload, offset)
            offset += byte_len
            pose = [tuple(vals[i:i + 12]) for i in range(0, len(vals), 12)]
            subject = schema["subject"]
            old = self.actors.get(subject)
            prev_pose = old.pose if (old is not None and len(old.pose) == len(pose) and frame != old.frame) else None
            dt = min(MAX_INTERP_DT, max(MIN_INTERP_DT, now - old.received_at)) if old is not None else 1.0 / 30.0
            next_actors[subject] = LiveActorFrame(
                subject=subject, rig=schema["rig"], label=schema["label"], frame=int(frame),
                names=schema["names"], parents=schema["parents"], lengths=schema["lengths"],
                rest=schema["rest"], pose=pose, received_at=now, prev_pose=prev_pose,
                blend_start=now, blend_duration=dt,
            )
        self.actors = next_actors
        return True

    def interpolated_pose(self, subject: str, now: Optional[float] = None) -> Optional[List[Tuple[float, ...]]]:
        actor = self.actors.get(subject)
        if actor is None:
            return None
        if actor.prev_pose is None or actor.blend_duration <= 1e-6:
            return actor.pose
        now = time.monotonic() if now is None else now
        alpha = min(1.0, max(0.0, (now - actor.blend_start) / actor.blend_duration))
        return interpolate_transforms(actor.prev_pose, actor.pose, alpha)


class LiveCameraProcess:
    """Manages the external PEAR `live_mocap_runner.py` subprocess alongside `LiveLinkServer`."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._process: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._lines: "queue.Queue[str]" = queue.Queue()
        self.last_line: str = ""
        self.exit_code: Optional[int] = None

    @property
    def running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def start(self, command: List[str], cwd: Path, token: str) -> None:
        with self._lock:
            if self.running:
                raise RuntimeError("Live Camera worker is already running.")
            self.last_line = "Starting camera and PEAR body tracking..."
            self.exit_code = None
            while not self._lines.empty():
                try:
                    self._lines.get_nowait()
                except queue.Empty:
                    break
            env = mocap_runtime.clean_env({"RGB_MOCAP_STREAM_TOKEN": token})
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                command,
                cwd=str(cwd),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            self._process = proc
            self._thread = threading.Thread(
                target=self._reader, args=(proc, self._lines), name="MotionSmithLiveCamera", daemon=True,
            )
            self._thread.start()
            log.info("[MS][Live] stage=Start pid=%s", proc.pid)

    @staticmethod
    def _reader(proc: subprocess.Popen, lines: "queue.Queue[str]") -> None:
        try:
            if proc.stdout is not None:
                for raw in proc.stdout:
                    text = raw.strip()
                    if text:
                        lines.put(text)
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            proc.wait()

    def poll_output(self) -> Optional[str]:
        latest = None
        while True:
            try:
                latest = self._lines.get_nowait()
            except queue.Empty:
                break
        if latest is not None:
            self.last_line = latest
        with self._lock:
            if self._process is not None and self._process.poll() is not None:
                self.exit_code = self._process.returncode
        return latest

    def stop(self) -> None:
        with self._lock:
            proc = self._process
            thread = self._thread
        if proc is not None and proc.poll() is None:
            if os.name == "nt":
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=2)
                    except Exception:
                        pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2)
        if proc is not None and proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        with self._lock:
            self._process = None
            self._thread = None
