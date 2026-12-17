# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit runtime installation and file checks. No bpy or model imports."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import queue
import shutil
import stat
import tempfile
import threading
import urllib.request
import zipfile

RUNTIME_VERSION = "1.0.0"
RUNTIME_URL = ("https://huggingface.co/Serqan/MotionSmith-Mocap-Runtime/resolve/"
               "38556010a9362bbc0d8b1269524d932e5ab07a76/"
               "MotionSmith-Mocap-Runtime-1.0.0-windows-x64.zip?download=true")
EXPECTED_SHA256 = "c764ffb8b9f4b1dade5c22cb811a6629da2ee2d5f8b5ad500d4d42424c499b8c"
ARCHIVE_BYTES = 3141367826
CHUNK = 4 * 1024 * 1024
WEIGHTS = ("body_s240000.ckpt", "body_config.json", "vitpose.pth",
           "motion_native77_e774_s292175.ckpt", "motion_stats_raw.npz", "yolox_x.onnx")
SOMA = ("SOMA_neutral.npz", "SOMA_template_rig.usda", "SOMA_procedural_transforms.json", "correctives_model.pt")


class InstallError(RuntimeError):
    pass


def check_destination(target):
    target = Path(target).expanduser().resolve()
    if target == Path(target.anchor) or "appdata" in (p.casefold() for p in target.parts):
        raise InstallError("Choose a writable runtime folder outside AppData and outside a drive root")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise InstallError("Choose a new or empty install folder; existing installations are preserved")
    return target


def components(root, backend, ffmpeg=""):
    root = Path(root) if root else None
    backend = Path(backend) if backend else root
    rows = [("Python Runtime", bool(root and (root / "runtime/Scripts/python.exe").is_file())),
            ("Capture Backend", bool(backend and (backend / "worker/mocap_worker.py").is_file())),
            ("Capture Configuration", bool(root and (root / "weights/mocap_video_native77.yaml").is_file()))]
    rows += [(name, bool(root and (root / "weights" / name).is_file())) for name in WEIGHTS]
    rows += [(name, bool(root and (root / "soma" / name).is_file())) for name in SOMA]
    rows.append(("FFmpeg", bool(Path(ffmpeg).is_file() and Path(ffmpeg).name.lower() == "ffmpeg.exe")
                 if ffmpeg else shutil.which("ffmpeg") is not None))
    return rows


def safe_members(archive):
    mapping, seen = [], set()
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    for info in archive.infolist():
        raw = info.filename
        parts = PurePosixPath(raw).parts
        if ("\\" in raw or raw.startswith("/") or len(parts) < 2 or parts[0] != "MotionSmithMocap"
                or "." in raw.split("/")
                or any(p in (".", "..") or ":" in p or p.rstrip(" .") != p
                       or p.split(".")[0].upper() in reserved for p in parts)
                or stat.S_ISLNK(info.external_attr >> 16)):
            # A single explicit archive root directory is harmless.
            if raw == "MotionSmithMocap/" and info.is_dir():
                continue
            raise InstallError(f"Unsafe runtime archive path: {raw}")
        relative = Path(*parts[1:])
        key = relative.as_posix().casefold()
        if key in seen:
            raise InstallError(f"Duplicate runtime archive path: {raw}")
        seen.add(key)
        if not info.is_dir():
            mapping.append((info, relative))
    if not mapping or len(mapping) > 40000 or sum(i.file_size for i, _ in mapping) > 7 * 1024**3:
        raise InstallError("Unexpected runtime archive size")
    return mapping


def install_archive(archive_path, target, expected=EXPECTED_SHA256, cancelled=lambda: False, progress=lambda *_: None):
    target = check_destination(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with open(archive_path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            if cancelled():
                raise InstallError("Installation cancelled")
            digest.update(block)
    if not expected or digest.hexdigest() != expected:
        raise InstallError("Runtime checksum mismatch; nothing was installed")
    with tempfile.TemporaryDirectory(prefix=".motionsmith-mocap-", dir=target.parent) as temporary:
        stage = Path(temporary) / "runtime"
        stage.mkdir()
        with zipfile.ZipFile(archive_path) as z:
            mapping = safe_members(z)
            total = sum(i.file_size for i, _ in mapping)
            if shutil.disk_usage(target.parent).free < total + 128 * 1024**2:
                raise InstallError("Not enough free disk space to extract the runtime")
            copied, last = 0, 0
            for info, relative in mapping:
                if cancelled():
                    raise InstallError("Installation cancelled")
                path = stage / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, path.open("wb") as dst:
                    for block in iter(lambda: src.read(CHUNK), b""):
                        if cancelled():
                            raise InstallError("Installation cancelled")
                        dst.write(block)
                        copied += len(block)
                        if copied - last >= CHUNK:
                            progress("Extracting runtime", copied / max(1, total))
                            last = copied
        for name in ("runtime/Scripts/python.exe", "worker/mocap_worker.py", "weights/mocap_video_native77.yaml"):
            if not (stage / name).is_file():
                raise InstallError(f"Incomplete runtime: {name}")
        metadata = json.loads((stage / "runtime.json").read_text(encoding="utf-8"))
        if metadata.get("version") != RUNTIME_VERSION or metadata.get("format") != "motionsmith_mocap_runtime_v1":
            raise InstallError("Unexpected runtime version")
        if cancelled():
            raise InstallError("Installation cancelled")
        check_destination(target)  # refuse a directory populated while the download was running
        if target.exists():
            target.rmdir()  # verified empty; never remove an existing installation
        os.replace(stage, target)
    return str(target)


class InstallTask:
    def __init__(self):
        self.thread = None
        self.cancelled = threading.Event()
        self.events = queue.Queue()
        self.status, self.progress = "Not started", 0.0

    @property
    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, target, archive=None):
        if self.busy:
            raise InstallError("A runtime installation is already running")
        target = check_destination(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        if archive and not Path(archive).is_file():
            raise InstallError("Select the downloaded runtime ZIP")
        if not archive and shutil.disk_usage(target.parent).free < ARCHIVE_BYTES + 6 * 1024**3:
            raise InstallError("At least 9 GiB of free space is required for download and extraction")
        self.cancelled.clear()
        self.events = queue.Queue()
        self.status, self.progress = "Preparing installation", 0.0
        self.thread = threading.Thread(target=self._run, args=(target, archive), daemon=True)
        self.thread.start()

    def _run(self, target, archive):
        def update(label, value):
            self.events.put(("progress", label, value))
        try:
            if archive:
                update("Verifying runtime checksum", 0.0)
                result = install_archive(archive, target, cancelled=self.cancelled.is_set, progress=update)
            else:
                with tempfile.TemporaryDirectory(prefix=".motionsmith-download-", dir=target.parent) as temporary:
                    archive = Path(temporary) / "runtime.zip"
                    request = urllib.request.Request(RUNTIME_URL, headers={"User-Agent": "MotionSmith-Mocap-Runtime/1.0"})
                    received = 0
                    with urllib.request.urlopen(request, timeout=30) as response, archive.open("wb") as f:
                        while True:
                            if self.cancelled.is_set():
                                raise InstallError("Installation cancelled")
                            block = response.read(CHUNK)
                            if not block:
                                break
                            f.write(block)
                            received += len(block)
                            if received > ARCHIVE_BYTES:
                                raise InstallError("Unexpected runtime download size")
                            update("Downloading runtime", min(received / ARCHIVE_BYTES, 1.0))
                    if received != ARCHIVE_BYTES:
                        raise InstallError("Incomplete runtime download")
                    update("Verifying runtime checksum", 1.0)
                    result = install_archive(archive, target, cancelled=self.cancelled.is_set, progress=update)
            self.events.put(("done", result, 1.0))
        except Exception as exc:
            self.events.put(("error", str(exc), 0.0))

    def poll(self):
        result = None
        while True:
            try:
                kind, text, value = self.events.get_nowait()
            except queue.Empty:
                break
            self.status, self.progress = text, value
            if kind == "done":
                self.status = "Runtime installed; add the separate model and SOMA assets"
                result = text
        return result

    def stop(self):
        self.cancelled.set()
        if self.thread is not None:
            self.thread.join(timeout=1)
