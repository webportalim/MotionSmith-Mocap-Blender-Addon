# SPDX-License-Identifier: GPL-3.0-or-later
"""Local worker host. No Blender or model imports; poll only on the main thread."""

import collections
import json
import logging
import math
import os
from pathlib import Path
import queue
import subprocess
import threading

log = logging.getLogger("motionsmith_mocap.client")


def check_workers():
    """Fail closed when process inspection fails; never terminate another product."""
    if os.name != "nt":
        raise RuntimeError("This worker integration currently supports Windows only")
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new(); "
         "$ErrorActionPreference='Stop'; Get-CimInstance Win32_Process | "
         "Where-Object { $_.Name -match 'python|kimodo|gem-infer' -and "
         "$_.CommandLine -match 'kimodo_worker|mocap_worker|gem.inference.cli|gem-infer' } | "
         "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
        creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise RuntimeError("Cannot verify GPU worker availability: " + result.stderr.strip())
    if result.stdout.strip():
        raise RuntimeError("Stop the existing Mocap/Kimodo worker before starting capture")


class Client:
    def __init__(self):
        self.process = None
        self.reader = None
        self.items = queue.Queue()
        self.logs = collections.deque(maxlen=50)
        self.status = "Idle"
        self.output = ""
        self.pending = None
        self.busy = False
        self.checking = False

    @property
    def alive(self):
        return self.checking or (self.process is not None and self.process.poll() is None)

    def start(self, runtime, backend, output, video, job_id, smooth_upper_body=False, smooth_lower_body=False,
              contact_lock=None, start=None, duration=None, ffmpeg=""):
        if self.alive:
            raise RuntimeError("The Mocap worker is already running")
        self.stop()
        root, source = Path(runtime), Path(backend)
        for name, value in (("start", start), ("duration", duration)):
            if value is not None and (not math.isfinite(value) or value < 0 or (name == "duration" and value == 0)):
                raise ValueError(f"Invalid video {name}")
        if ffmpeg and (not Path(ffmpeg).is_file() or Path(ffmpeg).name.lower() != "ffmpeg.exe"):
            raise ValueError("Select ffmpeg.exe or leave the override empty to use PATH")
        if not Path(video).is_file():
            raise RuntimeError("Select a video file")
        python = root / "runtime" / "Scripts" / "python.exe"
        for path in (python, source / "worker" / "mocap_worker.py",
                     root / "weights" / "mocap_video_native77.yaml", root / "soma", Path(video)):
            if not path.exists():
                raise RuntimeError(f"Missing: {path}")
        Path(output).mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
        env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        if ffmpeg:
            env["PATH"] = str(Path(ffmpeg).parent) + os.pathsep + env.get("PATH", "")
        self.launch = dict(args=
            [str(python), "-u", "-m", "worker.mocap_worker", "--root", str(root),
             "--output-dir", str(output)], cwd=source, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.items = queue.Queue()
        self.pending = {"cmd": "process", "job_id": job_id, "video": str(video)}
        if start is not None:
            self.pending["start"] = start
        if duration is not None:
            self.pending["duration"] = duration
        if smooth_upper_body:
            self.pending["smooth_upper_body"] = True
        if smooth_lower_body:
            self.pending["smooth_lower_body"] = True
        if contact_lock:
            self.pending["contact_lock"] = list(contact_lock)
        self.output, self.status, self.busy = "", "Starting worker", True
        self.logs.clear()
        self.checking = True
        threading.Thread(target=self._check, args=(self.items,), daemon=True).start()

    @staticmethod
    def _check(items):
        try:
            check_workers()
            items.put(("preflight", ""))
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            items.put(("preflight", str(exc)))

    def _launch(self):
        self.process = subprocess.Popen(**self.launch)
        self.reader = threading.Thread(target=self._read, args=(self.process, self.items), daemon=True)
        self.reader.start()

    @staticmethod
    def _read(process, items):
        try:
            for line in process.stdout:
                items.put(line.rstrip())
        finally:
            items.put(None)

    def send(self, command):
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("Worker is not running")
        self.process.stdin.write(json.dumps(command) + "\n")
        self.process.stdin.flush()

    def cancel(self):
        self.pending = None
        if self.checking:
            self.stop()
            self.status = "Cancelled"
            return
        if self.alive:
            self.send({"cmd": "cancel"})
            self.status = "Cancelling"

    def poll(self):
        events = []
        while True:
            try:
                line = self.items.get_nowait()
            except queue.Empty:
                break
            if isinstance(line, tuple):
                self.checking = False
                if line[1]:
                    self.status, self.busy = line[1], False
                else:
                    try:
                        self._launch()
                    except OSError as exc:
                        self.status, self.busy = str(exc), False
                continue
            if line is None:
                if self.busy:
                    self.status = "Worker exited before completing capture"
                self.busy = False
                continue
            if not line.startswith("MMP|"):
                self.logs.append(line)
                continue
            try:
                event = json.loads(line[4:])
                name = event["event"]
            except (ValueError, KeyError, TypeError):
                log.warning("Invalid worker event: %s", line)
                continue
            events.append(event)
            if name == "ready":
                if self.pending:
                    self.send(self.pending)
                    self.pending = None
                else:
                    self.send({"cmd": "shutdown"})
                    self.busy = False
            elif name == "progress":
                self.status = {"validate": "Checking toe interval",
                               "motion": "Extracting motion (1/3)",
                               "postprocess": "Contact / IK (2/3)",
                               "package": "Writing BVH (3/3)"}.get(event.get("stage"), "Processing")
            elif name in ("job_completed", "job_cancelled", "error"):
                self.output = event.get("output", "") if name == "job_completed" else ""
                self.status = {"job_completed": "Completed", "job_cancelled": "Cancelled",
                               "error": event.get("message", "Worker error")}[name]
                self.busy = False
                self.pending = None
                if self.alive:
                    self.send({"cmd": "shutdown"})
        return events

    def stop(self):
        self.checking = False
        self.items = queue.Queue()  # A finishing preflight must never launch after stop/restart.
        process = self.process
        if process is None:
            self.pending, self.busy = None, False
            return
        if self.alive:
            try:
                self.send({"cmd": "shutdown"})
                process.wait(timeout=5)
            except (OSError, RuntimeError, subprocess.TimeoutExpired):
                # This process tree belongs to this client only, including GEM/FFmpeg children.
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   capture_output=True, timeout=10,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
                else:
                    process.kill()
                process.wait(timeout=5)
        if self.reader:
            self.reader.join(timeout=2)
        for stream in (process.stdin, process.stdout):
            if stream:
                stream.close()
        self.process = None
        self.pending, self.busy = None, False
