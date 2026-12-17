# SPDX-License-Identifier: GPL-3.0-or-later
"""Run an external Python entry point while owning the MotionSmith GPU mutex."""

import ctypes
import json
import runpy
import sys
from ctypes import wintypes
from pathlib import Path


def reserve():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.CreateMutexW(None, False, r"Global\MotionSmith.GPU.Worker.v1")
    if not handle:
        raise RuntimeError(f"Cannot open the MotionSmith GPU reservation (Windows error {ctypes.get_last_error()}).")
    result = kernel.WaitForSingleObject(handle, 0)
    if result in (0, 0x80):
        # The process owns this handle until exit. A guarded worker can take the same mutex recursively.
        return
    error = ctypes.get_last_error()
    kernel.CloseHandle(handle)
    if result == 0x102:
        raise RuntimeError("GPU is reserved by another MotionSmith worker. Stop its worker before starting this one.")
    raise RuntimeError(f"Cannot acquire the MotionSmith GPU reservation (Windows error {error}).")


def main():
    protocol, script, *arguments = sys.argv[1:]
    try:
        reserve()
    except (AttributeError, OSError, RuntimeError) as exc:
        message = str(exc)
        if protocol == "kimodo":
            print("KMP|" + json.dumps({"event": "error", "message": message}), flush=True)
        else:
            print(message, file=sys.stderr, flush=True)
        return 2
    script = Path(script).resolve()
    sys.argv[:] = [str(script), *arguments]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
