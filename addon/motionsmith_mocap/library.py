# SPDX-License-Identifier: GPL-3.0-or-later
"""Persistent captured BVH packages. No Blender or model dependencies."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from datetime import datetime, timezone


def save(root, bvh, name=""):
    """Copy a capture and its meta.json; identical packages are saved only once."""
    root, bvh = Path(root), Path(bvh)
    metadata = bvh.with_name("meta.json")
    if not bvh.is_file() or not metadata.is_file():
        raise ValueError("Select a completed Mocap BVH package with meta.json")
    meta_bytes = metadata.read_bytes()
    meta = json.loads(meta_bytes)
    if not isinstance(meta, dict):
        raise ValueError("Invalid capture metadata")
    digest = hashlib.sha256(meta_bytes)
    with bvh.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    identifier = digest.hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    target = root / identifier
    if target.exists():
        if not (target / "motion.bvh").is_file() or not (target / "entry.json").is_file():
            raise ValueError("Library entry is incomplete; choose another library folder")
        return identifier
    record = {"id": identifier, "name": name.strip() or bvh.parent.name,
              "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with tempfile.TemporaryDirectory(prefix=".capture-", dir=root) as temporary:
        stage = Path(temporary) / "take"
        stage.mkdir()
        shutil.copyfile(bvh, stage / "motion.bvh")
        (stage / "meta.json").write_bytes(meta_bytes)
        (stage / "entry.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(stage, target)
    return identifier


def entries(root, search=""):
    result = []
    root = Path(root)
    for folder in root.iterdir() if root.is_dir() else ():
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        try:
            record = json.loads((folder / "entry.json").read_text(encoding="utf-8"))
            if (record["id"] != folder.name or not isinstance(record["name"], str)
                    or not (folder / "motion.bvh").is_file() or not (folder / "meta.json").is_file()):
                continue
            if all(word in record["name"].casefold() for word in search.casefold().split()):
                result.append(record)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(result, key=lambda r: (r.get("created", ""), r["id"]), reverse=True)


def motion_path(root, identifier):
    if len(identifier) != 64 or any(c not in "0123456789abcdef" for c in identifier):
        raise ValueError("Invalid library capture")
    root = Path(root).resolve()
    folder = (root / identifier).resolve()
    if folder.parent != root:
        raise ValueError("Capture must be inside the Mocap library")
    path = folder / "motion.bvh"
    if not path.is_file() or not path.with_name("meta.json").is_file():
        raise ValueError("Capture files are missing; refresh the library")
    return path
