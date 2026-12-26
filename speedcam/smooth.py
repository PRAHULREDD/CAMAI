"""Smooth mode: read every frame once, save the drawn video, replay it at full speed.

The result is kept in cache/, so the same video and settings play instantly.
"""
import base64
import hashlib
import json
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from . import core

MODEL = "yolo26s"  # nobody waits per frame, so a stronger model than Live


def files(path, road, limit, lane):
    """Where the result for exactly this video, road and code is kept."""
    pieces = sorted(path.glob("*.ts")) if path.is_dir() else [path]
    key = [MODEL, road, limit, lane, Path(core.__file__).stat().st_mtime_ns,
           [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in pieces]]
    stem = core.DATA / "cache" / f"smooth_{hashlib.md5(json.dumps(key).encode()).hexdigest()}"
    return stem.with_suffix(".mp4"), stem.with_suffix(".json")


def load(path, road, limit, lane):
    """(film, rows, hits, vehicles seen, in database), or None if not made yet."""
    film, data = files(path, road, limit, lane)
    if not (film.exists() and data.exists()):
        return None
    saved = json.loads(data.read_text())
    hits = [(row, cv2.imdecode(np.frombuffer(base64.b64decode(jpg), np.uint8), 1))
            for row, jpg in saved["hits"]]
    return film, saved["rows"], hits, saved["seen"], saved["stored"]


def save(path, road, limit, lane, part, rows, hits, seen, stored):
    film, data = files(path, road, limit, lane)
    part.replace(film)
    packed = [(row, base64.b64encode(cv2.imencode(".jpg", pic)[1]).decode())
              for row, pic in hits]
    data.write_text(json.dumps({"rows": rows, "hits": packed, "seen": seen, "stored": stored}))
    return film


def mark_stored(path, road, limit, lane):
    """The over-limit vehicles of this result are now in the database."""
    data = files(path, road, limit, lane)[1]
    data.write_text(json.dumps({**json.loads(data.read_text()), "stored": True}))


def writer(picture, fps):
    """An H.264 file, which browsers can play (OpenCV's own mp4 they cannot)."""
    part = core.DATA / "cache" / "part_smooth.mp4"
    part.parent.mkdir(parents=True, exist_ok=True)
    height, width = picture.shape[:2]
    out = imageio_ffmpeg.write_frames(str(part), (width, height), fps=fps,
                                      pix_fmt_in="bgr24", macro_block_size=2)
    out.send(None)
    return out, part
