"""Over-limit vehicles: one SQLite file and a folder of small pictures."""
import sqlite3
import time
from contextlib import closing

import cv2

from . import core


def connect():
    core.DATA.mkdir(exist_ok=True)
    db = sqlite3.connect(core.DATA / "violations.db")
    db.execute("""create table if not exists violations (
        id integer primary key,
        saved_at text default (datetime('now', 'localtime')),
        video text, vehicle integer, speed_kmh real, limit_kmh real, picture text)""")
    return db


def save(video, row, limit, picture):
    name = f"{time.time_ns()}_{row['vehicle']}.jpg"
    (core.DATA / "hits").mkdir(parents=True, exist_ok=True)
    (core.DATA / "hits" / name).write_bytes(cv2.imencode(".jpg", picture)[1].tobytes())
    with closing(connect()) as db, db:
        db.execute("insert into violations (video, vehicle, speed_kmh, limit_kmh, picture)"
                   " values (?, ?, ?, ?, ?)",
                   (video, row["vehicle"], row["kmh"], limit, f"hits/{name}"))


def recent(count=200):
    """Newest first, as dictionaries."""
    with closing(connect()) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(
            "select * from violations order by id desc limit ?", (count,))]
