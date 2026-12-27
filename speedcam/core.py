"""Detection, tracking and speed. No user interface in this file."""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).parents[1] / "data"  # everything the app reads or writes
SIZE = (320, 640)  # model input height, width: the shape of the road area
WIDTH = 1280  # larger videos are shrunk once
LOOKS = 12  # detections per video second that are enough for speed
VEHICLES = [2, 3, 5, 7]  # car, motorcycle, bus, truck
FAR = 0.35  # ignore the far third of the road: tiny boxes, large error
MIN_SECONDS = 1.0
MIN_METRES = 5.0
# ByteTrack can give a hidden vehicle its old number for 30 looks (track_buffer)
TRACKER_MEMORY = 31


TYPES = (".mp4", ".mov", ".avi", ".mkv")


def load_roads():
    file = DATA / "roads.json"
    return json.loads(file.read_text()) if file.exists() else {}


def save_road(name, road):
    """Store the road marked for one video. None removes it."""
    roads = load_roads()
    roads.pop(name, None)
    if road:
        roads[name] = road
    DATA.mkdir(exist_ok=True)
    (DATA / "roads.json").write_text(json.dumps(roads, indent=2))


def order_points(points):
    """Four clicks in any order -> far left, far right, near right, near left."""
    by_height = sorted(points, key=lambda p: p[1])
    far, near = sorted(by_height[:2]), sorted(by_height[2:])
    return np.float32([far[0], far[1], near[1], near[0]])


def usable(corners, width, height):
    """A road outline bulges outward everywhere and is not a sliver."""
    return (cv2.isContourConvex(corners)
            and cv2.contourArea(corners) > 0.01 * width * height)


def _unit_road(corners):
    """Picture-to-road matrix where the marked area is 1 wide and 1 long."""
    return cv2.getPerspectiveTransform(corners, np.float32([(0, 0), (1, 0), (1, 1), (0, 1)]))


def length_from_dashes(corners, a, b, cycles, cycle_m):
    """Length of the marked area, from two dash starts and the dashes between.

    None when the two points are too close along the road to tell.
    """
    ya, yb = cv2.perspectiveTransform(np.float32([[a, b]]), _unit_road(corners))[0][:, 1]
    share = abs(float(ya - yb))
    return cycles * cycle_m / share if share > 0.05 else None


def grid_lines(corners, length, step):
    """Picture lines across the road, one every `step` metres from the far end."""
    back = np.linalg.inv(_unit_road(corners))
    return [cv2.perspectiveTransform(np.float32([[(0, d / length), (1, d / length)]]), back)[0]
            for d in np.arange(step, length, step)]


def parse_marking(text, width, height):
    """(points, dash count) from an AI reply. Points are in a width x height picture.

    Four corners, then two dash starts if it found dashes. ValueError says what
    is wrong.
    """
    found = text[text.find("{"):text.rfind("}") + 1]
    try:
        reply = json.loads(found)
        corners = [(float(x), float(y)) for x, y in reply["corners"]]
        dashes = [(float(x), float(y)) for x, y in reply.get("dashes") or []]
        count = int(reply["dash_count"]) if dashes else None
    except (KeyError, TypeError, ValueError):
        raise ValueError("No marking found. Paste the whole reply with its JSON.") from None
    if len(corners) != 4 or len(dashes) not in (0, 2):
        raise ValueError("The reply needs 4 corners and either 2 dash points or none.")
    if not all(0 <= x <= width and 0 <= y <= height for x, y in corners + dashes):
        raise ValueError(f"Some points are outside the {width} x {height} picture.")
    if dashes and not 1 <= count <= 100:
        raise ValueError("The dash count must be from 1 to 100.")
    return corners + dashes, count


def add_video(name, data):
    """Keep an uploaded video. Returns the name it is listed under."""
    name = Path(name).name
    name = Path(name).stem + Path(name).suffix.lower()
    target = DATA / "videos" / name
    if not target.exists() or target.read_bytes() != data:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if load_roads().get(name):
            save_road(name, None)  # marked on a different video of the same name
    return name


def sources():
    """Name -> path for every video in videos/, plus the live recording."""
    found = {p.name: p for p in sorted((DATA / "videos").glob("*"))
             if p.suffix.lower() in TYPES}
    if any((DATA / "clips").glob("*.ts")):
        found["live-recording"] = DATA / "clips"
    return found


def frames(path):
    """Yield (read, fps). Call read() for the picture; skipping it is cheap.

    A folder means numbered .ts pieces from record.py.
    """
    pieces = sorted(path.glob("*.ts")) if path.is_dir() else [path]
    for piece in pieces:
        cap = cv2.VideoCapture(str(piece))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        while cap.grab():
            yield (lambda c=cap: c.retrieve()[1]), fps
        cap.release()


def shrink(path):
    """Decoding 4K eats the processor, so make a small copy the first time."""
    if path.is_dir():
        return path
    cap = cv2.VideoCapture(str(path))
    width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    info = path.stat()  # a replaced video gets a new copy, even at the same size
    small = DATA / "cache" / f"{path.stem}_{info.st_size}_{info.st_mtime_ns}.mp4"
    if width <= WIDTH or small.exists():
        cap.release()
        return small if small.exists() else path
    small.parent.mkdir(parents=True, exist_ok=True)
    part = small.with_name("part_" + small.name)  # never leave half a copy in use
    size = (WIDTH, round(height * WIDTH / width / 2) * 2)
    out = cv2.VideoWriter(str(part), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    while True:
        ok, img = cap.read()
        if not ok:
            break
        out.write(cv2.resize(img, size, interpolation=cv2.INTER_AREA))
    cap.release()
    out.release()
    part.replace(small)
    return small


def road_map(road, width, height):
    """Road outline in this picture, and the picture-to-metres matrix."""
    scale = np.float32([width / road["size"][0], height / road["size"][1]])
    outline = np.float32(road["picture"]) * scale
    w, length = road["width"], road["length"]
    metres = np.float32([(0, 0), (w, 0), (w, length), (0, length)])
    return outline, cv2.getPerspectiveTransform(outline, metres)


def speed_kmh(times, metres):
    """Median of all slopes between points at least half a second apart.

    One jumping box cannot move a median much. Positive means approaching.
    Returns None when there is too little to judge.
    """
    t, y = np.asarray(times, float), np.asarray(metres, float)
    if len(t) < 8 or t[-1] - t[0] < MIN_SECONDS:
        return None
    t, y = t[-200:], y[-200:]
    i, j = np.triu_indices(len(t), 1)
    apart = t[j] - t[i] >= 0.5
    i, j = i[apart], j[apart]
    return float(np.median((y[j] - y[i]) / (t[j] - t[i])) * 3.6)


@dataclass
class Track:
    times: list = field(default_factory=list)
    metres: list = field(default_factory=list)
    picture: np.ndarray = None
    area: int = 0

    def result(self, vehicle, limit):
        """One row for this vehicle, or None if it was not measurable."""
        speed = speed_kmh(self.times, self.metres)
        if speed is None or speed <= 5 or self.metres[-1] - self.metres[0] < MIN_METRES:
            return None
        return {"vehicle": vehicle, "kmh": round(speed, 1), "over": speed > limit,
                "seen_at_s": round(self.times[0], 1)}


def small_picture(crop):
    """Shrink so that plates and faces cannot be read."""
    h, w = crop.shape[:2]
    return cv2.resize(crop, (96, max(1, round(96 * h / w))), interpolation=cv2.INTER_AREA)


def load_model(name):
    from ultralytics import YOLO

    models = DATA / "models"
    ready = models / f"{name}_road_openvino_model"
    if not ready.exists():  # download and convert once
        models.mkdir(parents=True, exist_ok=True)
        made = YOLO(models / f"{name}.pt").export(format="openvino", imgsz=SIZE)
        Path(made).rename(ready)
    return YOLO(str(ready), task="detect")


def video_info(path):
    """(frames per second, number of frames)."""
    pieces = sorted(path.glob("*.ts")) if path.is_dir() else [path]
    fps, count = 25, 0
    for piece in pieces:
        cap = cv2.VideoCapture(str(piece))
        fps = cap.get(cv2.CAP_PROP_FPS) or fps
        count += int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    return fps, count


def run(path, road, device="cpu", limit=100, lane=None, live=True, name="yolo11n"):
    """Yield (picture with boxes, finished vehicles, vehicles seen).

    A finished vehicle is (row, small picture). With live, the video keeps its
    real pace and frames are dropped when the laptop falls behind. Without it,
    every frame is looked at.
    """
    model = load_model(name)  # fresh each run, so vehicle numbers restart
    tracks, seen, speeds_so_far = {}, set(), {}
    last_look, looks = {}, 0  # vehicle -> latest look the tracker had it
    outline = matrix = None
    top = 0
    step = start = None
    for number, (read, fps) in enumerate(frames(shrink(path))):
        step = step or (max(1, round(fps / LOOKS)) if live else 1)
        if number % step:
            continue
        now = number / fps  # video time, so dropped frames do not change speeds
        if live and start is not None:
            late = time.monotonic() - start - now
            if late > 1 / LOOKS:
                continue
            time.sleep(max(0.0, -late))
        img = read()
        if outline is None:
            outline, matrix = road_map(road, img.shape[1], img.shape[0])
            # crop away sky; keep room above the road for tall vehicles
            top = max(0, int(outline[:, 1].min() - 0.1 * img.shape[0]))
        boxes = model.track(img[top:], persist=True, tracker="bytetrack.yaml",
                            classes=VEHICLES, imgsz=SIZE, device=device,
                            verbose=False)[0].boxes
        clean = img.copy()
        # show the marked road, so a bad marking is seen at once
        cv2.polylines(img, [outline.astype(int)], True, (0, 255, 255), 1)
        ids = boxes.id.int().tolist() if boxes.id is not None else []
        looks += 1
        last_look.update(dict.fromkeys(ids, looks))
        for box, vid in zip(boxes.xyxy.tolist() if ids else [], ids):
            x1, y1, x2, y2 = (int(v) for v in np.add(box, (0, top, 0, top)))
            foot = ((x1 + x2) / 2, float(y2))  # where it touches the road
            inside = cv2.pointPolygonTest(outline, foot, False) >= 0
            if inside:
                x, y = cv2.perspectiveTransform(np.float32([[foot]]), matrix)[0][0]
                inside = not lane or lane[0] <= x <= lane[1]
            if not inside:  # detected, but not on the watched road: no speed
                cv2.rectangle(img, (x1, y1), (x2, y2), (160, 160, 160), 1)
                continue
            # a box cut by the frame edge has a false bottom point
            cut = x1 <= 2 or x2 >= img.shape[1] - 2 or y2 >= img.shape[0] - 2
            if not cut and y >= FAR * road["length"]:
                track = tracks.setdefault(vid, Track())
                track.times.append(now)
                track.metres.append(float(y))
                area = (x2 - x1) * (y2 - y1)
                if area > track.area:
                    track.area = area
                    track.picture = small_picture(clean[y1:y2, x1:x2])
                speed = speed_kmh(track.times, track.metres)
                if speed is not None:
                    speeds_so_far[vid] = speed
            label = str(vid)
            if speeds_so_far.get(vid, 0) > 5:  # no number for traffic going away
                label = f"{vid}  {speeds_so_far[vid]:.0f} km/h"
            seen.add(vid)
            colour = (0, 0, 255) if speeds_so_far.get(vid, 0) > limit else (0, 255, 0)
            size = img.shape[1] / 1600
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, max(2, int(2 * size)))
            cv2.putText(img, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        size, colour, max(1, int(2 * size)))
        if start is None:  # the first look includes model warm-up
            start = time.monotonic() - now
        # decide a speed only when the tracker has forgotten the vehicle: once each
        gone = [v for v in tracks if looks - last_look[v] > TRACKER_MEMORY]
        yield img, finish(tracks, gone, limit), len(seen)
    if step:
        yield None, finish(tracks, list(tracks), limit), len(seen)


def finish(tracks, vehicles, limit):
    done = []
    for vid in vehicles:
        track = tracks.pop(vid)
        row = track.result(vid, limit)
        if row:
            done.append((row, track.picture))
    return done