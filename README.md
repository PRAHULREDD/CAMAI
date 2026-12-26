# CAMAI: vehicle speed monitor

Finds vehicles coming toward the camera, estimates their speed, and saves
over-limit ones to a database. Runs on a laptop without an NVIDIA card.

```
video -> detect (YOLO11n live, YOLO26s smooth, OpenVINO) -> track (ByteTrack) -> road metres (homography)
      -> one speed per vehicle -> CSV, and SQLite when over limit
```

## Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
curl.exe -L --create-dirs -o data\videos\vehicles.mp4 https://media.roboflow.com/supervision/video-examples/vehicles.mp4
python -m streamlit run app.py --theme.base dark
```

The first run of each mode downloads its model, so it needs internet once.

**Live** plays at real pace and skips frames the laptop cannot keep up with.
**Smooth** reads every frame with a stronger model (YOLO26s), saves the drawn
video in `data/cache/`, then plays it at full speed. Run it once before a demo; the
same video and settings then play at once.

## Your own video

Add it in the sidebar, click 4 road corners, type the real width and length,
press Save road. The camera must stand still and the road must be flat and
straight. Only vehicles coming toward the camera are measured. **Mark road
again** redoes it.

### Optional: let an AI assistant suggest the marking

Save one frame (VLC: Video > Take Snapshot), upload it to Claude or another
assistant that reads images, and send this prompt. Fill in the two blanks.

```text
This is one frame from a fixed traffic camera. Video file name: ______.
Country and road, if known: ______.
I need a road marking for a speed estimation app.

1. Give the image size in pixels.
2. Pick 4 corners of a flat, straight stretch where vehicles drive TOWARD the
   camera, on the painted edge lines. Order: far left, far right, near right,
   near left. The two far points are level with each other, and so are the two
   near points. Near points are as low in the frame as the lines allow.
3. Estimate the real width and length of that area in metres. Show what you
   counted (lane widths, dash cycles, roadside posts) and which standard you
   assumed. If nothing in the picture gives a scale, say so. Do not guess.
4. Reply with JSON only after the explanation, in this exact shape:
{"FILE_NAME": {"size": [W, H], "picture": [[x,y],[x,y],[x,y],[x,y]],
               "width": 0.0, "length": 0.0}}
```

Add the entry to `data/roads.json` beside the ones already there, then check:

- The yellow outline sits on the lane lines. If not, use **Mark road again**.
- The length is an estimate. Speeds scale with it, so check it on a map or
  against timed vehicles before quoting any km/h.
- The frame shows number plates and may show faces. Blur them before uploading
  to an outside service.

## Live camera (Caltrans)

`python tools\pick_cam.py`, then `python tools\record.py 5`. Choose `live-recording` in the
app and mark the road.
This replays a recording a few minutes old. It is not frame-by-frame live.

## Database

Over-limit vehicles go to `data/violations.db` (SQLite, built into Python) and
their small pictures to `data/hits/`. No account, key or internet needed. The
page shows the latest 200 with their pictures. Replaying a saved **Smooth**
result adds its vehicles only if they were not saved before.

## Folders

```
app.py        the page
speedcam/     detection, speed, road marking, saving
tools/        accuracy check, live camera recorder
tests/
data/         videos, models, cache, database (not in Git, except roads.json)
```

## Accuracy

Press **Download speeds (CSV)** in the app. The file lands in Downloads, named
after the video. Write the true speeds in `truth.csv` (`vehicle,true_kmh`), then:

```powershell
python tools\evaluate.py "$HOME\Downloads\vehicles.mp4.csv" truth.csv
```

The numbers below are a preliminary check, not proof of accuracy.

| Measure | Result |
|---|---|
| Mean speed error, one highway clip, 6 vehicles | 13.0 km/h (11.6%), app reads high |
| Live, frames per second on i5-1135G7, no GPU | about 12 |

| Vehicle | App, km/h | Timed from lane dashes, km/h |
|---|---|---|
| truck | 105.7 | 90.8 |
| car | 157.8 | 139.9 |
| car | 142.9 | 129.8 |
| truck | 99.8 | 90.7 |
| car | 134.7 | 120.0 |
| car | 110.7 | 102.5 |

The timed speeds are not radar. They assume an 18 m dash cycle, and the frames
were read with the same kind of detector. All six errors have the same sign,
which points to the road length typed during marking.

Tests: `python -m unittest discover tests`

## What is borrowed

The detector (Ultralytics YOLO, pretrained, not trained here), the tracker
(ByteTrack) and the flat-road mapping (homography) are standard. This project
adds the app around them: road marking by clicking, live and smooth modes, one
speed per vehicle, and the saved record.

## Method choices

- One speed per vehicle: the median of slopes across its track, so a few
  jumping boxes do not decide the result.
- The far third of the road and boxes cut by the frame edge are ignored. The
  idea of dropping unreliable ends of a track follows
  [arXiv 2608.16785](https://arxiv.org/abs/2608.16785).

## Limits

- Speeds are estimates. The `vehicles.mp4` road size is Roboflow's
  [approximation](https://roboflow.com/blog/estimate-speed-computer-vision).
- Fixed camera and flat road assumed. Night and glare are weak.
- Not a legal enforcement tool.
- Ultralytics is AGPL-3.0: keep the code open. Do not commit videos.

## Next

1. Track points inside each box (optical flow) instead of the box bottom.
2. Calibrate automatically from lane markings.
3. Fine-tune on night pictures.
4. Benchmark on BrnoCompSpeed.
5. Delete saved pictures after 30 days.
