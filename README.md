# CAMAI: vehicle speed monitor

Finds vehicles coming toward the camera, estimates their speed, and saves
over-limit ones to a database. Runs on a laptop without an NVIDIA card.

![Demo: vehicles boxed with their speed, red when over the limit](docs/demo.gif)

*Smooth mode output on Roboflow's sample highway video. Number plates blurred for
this page.*

```
video -> detect (YOLO11n live, YOLO26s smooth, OpenVINO) -> track (ByteTrack) -> road metres (homography)
      -> one speed per vehicle -> CSV, and SQLite when over limit
```

## Setup (Windows PowerShell)

Needs [Python 3.13](https://www.python.org/downloads/) (64-bit) and
[Git](https://git-scm.com/downloads). No GPU.

```powershell
git clone https://github.com/PRAHULREDD/CAMAI.git
cd CAMAI
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
curl.exe -L --create-dirs -o data\videos\vehicles.mp4 https://media.roboflow.com/supervision/video-examples/vehicles.mp4
python -m streamlit run app.py --theme.base dark
```

Open <http://localhost:8501>, choose `vehicles.mp4`, press **Smooth**. Its road
is already marked.

On Linux or macOS, activate with `source venv/bin/activate`, use `curl` and `/` in
paths. The app was built on Windows and has not been tried on macOS.

If something fails:

| Message | Fix |
|---|---|
| `running scripts is disabled on this system` | `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `No matching distribution found` | Check `python --version` says 3.13 |
| `streamlit` is not recognized | Activate the venv, and start with `python -m streamlit` |
| `Add a video` on the page | The `curl.exe` line did not finish. Run it again from the `CAMAI` folder |

The first run of each mode downloads its model, so it needs internet once.

**Live** plays at real pace and skips frames the laptop cannot keep up with.
**Smooth** reads every frame with a stronger model (YOLO26s), saves the drawn
video in `data/cache/`, then plays it at full speed. Run it once before a demo; the
same video and settings then play at once.

## Your own video

Add it in the sidebar, click 4 road corners, type the real width and length,
press Save road. If you know the dash spacing of the road, click two dash
starts after the 4 corners and count the dashes between: the app works out the
length. Grid lines show the result on the road. The camera must stand still and the road must be flat and
straight. Only vehicles coming toward the camera are measured. **Mark road
again** redoes it.

### Optional: let an AI assistant suggest the points

On the marking screen, open **Let an AI assistant suggest the points**. Download
the frame, give it to Claude with the prompt shown there and paste the reply
back. The assistant gives pixel points and a dash count only; the app works out
the length. Its points are approximate, so check them on the picture and click
again if they miss. You still type the width and the dash spacing.

The frame shows number plates and may show faces. Blur them before uploading.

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
| Mean difference from timed speeds, one highway clip, 6 vehicles | 1.2 km/h (1.1%) with road length from lane dashes |
| Same clip, road length typed by hand | 13.0 km/h (11.6%) |
| Live, frames per second on i5-1135G7, no GPU | about 12 |

| Vehicle | App, km/h | Timed from lane dashes, km/h |
|---|---|---|
| truck | 91.4 | 90.8 |
| car | 142.7 | 139.9 |
| car | 130.1 | 129.8 |
| truck | 90.1 | 90.7 |
| car | 121.8 | 120.0 |
| car | 101.1 | 102.5 |

**Read this before quoting the 1.2.** The timed speeds are not radar. The app and
the timing both assume the same 18 m dash cycle, so the result shows that the
app agrees with careful hand timing, not that either is the true speed. If the
real dash cycle differs, both are wrong by the same share.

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