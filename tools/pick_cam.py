"""Check Caltrans live cameras, pick one, save it to camera.json.

python tools/pick_cam.py            # first 30 live cameras in District 4
python tools/pick_cam.py I-880      # only cameras on one road or place
"""
import json
import sys
import urllib.request
from pathlib import Path

import cv2

LIST_URL = "https://cwwp2.dot.ca.gov/data/d4/cctv/cctvStatusD04.json"
DATA = Path(__file__).parents[1] / "data"
MAX_CHECK = 30
FRAMES = 150


def live_cameras(word):
    with urllib.request.urlopen(LIST_URL, timeout=30) as r:
        data = json.load(r)["data"]
    for item in data:
        cam = item["cctv"]
        loc = cam["location"]
        url = cam["imageData"].get("streamingVideoURL", "")
        name = f'{loc["route"]} {loc["locationName"]} ({loc["direction"]})'
        if cam["inService"] == "true" and ".m3u8" in url and word.lower() in name.lower():
            yield name, url


def probe(url):
    """Read a few seconds of one stream. Return stats, or None if unusable."""
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000,
    ])
    times, frame = [], None
    while len(times) < FRAMES:
        ok, img = cap.read()
        if not ok:
            break
        frame = img
        # stream timestamps, not laptop clock: HLS arrives in bursts
        times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    if len(times) < 30 or times[-1] <= times[0]:
        return None
    return {
        "width": frame.shape[1],
        "height": frame.shape[0],
        "fps": round((len(times) - 1) * 1000 / (times[-1] - times[0]), 1),
        "max_gap_ms": round(max(b - a for a, b in zip(times, times[1:]))),
        "frame": frame,
    }


def main():
    word = sys.argv[1] if len(sys.argv) > 1 else ""
    shots = DATA / "cams"
    shots.mkdir(parents=True, exist_ok=True)
    good = []
    for i, (name, url) in enumerate(live_cameras(word)):
        if i == MAX_CHECK:
            break
        stats = probe(url)  # one stream at a time: Caltrans fair use
        if stats is None:
            print(f"  skip  {name}")
            continue
        shot = shots / f"{i:02}.jpg"
        cv2.imwrite(str(shot), stats.pop("frame"))
        good.append({"name": name, "url": url, "shot": str(shot), **stats})
        print(f'  ok    {name}  {stats["width"]}x{stats["height"]}  {stats["fps"]} fps')

    if not good:
        sys.exit("No usable camera. Try another word or district.")

    good.sort(key=lambda c: (c["width"], c["fps"], -c["max_gap_ms"]), reverse=True)
    print("\nBest first. Open pictures in the cams folder.")
    for n, c in enumerate(good, 1):
        print(f'{n:2}. {c["width"]}x{c["height"]} {c["fps"]:>5} fps  gap {c["max_gap_ms"]} ms  {c["shot"]}  {c["name"]}')

    pick = int(input("\nNumber to use: "))
    if not 1 <= pick <= len(good):
        sys.exit("Number not in list.")
    (DATA / "camera.json").write_text(json.dumps(good[pick - 1], indent=2))
    print("Saved camera.json")


if __name__ == "__main__":
    main()
