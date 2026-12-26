"""Save the camera in camera.json as numbered video pieces in the clips folder.

python tools/record.py        # 10 minutes
python tools/record.py 2      # 2 minutes

Several downloads run at once, so one stalled piece does not block the rest.
"""
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

WORKERS = 2  # be gentle: the server has refused us once
DATA = Path(__file__).parents[1] / "data"
CLIPS = DATA / "clips"


def get(url):
    with urllib.request.urlopen(url, timeout=90) as r:
        return r.read()


def entries(url):
    lines = get(url).decode().splitlines()
    return [urljoin(url, x) for x in lines if x and not x.startswith("#")]


def save(url, number):
    for attempt in (1, 2):
        try:
            data = get(url)
        except Exception as e:  # report every failure, keep recording
            print(f"  piece {number} try {attempt} failed: {e}")
            continue
        part = CLIPS / f"{number:09}.part"
        try:
            CLIPS.mkdir(parents=True, exist_ok=True)  # folder may be removed mid-run
            part.write_bytes(data)
            part.replace(part.with_suffix(".ts"))  # reader never sees half a file
        except OSError as e:
            print(f"  piece {number} could not be written: {e}")
            return False
        print(f"  saved piece {number}")
        return True
    return False


def record(master, seconds):
    jobs = {}
    pieces = None
    refused = 0
    end = time.monotonic() + seconds
    with ThreadPoolExecutor(WORKERS) as pool:
        while time.monotonic() < end:
            try:
                if pieces is None:
                    first = entries(master)
                    pieces = first[0] if ".m3u8" in first[0] else master
                for url in entries(pieces):
                    number = int(re.search(r"(\d+)\.ts", url).group(1))
                    if number not in jobs:
                        jobs[number] = pool.submit(save, url, number)
                refused = 0
            except (OSError, IndexError) as e:
                print(f"  list failed: {e}")
                pieces = None  # server may have started a new session
                if getattr(e, "code", None) == 403:
                    refused += 1
                    if refused == 3:
                        print("  server keeps refusing, stopping")
                        break
                    print("  refused, waiting 60 s")
                    time.sleep(60)
            time.sleep(3)
    return {n for n, job in jobs.items() if job.result()}


def main():
    cam = json.loads((DATA / "camera.json").read_text())
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 10
    CLIPS.mkdir(parents=True, exist_ok=True)
    for old in CLIPS.glob("*.ts"):
        old.unlink()
    print(f'{cam["name"]}\nrecording for {minutes:g} min...')
    saved = record(cam["url"], minutes * 60)
    if not saved:
        sys.exit("Nothing saved. Camera or internet down.")
    expected = max(saved) - min(saved) + 1
    print(f"\nsaved {len(saved)} of {expected} pieces, missing {expected - len(saved)}")


if __name__ == "__main__":
    main()
