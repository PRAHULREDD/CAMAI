"""Demo page.  streamlit run app.py"""
import base64
import csv
import io
import time

import cv2
import streamlit as st

from speedcam import core, smooth, store
from speedcam.mark import mark_road

CSS = """
<style>
.stApp {background: radial-gradient(1200px 500px at 70% -10%, #12233f 0, #090d16 60%);}
header[data-testid="stHeader"] {background: transparent;}
section[data-testid="stSidebar"] {background: #0c111d; border-right: 1px solid #1d2638;}
.block-container {padding-top: 2.2rem; max-width: 1500px;}
.top {display: flex; justify-content: space-between; align-items: center; margin-bottom: .8rem;}
.name {font-size: 1.7rem; font-weight: 700; color: #f1f5f9;}
.pill {border: 1px solid #2b3650; border-radius: 99px; padding: .25rem .8rem;
       color: #94a3b8; font-size: .8rem;}
.pill.on {color: #34d399; border-color: #14532d;}
.cards {display: grid; grid-template-columns: repeat(4, 1fr); gap: .7rem; margin-bottom: .8rem;}
.card {background: #111827; border: 1px solid #1f2a40; border-radius: 14px; padding: .7rem 1rem;}
.card b {display: block; font-size: 1.8rem; color: #f8fafc; font-variant-numeric: tabular-nums;}
.card span {color: #8ea0bd; font-size: .78rem;}
.card.alert b {color: #fb7185;}
.hit {display: flex; gap: .7rem; align-items: center; background: #111827;
      border: 1px solid #3f1d2b; border-radius: 12px; padding: .45rem .6rem; margin-bottom: .45rem;}
.hit img {width: 64px; height: 48px; object-fit: cover; border-radius: 8px;}
.hit b {color: #fb7185; font-size: 1.15rem;}
.hit small {color: #8ea0bd; display: block;}
.empty {color: #64748b; border: 1px dashed #26324a; border-radius: 12px; padding: 1rem;}
</style>
"""


def header(state):
    on = " on" if state == "Running" else ""
    return (f'<div class="top"><div class="name">Vehicle speed monitor</div>'
            f'<div class="pill{on}">{state} · recorded video</div></div>')


def cards(seen=0, rows=(), fps=0.0):
    over = sum(r["over"] for r in rows)
    fastest = max((r["kmh"] for r in rows), default=0)
    items = [("Vehicles seen", seen, ""), ("Over limit", over, " alert"),
             ("Fastest, km/h (est.)", f"{fastest:.0f}", ""),
             ("Processed frames / s", "saved" if fps is None else f"{fps:.1f}", "")]
    return '<div class="cards">' + "".join(
        f'<div class="card{kind}"><span>{label}</span><b>{value}</b></div>'
        for label, value, kind in items) + "</div>"


def feed(hits):
    if not hits:
        return '<div class="empty">No over-limit vehicles yet.</div>'
    out = ""
    for row, picture in reversed(hits[-6:]):  # newest first
        jpg = base64.b64encode(cv2.imencode(".jpg", picture)[1].tobytes()).decode()
        out += (f'<div class="hit"><img src="data:image/jpeg;base64,{jpg}">'
                f'<div><b>{row["kmh"]:.0f} km/h</b>'
                f'<small>vehicle {row["vehicle"]} · at {row["seen_at_s"]:.0f} s</small></div></div>')
    return out


def as_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, ["vehicle", "kmh", "over", "seen_at_s"])
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


st.set_page_config(page_title="Vehicle speed monitor", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
with st.sidebar:
    upload = st.file_uploader("Add a video", type=[t[1:] for t in core.TYPES])
    # select a new upload once; after that the list is the user's to change
    if upload and st.session_state.get("added") != upload.file_id:
        st.session_state["added"] = upload.file_id
        st.session_state["video"] = core.add_video(upload.name, upload.getvalue())
        st.session_state.pop("last", None)
videos = core.sources()
if not videos:
    st.info("Add a video in the sidebar.")
    st.stop()

with st.sidebar:
    name = st.selectbox("Video", list(videos), key="video")
    road = core.load_roads().get(name)
    if road and st.button("Mark road again", width="stretch"):
        st.session_state["marking"] = name
if not road or st.session_state.get("marking") == name:
    mark_road(name, videos[name], road)
    st.stop()

with st.sidebar:
    device = st.radio("Run on", ["cpu", "xpu"], horizontal=True,  # xpu = Intel GPU
                      format_func={"cpu": "Processor", "xpu": "Intel graphics"}.get)
    limit = st.slider("Speed limit (km/h)", 20, 160, 100)
    lane = st.slider("Part of road to watch (metres from left)",
                     0.0, float(road["width"]), (0.0, float(road["width"])))
    keep = st.checkbox("Save over-limit vehicles to database", value=True)
    a, b = st.columns(2)
    live = a.button("Live", type="primary", width="stretch")
    make = b.button("Smooth", width="stretch")
    st.caption("Live: shows it working in real time. Smooth: processes every frame "
               "first, then plays at full speed.")
mode = "live" if live else "smooth" if make else None

top = st.empty()
numbers = st.empty()
left, right = st.columns([3, 1], gap="medium")
screen = left.empty()
right.markdown("**Over limit**")
alerts = right.empty()


def record(finished, rows, hits):
    """Keep finished vehicles; show and save the ones over the limit."""
    for row, picture in finished:
        rows.append(row)
        if not row["over"]:
            continue
        hits.append((row, picture))
        alerts.markdown(feed(hits), unsafe_allow_html=True)
        if keep:
            store.save(name, row, limit, picture)


def shrunk(img, wide):
    return cv2.resize(img, (wide, round(wide * img.shape[0] / img.shape[1] / 2) * 2))


def run_live():
    rows, hits, looks, seen, shown = [], [], 0, 0, None
    began = time.monotonic()
    for img, finished, seen in core.run(videos[name], road, device, limit, lane):
        record(finished, rows, hits)
        if img is None:
            continue
        if not looks:
            began = time.monotonic()
            top.markdown(header("Running"), unsafe_allow_html=True)
        looks += 1
        shown = shrunk(img, 960)
        screen.image(shown, channels="BGR", output_format="JPEG", width="stretch")
        if looks % 6 == 0:  # numbers change slowly; the picture gets the effort
            fps = looks / (time.monotonic() - began)
            numbers.markdown(cards(seen, rows, fps), unsafe_allow_html=True)
    if not looks:
        return None
    fps = looks / max(time.monotonic() - began, 0.001)
    return {"rows": rows, "hits": hits, "seen": seen, "fps": fps, "picture": shown}


def run_smooth():
    # an earlier result plays at once
    done = smooth.load(videos[name], road, limit, lane)
    if done:
        film, rows, hits, seen, stored = done
        if keep and not stored:  # it was made with saving switched off
            for row, picture in hits:
                store.save(name, row, limit, picture)
            smooth.mark_stored(videos[name], road, limit, lane)
        return {"rows": rows, "hits": hits, "seen": seen, "fps": None, "film": str(film)}
    rows, hits, looks, seen, out = [], [], 0, 0, None
    rate, total = core.video_info(videos[name])
    bar = st.progress(0.0, "Loading model (first time downloads it)")
    began = time.monotonic()
    for img, finished, seen in core.run(videos[name], road, device, limit, lane,
                                        live=False, name=smooth.MODEL):
        record(finished, rows, hits)
        if img is None:
            continue
        if not looks:
            began = time.monotonic()
            top.markdown(header("Preparing"), unsafe_allow_html=True)
        looks += 1
        picture = shrunk(img, min(1280, img.shape[1] // 2 * 2))
        if out is None:
            out, part = smooth.writer(picture, rate)
        out.send(picture.copy(order="C"))
        if looks % 10 == 0:
            screen.image(picture, channels="BGR", output_format="JPEG", width="stretch")
            fps = looks / (time.monotonic() - began)
            left_s = max(total - looks, 0) / fps
            bar.progress(min(looks / max(total, 1), 1.0),
                         f"Processing every frame, about {left_s:.0f} s left")
            numbers.markdown(cards(seen, rows, fps), unsafe_allow_html=True)
    bar.empty()
    if not looks:
        return None
    out.close()
    fps = looks / max(time.monotonic() - began, 0.001)
    film = smooth.save(videos[name], road, limit, lane, part, rows, hits, seen, keep)
    return {"rows": rows, "hits": hits, "seen": seen, "fps": fps, "film": str(film)}


# what the last run left on the page: one value, replaced on each run
if mode:
    st.session_state.pop("last", None)
    top.markdown(header("Preparing"), unsafe_allow_html=True)
    numbers.markdown(cards(), unsafe_allow_html=True)
    alerts.markdown(feed([]), unsafe_allow_html=True)
    result = (run_live if mode == "live" else run_smooth)()
    if result is None:
        st.error("Could not read this video.")
        st.stop()
    st.session_state["last"] = {"video": name, **result}

last = st.session_state.get("last")
if last and last["video"] == name:
    rows, hits = last["rows"], last["hits"]
    top.markdown(header("Finished"), unsafe_allow_html=True)
    numbers.markdown(cards(last["seen"], rows, last["fps"]), unsafe_allow_html=True)
    if "film" in last:
        screen.video(last["film"], autoplay=True, muted=True)
    else:
        screen.image(last["picture"], channels="BGR", width="stretch")
    alerts.markdown(feed(hits), unsafe_allow_html=True)
    with st.expander(f"All measured vehicles ({len(rows)})"):
        st.dataframe(rows, hide_index=True, width="stretch")
        st.download_button("Download speeds (CSV)", as_csv(rows), f"{name}.csv", "text/csv")
else:
    top.markdown(header("Ready"), unsafe_allow_html=True)
    numbers.markdown(cards(), unsafe_allow_html=True)
    screen.markdown('<div class="empty">Choose a video, then press Live or Smooth.</div>',
                    unsafe_allow_html=True)
    alerts.markdown(feed([]), unsafe_allow_html=True)

saved = store.recent()
for row in saved:  # the table shows the picture itself, not its file name
    file = core.DATA / row["picture"]
    row["picture"] = ("data:image/jpeg;base64," + base64.b64encode(file.read_bytes()).decode()
                      if file.exists() else None)
with st.expander(f"Database: {len(saved)} latest over-limit records", expanded=True):
    st.dataframe(saved, hide_index=True, width="stretch", row_height=72,
                 column_order=["picture", "speed_kmh", "limit_kmh", "vehicle", "video", "saved_at"],
                 column_config={"picture": st.column_config.ImageColumn("Vehicle", width="small")})
