"""The screen where the road is marked on a new video."""
import cv2
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from . import core

PROMPT = """This picture is one frame from a fixed traffic camera. It is {w} x {h} pixels.
Give pixel coordinates in that size, with 0,0 at the top left.

1. "corners": 4 points around a straight, flat stretch where vehicles drive TOWARD
   the camera, on the painted edge lines, in this order: far left, far right,
   near right, near left. The two far points are at the same height, and so are
   the two near points. Near points are as low as the lines allow.
2. "dashes": on one dashed lane line inside that stretch, the lower tip of the
   nearest whole dash, then the lower tip of a dash farther away (about 4 dashes).
3. "dash_count": how many dashes you pass from the first tip to the second,
   counting the second and not the first.

Look closely and check each point. If you cannot see dashes clearly, use null for
"dashes" and "dash_count". Do not guess. Reply with JSON only:
{{"corners": [[x,y],[x,y],[x,y],[x,y]], "dashes": [[x,y],[x,y]], "dash_count": 0}}"""


def ask_ai(name, picture, full_width, draft):
    """Hand the frame and a prompt to an AI assistant, take its points back."""
    h, w = picture.shape[:2]
    with st.expander("Let an AI assistant suggest the points"):
        st.markdown("1. Download the frame.\n2. Give it to Claude with the prompt below.\n"
                    "3. Paste the reply here, then check the points on the picture.")
        st.caption("The frame can show number plates and faces. Blur them before uploading.")
        st.download_button("Download frame", cv2.imencode(".jpg", picture)[1].tobytes(),
                           f"{name}.jpg", "image/jpeg")
        st.code(PROMPT.format(w=w, h=h), language=None, wrap_lines=True)
        reply = st.text_area("Reply", key=f"reply-{name}")
        if st.button("Use these points", disabled=not reply):
            try:
                points, count = core.parse_marking(reply, w, h)
            except ValueError as error:
                st.error(str(error))
                return
            draft["points"] = [(x * full_width / w, y * full_width / w) for x, y in points]
            st.session_state[f"cycles-{name}"] = count
            st.rerun()



def mark_road(name, path, old):
    """Four corners, then width and length. `old` is the road marked before, if any."""
    first = next(core.frames(path), None)
    img = first[0]() if first else None
    if img is None:
        st.error("Could not read this video.")
        return
    height, width = img.shape[:2]
    scale = min(1.0, 1280 / width)
    view = cv2.resize(img, None, fx=scale, fy=scale)

    draft = st.session_state.get("draft")
    if not draft or draft["video"] != name:
        draft = st.session_state["draft"] = {"video": name, "points": [], "click": None}
    points = draft["points"]  # picture pixels, in click order

    st.markdown("**Mark the road:** click 4 corners of a straight, flat stretch "
                "where vehicles come toward the camera. Any order. Put the two near "
                "corners at the bottom edge: vehicles outside the shape are ignored.")
    st.markdown("**Length from lane dashes (optional):** then click where one dash "
                "starts and where another starts farther along.")
    # small enough that the assistant reads it at full size, so its pixels match ours
    fit = min(1.0, 1280 / max(width, height), (1_100_000 / (width * height)) ** 0.5)
    ask_ai(name, cv2.resize(img, None, fx=fit, fy=fit), width, draft)
    for i, (x, y) in enumerate(points):  # corners yellow, dash starts pink
        cv2.circle(view, (round(x * scale), round(y * scale)), 7,
                   (0, 255, 255) if i < 4 else (255, 0, 255), -1)
    good = False
    if len(points) >= 4:
        corners = core.order_points(points[:4])
        good = core.usable(corners, width, height)
        cv2.polylines(view, [(corners * scale).astype(int)], True, (0, 255, 255), 2)

    # The grid is drawn on the picture, above the boxes its numbers are typed in,
    # so read those from what was typed last.
    typed = st.session_state.get
    dashes = good and len(points) == 6
    long, step = None, 10.0
    if dashes:
        cycles, cycle = typed(f"cycles-{name}"), typed(f"cycle-{name}")
        if cycles and cycle:
            long, step = core.length_from_dashes(corners, *points[4:], cycles, cycle), cycle
            long = long if long and 10 <= long <= 1000 else None
    else:
        long = typed(f"long-{name}", old and float(old["length"]))
    if good and long:
        for line in core.grid_lines(corners, long, step):
            cv2.line(view, *(line * scale).astype(int).tolist(), (255, 200, 0), 1)

    click = streamlit_image_coordinates(
        cv2.cvtColor(view, cv2.COLOR_BGR2RGB), width="stretch", key=f"road-{name}",
        image_format="JPEG", jpeg_quality=85, cursor="crosshair")

    a, b = st.columns(2)
    wide = a.number_input("Real width of the marked area (metres)", 2.0, 60.0,
                          old and float(old["width"]), help="One lane is about 3.5 m.")
    if dashes:
        c, d = st.columns(2)
        c.number_input("Dashes from first pink point to second", 1, 100, None,
                       key=f"cycles-{name}",
                       help="Count dash starts after the first one, up to and "
                            "including the second.")
        d.number_input("One dash plus one gap (metres)", 2.0, 40.0, None,
                       key=f"cycle-{name}",
                       help="Differs by country and road. Look it up or measure "
                            "it on a map.")
        if long:
            b.metric("Length of the marked area", f"{long:.0f} m")
        elif cycles and cycle:
            st.warning("These two points give no usable length. Clear and try again.")
    else:
        b.number_input("Real length of the marked area (metres)", 10.0, 1000.0,
                       old and float(old["length"]), key=f"long-{name}",
                       help="Measure on a map, between things you can see.")
    if good and long:
        st.caption(f"Blue lines are {step:g} m apart. Check them against dashes or "
                   "posts: a length that is 10% wrong gives speeds that are 10% wrong.")

    # the component repeats its last click on every rerun: take each one once
    if click and click["unix_time"] != draft["click"]:
        draft["click"] = click["unix_time"]
        if len(points) < 6:
            ratio = width / click["width"]
            points.append((click["x"] * ratio, click["y"] * ratio))
            st.rerun()

    if len(points) >= 4 and not good:
        st.warning("These points do not make a road shape. Press Clear and try again.")

    missing = [text for text, have in (("4 points", len(points) >= 4),
                                       ("width", wide), ("length", long)) if not have]
    if missing:
        st.info(f"To save, still needed: {', '.join(missing)}.")
    save, clear, cancel = st.columns(3)
    if save.button("Save road", type="primary", width="stretch",
                   disabled=not (good and wide and long)):
        core.save_road(name, {"size": [width, height],
                              "picture": corners.round().astype(int).tolist(),
                              "width": wide, "length": long})
        close()
    if clear.button("Clear points", width="stretch"):
        points.clear()
        st.rerun()
    if old and cancel.button("Cancel", width="stretch"):
        close()


def close():
    for key in ("draft", "marking", "last"):  # results of the old marking are stale
        st.session_state.pop(key, None)
    st.rerun()