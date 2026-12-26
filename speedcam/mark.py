"""The screen where the road is marked on a new video."""
import cv2
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from . import core


def mark_road(name, path, old):
    """Four clicks and two numbers. `old` is the road marked before, if any."""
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
    for x, y in points:
        cv2.circle(view, (round(x * scale), round(y * scale)), 7, (0, 255, 255), -1)
    good = False
    if len(points) == 4:
        corners = core.order_points(points)
        good = core.usable(corners, width, height)
        cv2.polylines(view, [(corners * scale).astype(int)], True, (0, 255, 255), 2)
    click = streamlit_image_coordinates(
        cv2.cvtColor(view, cv2.COLOR_BGR2RGB), width="stretch", key=f"road-{name}",
        image_format="JPEG", jpeg_quality=85, cursor="crosshair")
    # the component repeats its last click on every rerun: take each one once
    if click and click["unix_time"] != draft["click"]:
        draft["click"] = click["unix_time"]
        if len(points) < 4:
            ratio = width / click["width"]
            points.append((click["x"] * ratio, click["y"] * ratio))
            st.rerun()

    if len(points) == 4 and not good:
        st.warning("These points do not make a road shape. Press Clear and try again.")
    a, b = st.columns(2)
    wide = a.number_input("Real width of the marked area (metres)", 2.0, 60.0,
                          old and float(old["width"]), help="One lane is about 3.5 m.")
    long = b.number_input("Real length of the marked area (metres)", 10.0, 1000.0,
                          old and float(old["length"]),
                          help="Measure on a map, between things you can see.")
    st.caption("A length that is 10% wrong gives speeds that are 10% wrong.")

    missing = [text for text, have in (("4 points", len(points) == 4),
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
