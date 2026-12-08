import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="VizExperts | CAD Part Checker", page_icon="🔩", layout="wide")
st.title("CAD vs Real Image — Part Presence Checker")
st.caption("VizExperts AI Developer Assignment | Problem Statement 1")
st.info(
    "Prototype scope: the supplied CAD mask contains 32 labelled CAD regions. "
    "This demo visualizes all CAD labels and checks the five front-face fastener locations "
    "in the supplied fixed-view photographs. Internal/occluded parts are not judged from a 2D photo."
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
JSON_PATH = DATA / "0000.json"
DEFAULT_IMAGES = ["BG_00_TestImage.png", "BG_00_TestImage2.png", "BG_00.png", "BG_00_TestImage3.png"]

# Calibrated normalized centers for the five front-face fasteners in the supplied fixed-view samples.
# This is a fixed-view prototype, not a general-purpose detector for arbitrary camera angles.
FASTENER_ZONES = [
    ("Top-left", 0.380, 0.347),
    ("Top-right", 0.675, 0.344),
    ("Center", 0.535, 0.511),
    ("Bottom-left", 0.405, 0.669),
    ("Bottom-right", 0.665, 0.653),
]

@st.cache_data(show_spinner=False)
def load_part_map(json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    items = next(iter(raw.values()))
    return {int(item["StencilValue"]): item["Name"] for item in items}

@st.cache_data(show_spinner=False)
def load_mask(mask_path: str):
    # The BMP is RGB with stencil values in the red channel.
    rgb = np.array(Image.open(mask_path).convert("RGB"))
    return rgb[:, :, 0]

def read_image(file):
    rgb = np.array(Image.open(file).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def detect_front_fasteners(bgr, roi_scale=0.055, min_circle_score=0.0):
    """Find circular fastener-head evidence in calibrated local image regions."""
    h, w = bgr.shape[:2]
    min_dim = min(h, w)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    annotated = bgr.copy()
    rows = []
    roi_radius = max(30, int(min_dim * roi_scale))
    max_circle_radius = max(25, int(min_dim * 0.035))

    for label, nx, ny in FASTENER_ZONES:
        cx, cy = int(nx * w), int(ny * h)
        x1, y1 = max(0, cx-roi_radius), max(0, cy-roi_radius)
        x2, y2 = min(w, cx+roi_radius), min(h, cy+roi_radius)
        roi = gray[y1:y2, x1:x2]
        # Hough works on each expected location separately, reducing background clutter.
        circles = cv2.HoughCircles(
            cv2.GaussianBlur(roi, (7, 7), 1.5), cv2.HOUGH_GRADIENT,
            dp=1.2, minDist=max(20, int(min_dim * 0.008)),
            param1=100, param2=26, minRadius=max(12, int(min_dim * 0.005)),
            maxRadius=max_circle_radius
        )
        candidates = []
        roi_cx, roi_cy = cx-x1, cy-y1
        if circles is not None:
            for px, py, radius in np.round(circles[0]).astype(int):
                distance = float(np.hypot(px-roi_cx, py-roi_cy))
                if distance <= roi_radius * 0.55:
                    # Closer circles receive a higher location-consistency score.
                    location_score = max(0.0, 1.0 - distance/(roi_radius*0.55))
                    size_score = min(1.0, radius/max(1.0, min_dim*0.018))
                    score = 0.8*location_score + 0.2*size_score
                    candidates.append((score, int(px+x1), int(py+y1), int(radius), distance))
        candidates.sort(reverse=True, key=lambda item: item[0])

        if candidates and candidates[0][0] >= min_circle_score:
            score, px, py, radius, distance = candidates[0]
            status = "Present"
            color = (40, 190, 75)
            draw_center = (px, py)
            draw_radius = max(18, radius)
            evidence = "Circular fastener-like feature found near expected location"
        else:
            # A blank expected zone is called absent only within this calibrated view.
            # The report explicitly records the method and does not claim universal detection.
            score = candidates[0][0] if candidates else 0.0
            status = "Absent (not detected)"
            color = (40, 50, 230)
            draw_center = (cx, cy)
            draw_radius = max(28, int(min_dim*0.025))
            evidence = "No matching circular feature found in calibrated region"

        cv2.circle(annotated, draw_center, draw_radius, color, max(3, int(min_dim*0.0015)))
        text_y = max(28, draw_center[1]-draw_radius-10)
        cv2.putText(annotated, f"{label}: {status}", (max(5, draw_center[0]-draw_radius), text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.45, min_dim/4200), color, 2, cv2.LINE_AA)
        rows.append({
            "Visible location": label,
            "Status": status,
            "Detection score": round(float(score), 3),
            "Evidence": evidence,
            "Method": "Local Hough-circle evidence (fixed-view baseline)"
        })
    return annotated, rows

if not JSON_PATH.exists():
    st.error("Dataset JSON not found. Keep the supplied files inside the data/ folder.")
    st.stop()

part_map = load_part_map(str(JSON_PATH))
mask_path = DATA / "Mask_00_00.bmp"
cad_path = DATA / "FG_00.png"
with st.sidebar:
    st.header("Dataset information")
    st.metric("JSON part labels", len(part_map))
    st.write("CAD render: `data/FG_00.png`")
    st.write("Segmentation mask: `data/Mask_00_00.bmp`")
    st.caption("Detection is calibrated for the supplied front-view sample photographs.")
    st.divider()
    st.subheader("Detection settings")
    roi_scale = st.slider("Search region size", 0.040, 0.075, 0.055, 0.005)
    min_score = st.slider("Minimum circle evidence", 0.0, 1.0, 0.0, 0.05)

run_tab, seg_tab, map_tab = st.tabs(["Run detection", "CAD segmentation view", "CAD part map"])
with run_tab:
    uploaded = st.file_uploader("Upload a real image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    selected = st.selectbox("Or choose a supplied sample", DEFAULT_IMAGES)
    if uploaded is not None:
        image = read_image(uploaded)
        source_name = uploaded.name
    else:
        image_path = DATA / selected
        if not image_path.exists():
            st.warning(f"{selected} is missing from data/. Upload a real image above.")
            st.stop()
        image = read_image(image_path)
        source_name = selected

    overlay, rows = detect_front_fasteners(image, roi_scale, min_score)
    left, right = st.columns(2)
    with left:
        st.subheader("Input real image")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
    with right:
        st.subheader("Detection overlay")
        st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), use_container_width=True)

    report = pd.DataFrame(rows)
    st.subheader("Part presence report")
    st.dataframe(report, use_container_width=True, hide_index=True)
    present_count = sum(row["Status"] == "Present" for row in rows)
    absent_count = len(rows) - present_count
    c1, c2, c3 = st.columns(3)
    c1.metric("Visible locations checked", len(rows))
    c2.metric("Present", present_count)
    c3.metric("Not detected", absent_count)

    st.caption("Interpretation: 'Absent (not detected)' means no matching feature was found at that expected location in this fixed-view image. Verify camera alignment before treating it as a manufacturing defect.")
    if st.button("Save output files", type="primary"):
        OUTPUTS.mkdir(exist_ok=True)
        stem = Path(source_name).stem
        annotated_path = OUTPUTS / f"{stem}_annotated.png"
        csv_path = OUTPUTS / f"{stem}_report.csv"
        cv2.imwrite(str(annotated_path), overlay)
        report.to_csv(csv_path, index=False)
        st.success(f"Saved: {annotated_path.name} and {csv_path.name} in outputs/.")
        with open(annotated_path, "rb") as f:
            st.download_button("Download annotated image", f, file_name=annotated_path.name, mime="image/png")
        with open(csv_path, "rb") as f:
            st.download_button("Download CSV report", f, file_name=csv_path.name, mime="text/csv")

with seg_tab:
    st.subheader("CAD render and segmentation mask")
    if cad_path.exists() and mask_path.exists():
        cad_rgb = np.array(Image.open(cad_path).convert("RGB"))
        labels = load_mask(str(mask_path))
        if labels.shape != cad_rgb.shape[:2]:
            st.error("CAD image and mask dimensions do not match.")
        else:
            # Deterministic color per stencil value; only labels present in the JSON are shown.
            color_mask = np.zeros_like(cad_rgb)
            rng = np.random.default_rng(17)
            for value in sorted(part_map):
                color = rng.integers(55, 240, size=3, dtype=np.uint8)
                color_mask[labels == value] = color
            overlay_rgb = cv2.addWeighted(cad_rgb, 0.48, color_mask, 0.75, 0)
            a, b = st.columns(2)
            with a:
                st.image(cad_rgb, caption="Original CAD reference", use_container_width=True)
            with b:
                st.image(overlay_rgb, caption="CAD parts highlighted by segmentation mask", use_container_width=True)
            values_present = set(int(v) for v in np.unique(labels))
            mapped_present = len(values_present.intersection(part_map.keys()))
            st.success(f"Loaded {mapped_present} of {len(part_map)} JSON-labelled mask values.")
            if 32 in values_present and 32 not in part_map:
                st.warning("Mask contains pixel value 32, but the JSON does not define a part name for it.")
    else:
        st.warning("CAD image or segmentation mask is missing from data/.")

with map_tab:
    st.subheader("Part names from supplied JSON")
    st.write("The JSON maps segmentation-mask pixel values to CAD part names.")
    map_df = pd.DataFrame([{"Pixel value": value, "Part name": name} for value, name in sorted(part_map.items())])
    st.dataframe(map_df, use_container_width=True, hide_index=True)
    st.download_button("Download part map CSV", map_df.to_csv(index=False).encode("utf-8"), "cad_part_map.csv", "text/csv")
    st.caption("The mask provides CAD-side segmentation labels. A single 2D photograph cannot reliably verify every internal, rear-facing, or occluded CAD component.")
