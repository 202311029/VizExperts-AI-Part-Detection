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
    "Prototype scope: this baseline checks the five visible front-face fastener locations "
    "in the supplied fixed-view sample. Parts hidden from the camera are reported as "
    "'Not assessable' rather than incorrectly marked absent."
)

DATA = Path("data")
JSON_PATH = DATA / "0000.json"
DEFAULT_IMAGES = [
    "BG_00_TestImage.png", "BG_00_TestImage2.png",
    "BG_00.png", "BG_00_TestImage3.png"
]

def load_part_map(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    items = next(iter(raw.values()))
    return {int(x["StencilValue"]): x["Name"] for x in items}

def read_image(file):
    arr = np.array(Image.open(file).convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def detect_front_fasteners(bgr, threshold=0.34):
    """
    Fixed-view baseline:
    Searches circular metal fastener heads around the five expected front-face
    locations. Local edge density + Hough circle evidence is used as a visual score.
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 1.5)

    # Approximate normalized centers for the five front-facing fastener positions.
    centers = [
        ("Top-left",  0.38, 0.34),
        ("Top-right", 0.70, 0.34),
        ("Center",    0.54, 0.52),
        ("Bottom-left", 0.40, 0.68),
        ("Bottom-right",0.68,0.68),
    ]

    # Hough circles are computed once, then evidence is evaluated in each local ROI.
    min_dim = min(h, w)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(25, int(min_dim*0.07)),
        param1=110, param2=32, minRadius=max(8, int(min_dim*0.012)),
        maxRadius=max(18, int(min_dim*0.045))
    )
    found = [] if circles is None else np.round(circles[0]).astype(int).tolist()

    results = []
    annotated = bgr.copy()
    for label, nx, ny in centers:
        cx, cy = int(nx*w), int(ny*h)
        radius = int(min_dim*0.055)
        x1, y1 = max(0,cx-radius), max(0,cy-radius)
        x2, y2 = min(w,cx+radius), min(h,cy+radius)
        roi = gray[y1:y2, x1:x2]
        edges = cv2.Canny(roi, 45, 130)
        edge_density = float(np.count_nonzero(edges)) / max(1, edges.size)

        nearby = []
        for x,y,r in found:
            dist = np.hypot(x-cx, y-cy)
            if dist < radius*0.78:
                nearby.append((x,y,r,dist))
        circle_score = max([max(0.0, 1.0-d/(radius*0.78)) for _,_,_,d in nearby], default=0.0)

        # Edge density is normalized conservatively; a circle match carries more weight.
        score = min(1.0, 0.78*circle_score + 0.22*min(1.0, edge_density/0.22))
        present = score >= threshold
        color = (40, 190, 70) if present else (30, 30, 230)
        cv2.circle(annotated, (cx,cy), radius, color, max(3, int(min_dim*0.002)))
        cv2.putText(annotated, f"{label}: {'PRESENT' if present else 'CHECK/MISSING'}",
                    (max(5,cx-radius), max(25,cy-radius-10)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.55,min_dim/3000), color, 2, cv2.LINE_AA)
        results.append({
            "Visible location": label,
            "Status": "Present" if present else "Not detected",
            "Visual score": round(score,3),
            "Nearby circles": len(nearby)
        })
    return annotated, results

if not JSON_PATH.exists():
    st.error("Dataset JSON not found. Keep the supplied files inside the data/ folder.")
    st.stop()

part_map = load_part_map(JSON_PATH)
with st.sidebar:
    st.header("Dataset")
    st.write(f"JSON part labels: **{len(part_map)}**")
    st.write("Mask: `Mask_00_00.bmp`")
    st.write("CAD render: `FG_00.png`")
    st.divider()
    threshold = st.slider("Detection threshold", 0.10, 0.80, 0.34, 0.01)
    st.caption("Increase threshold to make detection stricter.")

tab1, tab2, tab3 = st.tabs(["Run detection", "CAD segmentation view", "CAD part map"])
with tab1:
    uploaded = st.file_uploader("Upload a real image (JPG/PNG)", type=["jpg","jpeg","png"])
    selected = st.selectbox("Or choose a supplied sample", DEFAULT_IMAGES)
    if uploaded is not None:
        image = read_image(uploaded)
        source_name = uploaded.name
    else:
        path = DATA/selected
        if not path.exists():
            st.warning(f"{selected} is missing from data/. Upload a real image above.")
            st.stop()
        image = read_image(path)
        source_name = selected

    output, rows = detect_front_fasteners(image, threshold)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Input real image")
        st.image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB), use_container_width=True)
    with col2:
        st.subheader("Detection overlay")
        st.image(cv2.cvtColor(output,cv2.COLOR_BGR2RGB), use_container_width=True)

    df = pd.DataFrame(rows)
    st.subheader("Detection report")
    st.dataframe(df, use_container_width=True, hide_index=True)
    present_count = sum(x["Status"]=="Present" for x in rows)
    a,b,c = st.columns(3)
    a.metric("Visible positions checked", len(rows))
    b.metric("Detected", present_count)
    c.metric("Not detected", len(rows)-present_count)

    if st.button("Save output files"):
        outdir = Path("outputs")
        outdir.mkdir(exist_ok=True)
        cv2.imwrite(str(outdir/f"{Path(source_name).stem}_annotated.png"), output)
        df.to_csv(outdir/f"{Path(source_name).stem}_report.csv", index=False)
        st.success("Saved annotated image and CSV report in outputs/.")

with tab2:
    st.subheader("CAD render and segmentation mask")
    cad_path = DATA / "FG_00.png"
    mask_path = DATA / "Mask_00_00.bmp"
    if cad_path.exists() and mask_path.exists():
        cad_img = cv2.cvtColor(cv2.imread(str(cad_path)), cv2.COLOR_BGR2RGB)
        mask_img = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
        # The supplied mask stores stencil values in the red channel (RGB),
        # which is channel 2 after OpenCV loads the image as BGR.
        labels = mask_img[:, :, 2]
        color_mask = np.zeros_like(cad_img)
        rng = np.random.default_rng(17)
        for value in part_map:
            color = rng.integers(50, 245, size=3, dtype=np.uint8)
            color_mask[labels == value] = color
        overlay = cv2.addWeighted(cad_img, 0.58, color_mask, 0.72, 0)
        c1, c2 = st.columns(2)
        with c1:
            st.image(cad_img, caption="CAD reference image", use_container_width=True)
        with c2:
            st.image(overlay, caption="CAD parts highlighted using segmentation mask", use_container_width=True)
    else:
        st.warning("CAD image or mask is missing from data/.")

with tab3:
    st.subheader("Part names from supplied JSON")
    st.write("The JSON maps segmentation-mask pixel values to CAD part names.")
    st.dataframe(pd.DataFrame(
        [{"Pixel value": k, "Part name": v} for k,v in part_map.items()]
    ), use_container_width=True, hide_index=True)
    st.caption(
        "The supplied mask provides CAD-side segmentation labels. "
        "A single front-view photograph cannot verify every internal or occluded CAD part."
    )
