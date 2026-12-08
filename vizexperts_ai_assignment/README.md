# VizExperts AI Developer Assignment — Problem Statement 1

## Goal
Build a working baseline to compare a CAD reference with a real photograph and report whether visible front-face fastener locations are present.

## Dataset
Place the supplied files in `data/`:
- `FG_00.png` — CAD render
- `Mask_00_00.bmp` — CAD segmentation mask
- `0000.json` — mapping of mask pixel values to part names
- `BG_00_TestImage.png`, `BG_00_TestImage2.png`, `BG_00.png`, `BG_00_TestImage3.png` — real photographs

## Run locally (Windows)
```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```
Open the local URL printed by Streamlit (usually http://localhost:8501).

## How it works
1. Reads the supplied JSON and builds a mapping from `StencilValue` to part name.
2. Reads the CAD segmentation mask and JSON mapping, and displays the CAD parts as a colored overlay.
3. Loads a real photograph and converts it to grayscale.
4. Uses OpenCV Hough-circle detection and local edge evidence around five expected front-face fastener locations.
5. Draws green circles for detected locations and red circles for locations not detected.
6. Shows a table and can save an annotated image and CSV report.

## Important scope / limitation
This is a fixed-view proof-of-concept, not a production-grade detector trained to recognize all 32 CAD labels. The CAD mask and JSON are used to inspect and display the available CAD part labels. The visual detector currently evaluates five visible front-face fastener positions in the supplied sample framing. A part hidden or occluded in a photograph must be reported as **Not assessable**, not confidently absent. For general viewpoints and all 32 parts, the next step is to annotate more real images and train/validate an object detector or segmentation model, with image registration and viewpoint handling.

## Output
Use the **Save output files** button to create an annotated PNG and CSV report in `outputs/`.
