# VizExperts AI Assignment — CAD vs Real Image Part Presence Checker

**Selected problem statement:** Problem Statement 1 (working prototype)

A Streamlit + OpenCV prototype that compares a supplied real photograph with the CAD reference assets. It visualizes the CAD segmentation mask using the supplied JSON part-name mapping and checks five calibrated front-face fastener locations in the provided fixed-view photographs.

## Features

- Upload a real JPG/PNG image or select one of the supplied sample photographs.
- Highlight detected fastener-like circular features in green and locations with no matching feature in red.
- Display a per-location detection report and export an annotated PNG plus CSV report.
- Visualize the CAD image with segmentation-mask labels highlighted.
- Display and export the JSON pixel-value-to-part-name mapping (32 entries).

## Project structure

```text
vizexperts_ai_assignment/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── 0000.json
│   ├── FG_00.png
│   ├── Mask_00_00.bmp
│   ├── BG_00.png
│   ├── BG_00_TestImage.png
│   ├── BG_00_TestImage2.png
│   └── BG_00_TestImage3.png
└── outputs/                 # created when outputs are saved
```

## Run locally (Windows / Git Bash)

```bash
python -m venv venv
source venv/Scripts/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

For Windows PowerShell activation, use `venv\\Scripts\\Activate.ps1` instead of the Git Bash `source` command.

## Run on Google Colab

This project is designed for a local Streamlit run. For Colab, install requirements and expose Streamlit using a tunnel service; local execution is simpler for this submission.

## Detection approach and limitations

The supplied sample images use a similar front-facing camera view. The prototype therefore uses five calibrated normalized image regions and local Hough-circle evidence to detect the visible front-face fastener heads. The CAD segmentation tab uses the supplied BMP mask and JSON mapping to highlight CAD-side regions.

This is a **fixed-view baseline**, not a trained object-detection model and not a general-purpose 32-class real-image segmenter. A red result means no matching circular feature was detected in that expected region; camera movement, scale changes, lighting, blur, or occlusion can cause false results. Internal and hidden components are not assessable from one 2D photograph. For production use, add CAD-to-photo registration, labelled real-image training data, a trained detector/segmenter, and calibrated geometric inspection.

## Output files

Click **Save output files** in the Run detection tab. The app creates:

- `outputs/<image-name>_annotated.png`
- `outputs/<image-name>_report.csv`

The CAD part map can also be downloaded as `cad_part_map.csv` from the CAD part map tab.
