# AI Climbing — Hold Picker

A local web app for marking climbing holds on wall photos, selecting routes by color, and identifying start and finish holds. Upload a photo, click a hold to outline it, and refine the route in an interactive canvas.

## Features

- JPEG, PNG, and HEIC photo uploads, with image orientation correction and resizing.
- Click-to-outline segmentation with Segment Anything 2.1.
- Route selection by color, with manual corrections and start/finish labels.
- Pan, zoom, undo, adjustable outlines, and JSON export.
- Local photo and annotation storage through a FastAPI backend.
- Separate scripts for dataset preparation, detector training, evaluation, and experimental route planning.

## Stack

Python, FastAPI, PyTorch, Hugging Face Transformers, OpenCV, Pillow, and a browser interface built with JavaScript and Canvas.

## Run locally

Use a Python version supported by the PyTorch and Transformers packages on your machine.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn server.app:app --host 127.0.0.1 --port 8000
```

Open <http://localhost:8000>. On macOS, `./run.sh` also starts the app and opens the browser after dependencies are installed. The segmentation model downloads on first use, so an internet connection and additional disk space are needed initially.

## Repository map

| Path | Purpose |
| --- | --- |
| `server/app.py` | Upload, segmentation, annotation, and route-selection API |
| `web/` | Photo picker and interactive route editor |
| `climbing/` | Segmentation, color matching, hold selection, and experiments |
| `scripts/` | Dataset preparation, evaluation, and training utilities |
| `tests/ui_smoke.py` | Browser smoke-test script |

## Data and limitations

This is a source archive. The original datasets, downloaded ZIP, saved uploads, and experiment runs were intentionally omitted. The main app can accept new uploads; dataset-dependent scripts need their own input data. Uploads and annotations are created under `data/` when the app runs.

Automatic selections require review and can be corrected manually. The app does not determine a safe climbing sequence or distinguish every hold's hand/foot usage. Model weights and third-party dependencies retain their upstream terms.
