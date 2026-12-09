# AI Traffic Monitoring System — Zambia Prototype

An AI-powered traffic monitoring, vehicle tracking, and speed estimation prototype designed for Zambian road networks. Built to run in **Google Colab**, the system combines computer vision (**Ultralytics YOLO** + **OpenCV**) with **Google Maps Roads API** to automatically classify road zones, enforce official Zambian speed limits, and generate annotated video outputs and detection logs.

---

## Key Features

- **Vehicle Detection & Tracking:** Uses Ultralytics YOLO with `lapx` tracking to detect and track vehicles across video frames.
- **Zambian Speed Zone Enforcement:** Incorporates official speed limits based on the **Zambian Road Traffic Act** and **Road Development Agency (RDA)** standards:
  - **Highway / Open Road:** 100 km/h
  - **Peri-urban / Outer Road:** 70 km/h
  - **Urban / Built-up Area:** 50 km/h
  - **Residential Area:** 50 km/h
  - **T-Junction / Intersection:** 50 km/h
  - **Roundabout:** 30 km/h
  - **School / Hospital Zone:** 25 km/h
- **GPS-Informed Road Classification (v5):** Integrates with the **Google Maps Roads API** (with Satellite/Elevation fallback and manual lock support) to determine exact road types and speed limits from GPS coordinates.
- **Automated Logging & Output:** Exports annotated MP4 videos (`traffic_detected.mp4`) and structured CSV logs (`detection_log.csv`) for post-run analysis.

---

## Project Structure

```text
├── code/
│   ├── traffic_monitor_v2.py         # Early prototype with plate screenshots & logs
│   ├── traffic_monitor_v3.py         # Improved tracking & detection pipeline
│   ├── traffic_monitor_v4_full.py    # Full feature iteration
│   └── traffic_monitor_v5_perfect.py # Latest version: GPS/Maps API road classification & clean video output
├── V2/                               # Test outputs (videos, CSV logs, plate screenshots)
├── V3/                               # Test outputs for v3
├── V4/                               # Test outputs for v4
└── v5/                               # Latest test outputs (detection_log.csv, traffic_detected.mp4)
```

---

## Getting Started (Google Colab)

1. Open [Google Colab](https://colab.research.google.com/) and create a new notebook.
2. Copy the cells from `code/traffic_monitor_v5_perfect.py` (organized as `CELL 1` through `CELL 7`) into separate Colab cells.
3. Run **Cell 1** to install dependencies:
   ```bash
   pip install ultralytics lapx requests -q
   ```
4. Run **Cell 2** to upload your traffic footage (`.mp4`).
5. *(Optional)* Enter your **Google Maps API Key** and GPS coordinates in **Cell 3B** for automatic road-type and speed-limit detection, or use the manual zone lock.
6. Run the remaining cells to process the video and download the annotated output and CSV logs.

---

## Tech Stack

- **Computer Vision:** Ultralytics YOLO, OpenCV (`cv2`), `lapx`
- **Data & Processing:** NumPy, Pandas
- **Geolocation & Road Data:** Google Maps Roads API
- **Environment:** Google Colab (Python 3)

---

## Notes on Large Files

The `V2/`, `V3/`, `V4/`, and `v5/` folders contain sample `.mp4` output videos. If any video files exceed GitHub's 100 MB file size limit, consider using **Git LFS** or excluding `.mp4` files via `.gitignore` before pushing.
