# =============================================================
# AI TRAFFIC MONITORING SYSTEM — Zambia Prototype v2
# Google Colab Notebook  |  Paste each cell in order
# =============================================================

# ─────────────────────────────────────────────
# CELL 1 — Install all packages
# ─────────────────────────────────────────────
!pip install ultralytics easyocr lapx -q
print("All packages installed!")


# ─────────────────────────────────────────────
# CELL 2 — Upload your traffic video
# ─────────────────────────────────────────────
from google.colab import files

print("Click 'Choose Files' and upload your traffic video (MP4)...")
uploaded = files.upload()
video_path = list(uploaded.keys())[0]
print(f"Uploaded: {video_path}")


# ─────────────────────────────────────────────
# CELL 3 — Imports and configuration
# ─────────────────────────────────────────────
from ultralytics import YOLO
import cv2, numpy as np, os, zipfile, glob
import pandas as pd
from google.colab import files as colab_files
import easyocr

# ── All land vehicles in COCO dataset ──
VEHICLE_CLASSES = {
    1: 'bicycle',
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    6: 'train',       # detects the train vehicle itself
    7: 'truck',
}
CLASS_IDS = list(VEHICLE_CLASSES.keys())

# ── Bounding box colours per class (BGR format for OpenCV) ──
CLASS_COLORS = {
    1: (0, 165, 255),    # bicycle  → orange
    2: (255, 80,  0),    # car      → blue
    3: (0, 200, 100),    # motorcycle → green
    5: (200, 0,  200),   # bus      → purple
    6: (200, 200,  0),   # train    → cyan
    7: (0,  50,  255),   # truck    → red
}

# ── Speed calibration ──
# Assumes average car body width ≈ 2 metres (adjust for your camera angle)
CAR_WIDTH_METERS = 2.0

print("Configuration ready.")
print("Detecting:", list(VEHICLE_CLASSES.values()))
print()
print("NOTE: 'Tracks' (railway rails) are not a COCO class.")
print("This system detects TRAIN VEHICLES (class 6), not the rails themselves.")


# ─────────────────────────────────────────────
# CELL 4 — Load detection + OCR models
# ─────────────────────────────────────────────
print("Loading YOLOv8 vehicle model...")
vehicle_model = YOLO('yolov8n.pt')
print("Vehicle model ready (detects 6 vehicle types)")

print()
print("Loading OCR engine — first run downloads ~120MB, takes ~60 sec...")
ocr = easyocr.Reader(['en'], gpu=False, verbose=False)
print("OCR engine ready!")


# ─────────────────────────────────────────────
# CELL 5 — Run full detection pipeline
# (tracking + speed + licence plates + screenshots)
# ─────────────────────────────────────────────

# ── Create output folders ──
os.makedirs('plates', exist_ok=True)
os.makedirs('output', exist_ok=True)

# ── Read video properties ──
cap = cv2.VideoCapture(video_path)
FPS    = cap.get(cv2.CAP_PROP_FPS) or 25.0
VW     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
VH     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
TOTAL  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()
print(f"Video: {VW}x{VH}  |  {FPS:.1f} FPS  |  {TOTAL} frames  |  {TOTAL/FPS:.0f} seconds")

# ── Output video writer ──
out_video = cv2.VideoWriter(
    'output/traffic_detected.mp4',
    cv2.VideoWriter_fourcc(*'mp4v'),
    FPS, (VW, VH)
)

# ── Tracking state ──
track_history  = {}   # tid → list of (frame_n, cx, cy)
speed_buffer   = {}   # tid → [rolling speed values in km/h]
plates_saved   = {}   # tid → plate text (once saved, remember it)
ppm            = None # pixels per metre — calibrated automatically
log_rows       = []   # one row per detection per frame
plate_rows     = []   # one row per confirmed plate read

# ────────────────────────────
# Helper: estimate speed
# ────────────────────────────
def get_speed(tid, fn, cx, cy):
    """Returns (kmh, mph) or (None, None) if not enough data yet."""
    global ppm
    if ppm is None or ppm < 1:
        return None, None

    history = track_history.setdefault(tid, [])
    history.append((fn, cx, cy))

    # Need at least 4 frames of history
    if len(history) < 4:
        return None, None

    # Compare current position to position N frames ago (up to 6)
    lookback   = min(6, len(history) - 1)
    old_f, ox, oy = history[-lookback - 1]
    new_f, nx, ny  = history[-1]
    frames_elapsed = new_f - old_f
    if frames_elapsed == 0:
        return 0.0, 0.0

    pixel_dist   = np.hypot(nx - ox, ny - oy)
    metres       = pixel_dist / ppm
    seconds      = frames_elapsed / FPS
    speed_ms     = metres / seconds
    speed_kmh    = speed_ms * 3.6

    # Rolling average to smooth out noise
    buf = speed_buffer.setdefault(tid, [])
    buf.append(speed_kmh)
    if len(buf) > 8:
        buf.pop(0)
    avg_kmh = float(np.mean(buf))
    avg_mph = avg_kmh * 0.621371

    return round(avg_kmh, 1), round(avg_mph, 1)

# ────────────────────────────
# Helper: read licence plate
# ────────────────────────────
def try_read_plate(frame, x1, y1, x2, y2):
    """
    Crops the vehicle region, focuses on the lower 45% (where plates sit),
    upscales and thresholds, then runs EasyOCR.
    Returns (plate_text, confidence) or (None, 0.0).
    """
    pad = 6
    rx1 = max(0, x1 - pad)
    ry1 = max(0, y1 - pad)
    rx2 = min(VW, x2 + pad)
    ry2 = min(VH, y2 + pad)

    crop = frame[ry1:ry2, rx1:rx2]
    if crop.size < 200:
        return None, 0.0

    # Lower 45% of crop = where the front/rear plate lives
    h = crop.shape[0]
    zone = crop[int(h * 0.55):, :]
    if zone.size < 100:
        return None, 0.0

    # Preprocess: upscale → grayscale → Otsu threshold
    zone  = cv2.resize(zone, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    gray  = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)
    _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Run OCR, only allow alphanumeric chars
    results = ocr.readtext(
        thr,
        allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 '
    )

    best_text, best_conf = None, 0.0
    for (_, text, conf) in results:
        clean = ''.join(c for c in text.upper() if c.isalnum())
        # Zambian plates: 3 letters + 3 numbers, e.g. ABJ 1234 or BAF 2345 N
        if 4 <= len(clean) <= 10 and conf > best_conf:
            best_text, best_conf = clean, conf

    return best_text, best_conf

# ────────────────────────────
# Main processing loop
# ────────────────────────────
print("\nStarting detection + tracking + plate reading...")
print("─" * 55)

frame_n = 0

for result in vehicle_model.track(
    source=video_path,
    stream=True,
    conf=0.35,            # confidence threshold (0.35 = 35%)
    classes=CLASS_IDS,
    persist=True,
    tracker="bytetrack.yaml"
):
    frame  = result.orig_img.copy()
    frame_n += 1

    if result.boxes is not None and len(result.boxes):

        boxes   = result.boxes.xyxy
        classes = result.boxes.cls
        confs   = result.boxes.conf
        ids     = result.boxes.id

        # ── Auto-calibrate ppm from first visible car width ──
        if ppm is None:
            for bx, cl in zip(boxes, classes):
                if int(cl) == 2:
                    w_px = float(bx[2] - bx[0])
                    if w_px > 30:
                        ppm = w_px / CAR_WIDTH_METERS
                        break

        for i in range(len(boxes)):
            x1, y1, x2, y2 = [int(v) for v in boxes[i]]
            cls_id   = int(classes[i])
            conf     = float(confs[i])
            cls_name = VEHICLE_CLASSES.get(cls_id, 'vehicle')
            color    = CLASS_COLORS.get(cls_id, (255, 255, 255))
            tid      = int(ids[i]) if ids is not None else -1
            cx, cy   = (x1 + x2) // 2, (y1 + y2) // 2

            # ── Speed ──
            kmh, mph = get_speed(tid, frame_n, cx, cy) if tid >= 0 else (None, None)
            is_stationary = (kmh is not None and kmh < 2.0)

            # ── Licence plate (run every 15 frames per tracked vehicle) ──
            plate_text = plates_saved.get(tid)
            if (tid >= 0
                    and cls_id in [2, 5, 7]           # car, bus, truck
                    and frame_n % 15 == 0
                    and tid not in plates_saved):

                pt, pc = try_read_plate(result.orig_img, x1, y1, x2, y2)
                if pt:
                    # Save a high-quality screenshot of the full vehicle crop
                    safe_name  = pt.replace(' ', '_')
                    crop_path  = f'plates/track{tid}_{safe_name}_f{frame_n}.jpg'
                    vehicle_crop = result.orig_img[
                        max(0, y1 - 10):min(VH, y2 + 10),
                        max(0, x1 - 10):min(VW, x2 + 10)
                    ]
                    cv2.imwrite(crop_path, vehicle_crop)
                    plates_saved[tid] = pt
                    plate_text = pt

                    plate_rows.append({
                        'frame':      frame_n,
                        'track_id':   tid,
                        'class':      cls_name,
                        'plate':      pt,
                        'plate_conf': round(pc, 2),
                        'speed_kmh':  kmh,
                        'speed_mph':  mph,
                        'status':     'STATIONARY' if is_stationary else 'MOVING',
                        'screenshot': crop_path,
                    })
                    print(f"  PLATE: {pt}  |  Track#{tid}  |  {cls_name}"
                          f"  |  {kmh or '?'} km/h  |  {mph or '?'} mph")

            # ── Draw bounding box ──
            thickness = 3 if is_stationary else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # ── Build overlay label ──
            label_parts = []
            if tid >= 0:
                label_parts.append(f"{cls_name} #{tid}")
            else:
                label_parts.append(cls_name)
            label_parts.append(f"{conf:.0%}")

            if kmh is not None:
                if is_stationary:
                    label_parts.append("STATIONARY")
                else:
                    label_parts.append(f"{kmh:.0f} km/h | {mph:.0f} mph")

            if plate_text:
                label_parts.append(f"[{plate_text}]")

            label = "  ".join(label_parts)

            # ── Draw label background + text ──
            font, fscale, fthick = cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
            (tw, th), _ = cv2.getTextSize(label, font, fscale, fthick)
            lx, ly = x1, max(y1 - 4, th + 6)
            cv2.rectangle(frame, (lx, ly - th - 4), (lx + tw + 6, ly + 2), color, -1)
            cv2.putText(frame, label, (lx + 3, ly - 1),
                        font, fscale, (255, 255, 255), fthick, cv2.LINE_AA)

            # ── Mark stationary vehicles with extra indicator ──
            if is_stationary:
                cv2.putText(frame, "STOPPED", (x1, y2 + 18),
                            font, 0.5, (0, 0, 255), 2, cv2.LINE_AA)

            log_rows.append({
                'frame':      frame_n,
                'track_id':   tid,
                'class':      cls_name,
                'confidence': round(conf, 2),
                'speed_kmh':  kmh,
                'speed_mph':  mph,
                'plate':      plates_saved.get(tid, ''),
                'status':     'STATIONARY' if is_stationary else 'MOVING',
            })

    out_video.write(frame)

    if frame_n % 100 == 0:
        moving    = sum(1 for r in log_rows if r['frame'] == frame_n and r['status'] == 'MOVING')
        stopped   = sum(1 for r in log_rows if r['frame'] == frame_n and r['status'] == 'STATIONARY')
        print(f"Frame {frame_n:>5}/{TOTAL}  |  Moving: {moving}  |  Stopped: {stopped}"
              f"  |  Plates: {len(plates_saved)}")

out_video.release()

print()
print("=" * 55)
print(f"DONE  |  {frame_n} frames processed")
print(f"      |  {len(plates_saved)} licence plates captured")
print(f"      |  {len(log_rows)} total detections logged")
print("=" * 55)


# ─────────────────────────────────────────────
# CELL 6 — Save summaries and download everything
# ─────────────────────────────────────────────

# Detection log (every vehicle detected in every frame)
df_log = pd.DataFrame(log_rows)
df_log.to_csv('detection_log.csv', index=False)
print(f"Saved detection_log.csv  ({len(df_log)} rows)")

# Plate log (one row per confirmed plate read)
if plate_rows:
    df_plates = pd.DataFrame(plate_rows)
    df_plates.to_csv('plate_log.csv', index=False)
    print(f"\nPlate summary:")
    print(df_plates[['track_id', 'class', 'plate', 'speed_kmh', 'speed_mph', 'status']].to_string())
else:
    print("\nNo plates read — try with higher resolution video or closer camera angle.")
    print("Tip: plates are readable when at least 80x20 pixels in the frame.")

# Zip all plate screenshots
plate_files = glob.glob('plates/*.jpg')
if plate_files:
    with zipfile.ZipFile('plate_screenshots.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in plate_files:
            zf.write(f, os.path.basename(f))
    print(f"\nZipped {len(plate_files)} plate screenshots → plate_screenshots.zip")

# ── Download files to your computer ──
print("\nDownloading files...")
colab_files.download('output/traffic_detected.mp4')
colab_files.download('detection_log.csv')
if plate_files:
    colab_files.download('plate_screenshots.zip')
if plate_rows:
    colab_files.download('plate_log.csv')

print("\nAll done! Check your Downloads folder.")
