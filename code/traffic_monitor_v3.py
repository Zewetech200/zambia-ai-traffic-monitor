# =============================================================
# AI TRAFFIC MONITORING SYSTEM — Zambia Prototype v3
# UPGRADES: Zambian speed zones · Kalman smoothing · 
#           Auto environment detection · Color-coded speed · 
#           Moving vs parked differentiation · HUD overlay
# =============================================================


# ─────────────────────────────────────────────
# CELL 1 — Install packages
# ─────────────────────────────────────────────
!pip install ultralytics easyocr lapx -q
print("Packages ready.")


# ─────────────────────────────────────────────
# CELL 2 — Upload your traffic video
# ─────────────────────────────────────────────
from google.colab import files
print("Upload your traffic video (MP4)...")
uploaded   = files.upload()
video_path = list(uploaded.keys())[0]
print(f"Uploaded: {video_path}")


# ─────────────────────────────────────────────
# CELL 3 — Zambian road speed standards + color rules
# ─────────────────────────────────────────────

# ── Official Zambian speed limits (Road Traffic Act + RDA standards) ──
ZAMBIA_ZONES = {
    'highway':     {'limit': 100, 'label': 'Highway / Open Road (100 km/h)'},
    'peri_urban':  {'limit':  70, 'label': 'Peri-urban / Outer Road (70 km/h)'},
    'urban':       {'limit':  50, 'label': 'Urban / Built-up Area (50 km/h)'},
    'residential': {'limit':  50, 'label': 'Residential Area (50 km/h)'},
    'junction':    {'limit':  50, 'label': 'T-Junction / Intersection (50 km/h)'},
    'roundabout':  {'limit':  30, 'label': 'Roundabout (30 km/h)'},
    'school':      {'limit':  25, 'label': 'School / Hospital Zone (25 km/h)'},
}

def get_color_and_status(speed_kmh, zone_limit):
    """
    Returns (BGR color, status label) based on speed vs Zambian zone limit.

    BLUE   (255, 80,  0)  → PARKED    : speed < 2 km/h
    GREEN  (0,  200, 50)  → NORMAL    : speed within zone limit
    ORANGE (0,  140, 255) → CAUTION   : up to 25% over limit
    RED    (0,   0,  220) → SPEEDING  : more than 25% over limit
    """
    if speed_kmh is None:
        return (180, 180, 180), 'DETECTING'   # grey while calibrating
    if speed_kmh < 2.0:
        return (255, 80, 0),   'PARKED'
    if speed_kmh <= zone_limit:
        return (0, 200, 50),   'NORMAL'
    if speed_kmh <= zone_limit * 1.25:
        return (0, 140, 255),  'CAUTION'
    return (0, 0, 220),        'SPEEDING !'

print("Zambian speed zones loaded:")
for k, v in ZAMBIA_ZONES.items():
    print(f"  {k:<14} {v['label']}")


# ─────────────────────────────────────────────
# CELL 4 — Kalman filter + Environment learner
# ─────────────────────────────────────────────
import cv2
import numpy as np

class SpeedKalman:
    """
    Per-vehicle Kalman filter that smooths out noisy frame-to-frame
    speed estimates.  State = [speed, acceleration].
    """
    def __init__(self, initial_speed=0.0):
        self.kf = cv2.KalmanFilter(2, 1)
        self.kf.measurementMatrix  = np.array([[1, 0]], np.float32)
        self.kf.transitionMatrix   = np.array([[1, 0.08], [0, 1]], np.float32)
        self.kf.processNoiseCov    = np.eye(2, dtype=np.float32) * 0.04
        self.kf.measurementNoiseCov = np.array([[10]], np.float32)
        self.kf.errorCovPost       = np.eye(2, dtype=np.float32) * 10
        self.kf.statePost          = np.array([[initial_speed], [0]], np.float32)
        self.ready = True

    def update(self, raw_kmh):
        meas = np.array([[np.float32(raw_kmh)]])
        self.kf.correct(meas)
        pred = self.kf.predict()
        return float(max(0.0, pred[0]))


class EnvironmentLearner:
    """
    Watches vehicle speeds and counts every frame.
    Every 150 frames it re-classifies the road type automatically.
    The more vehicles it sees, the smarter its classification gets.

    Manual override: set env.lock('highway') to force a zone.
    """
    def __init__(self):
        self.speed_pool  = []   # rolling list of all moving speeds
        self.count_pool  = []   # vehicles per frame
        self.zone_key    = 'urban'
        self.zone_limit  = 50
        self.frames      = 0
        self._locked     = False

    def lock(self, zone_key):
        """Force a specific zone — disables auto-detection."""
        assert zone_key in ZAMBIA_ZONES, f"Unknown zone: {zone_key}"
        self.zone_key   = zone_key
        self.zone_limit = ZAMBIA_ZONES[zone_key]['limit']
        self._locked    = True
        print(f"Zone locked: {ZAMBIA_ZONES[zone_key]['label']}")

    def observe(self, moving_speeds, vehicle_count):
        self.speed_pool.extend([s for s in moving_speeds if 2 < s < 200])
        self.count_pool.append(vehicle_count)
        self.speed_pool = self.speed_pool[-600:]
        self.count_pool = self.count_pool[-150:]
        self.frames    += 1
        if not self._locked and self.frames % 150 == 0 and len(self.speed_pool) >= 20:
            self._classify()

    def _classify(self):
        p85     = float(np.percentile(self.speed_pool, 85))
        median  = float(np.median(self.speed_pool))
        avg_n   = float(np.mean(self.count_pool)) if self.count_pool else 5

        if   p85    > 92:  self.zone_key, self.zone_limit = 'highway',     100
        elif p85    > 65:  self.zone_key, self.zone_limit = 'peri_urban',   70
        elif median < 18 and avg_n > 8:
                           self.zone_key, self.zone_limit = 'junction',     50
        elif median < 22:  self.zone_key, self.zone_limit = 'roundabout',   30
        elif avg_n  > 18:  self.zone_key, self.zone_limit = 'urban',        50
        else:              self.zone_key, self.zone_limit = 'urban',        50

        lbl = ZAMBIA_ZONES[self.zone_key]['label']
        print(f"  [AutoZone] Detected: {lbl}  (p85={p85:.0f} km/h, median={median:.0f}, avg_vehicles={avg_n:.1f})")

    @property
    def label(self):
        return ZAMBIA_ZONES[self.zone_key]['label']

    @property
    def limit(self):
        return self.zone_limit


# Initialise the learner here so Cell 6 can reference it
env = EnvironmentLearner()

# ── OPTIONAL: manually set zone ──────────────────────────────────────────────
# If you already know what road you are filming, uncomment ONE line below.
# This overrides auto-detection and is more accurate for speed colour coding.
#
# env.lock('highway')      # Great North Road, Great East Road
# env.lock('urban')        # Cairo Road, Lusaka CBD
# env.lock('residential')  # Side streets, compounds
# env.lock('junction')     # T-junction or traffic light
# env.lock('roundabout')   # Any roundabout
# env.lock('school')       # Near a school or hospital
# env.lock('peri_urban')   # Outskirts of town
# ─────────────────────────────────────────────────────────────────────────────

print("Kalman filter and Environment learner ready.")
print(f"Starting zone: {env.label}  (auto-detect is {'OFF' if env._locked else 'ON'})")


# ─────────────────────────────────────────────
# CELL 5 — Load vehicle + OCR models
# ─────────────────────────────────────────────
!pip install ultralytics easyocr lapx -q
from ultralytics import YOLO
import easyocr

VEHICLE_CLASSES = {
    1: 'bicycle',
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    6: 'train',
    7: 'truck',
}
CLASS_IDS = list(VEHICLE_CLASSES.keys())

# Average real-world widths used for pixels-per-metre calibration
REAL_WIDTHS_M = {2: 2.0, 5: 2.5, 7: 2.6, 3: 0.9, 1: 0.6, 6: 3.0}

print("Loading YOLOv8 vehicle model...")
vehicle_model = YOLO('yolov8n.pt')
print("Vehicle model ready.")

print("Loading OCR (first run ~60 sec)...")
ocr = easyocr.Reader(['en'], gpu=False, verbose=False)
print("OCR ready.")


# ─────────────────────────────────────────────
# CELL 6 — Run full detection pipeline
# ─────────────────────────────────────────────
import os, zipfile, glob
import pandas as pd
from google.colab import files as colab_files


os.makedirs('plates', exist_ok=True)
os.makedirs('output', exist_ok=True)

# ── Video info ──
cap   = cv2.VideoCapture(video_path)
FPS   = cap.get(cv2.CAP_PROP_FPS) or 25.0
VW    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
VH    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
TOTAL = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()
print(f"Video: {VW}x{VH}  {FPS:.1f}fps  {TOTAL} frames  ({TOTAL/FPS:.0f}s)")

out_video = cv2.VideoWriter(
    'output/traffic_v3.mp4',
    cv2.VideoWriter_fourcc(*'mp4v'),
    FPS, (VW, VH)
)

# ── State ──
track_history  = {}
kalman_filters = {}
ppm_samples    = {}
ppm            = None
plates_saved   = {}
log_rows       = []
plate_rows     = []
frame_n        = 0

CAR_WIDTH_METERS = 2.0

def update_ppm(boxes_xyxy, classes_list):
    global ppm
    for bx, cl in zip(boxes_xyxy, classes_list):
        cid   = int(cl)
        w_px  = float(bx[2] - bx[0])
        h_px  = float(bx[3] - bx[1])
        if h_px == 0:
            continue
        aspect = w_px / h_px
        real_w = REAL_WIDTHS_M.get(cid, 2.0)
        if w_px > 35 and 0.7 < aspect < 4.0:
            if cid not in ppm_samples:
                ppm_samples[cid] = []
            ppm_samples[cid].append(w_px / real_w)
    all_samples = []
    for lst in ppm_samples.values():
        all_samples.extend(lst[-40:])
    if len(all_samples) >= 5:
        ppm = float(np.median(all_samples))


def compute_speed(tid, fn, cx, cy):
    if ppm is None or ppm < 1:
        return None, None
    hist = track_history.setdefault(tid, [])
    hist.append((fn, cx, cy))
    if len(hist) < 4:
        return None, None
    look   = min(8, len(hist) - 1)
    of, ox, oy = hist[-look - 1]
    nf, nx, ny  = hist[-1]
    fd = nf - of
    if fd == 0:
        return 0.0, 0.0
    px_dist  = np.hypot(nx - ox, ny - oy)
    raw_kmh  = (px_dist / ppm) / (fd / FPS) * 3.6
    if tid not in kalman_filters:
        kalman_filters[tid] = SpeedKalman(initial_speed=raw_kmh)
    smooth_kmh = kalman_filters[tid].update(raw_kmh)
    return round(smooth_kmh, 1), round(smooth_kmh * 0.621371, 1)


def try_read_plate(frame, x1, y1, x2, y2):
    pad = 6
    rx1 = max(0, x1-pad);  ry1 = max(0, y1-pad)
    rx2 = min(VW, x2+pad); ry2 = min(VH, y2+pad)
    crop = frame[ry1:ry2, rx1:rx2]
    if crop.size < 200:
        return None, 0.0
    h    = crop.shape[0]
    zone = crop[int(h * 0.55):, :]
    if zone.size < 100:
        return None, 0.0
    zone = cv2.resize(zone, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)
    _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results = ocr.readtext(thr, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ')
    best_text, best_conf = None, 0.0
    for (_, text, conf) in results:
        clean = ''.join(c for c in text.upper() if c.isalnum())
        if 4 <= len(clean) <= 10 and conf > best_conf:
            best_text, best_conf = clean, conf
    return best_text, best_conf


def draw_hud(frame, zone_lbl, zone_limit, n_total, n_parked, n_speeding):
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (430, 135), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    F = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, f"ZONE: {zone_lbl}",                                    (16, 35), F, 0.58, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Limit: {zone_limit} km/h  ({int(zone_limit*0.621)} mph)", (16, 56), F, 0.46, (200,200,200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Vehicles: {n_total}   Parked: {n_parked}   Speeding: {n_speeding}", (16, 76), F, 0.46, (160,230,160), 1, cv2.LINE_AA)
    legend = [("PARKED",(255,80,0)), ("NORMAL",(0,200,50)), ("CAUTION",(0,140,255)), ("SPEEDING",(0,0,220))]
    for i, (lbl, col) in enumerate(legend):
        x = 16 + i * 104
        cv2.rectangle(frame, (x, 92), (x+13, 107), col, -1)
        cv2.putText(frame, lbl, (x+16, 106), F, 0.35, (220,220,220), 1, cv2.LINE_AA)


# ── Main loop ──
print("Starting detection...\n" + "─"*60)

for result in vehicle_model.track(
    source=video_path,
    stream=True,
    conf=0.35,
    classes=CLASS_IDS,
    persist=True,
    tracker="bytetrack.yaml"
):
    frame   = result.orig_img.copy()
    frame_n += 1

    n_parked     = 0
    n_speeding   = 0
    frame_speeds = []

    if result.boxes is not None and len(result.boxes):
        boxes   = result.boxes.xyxy
        classes = result.boxes.cls
        confs   = result.boxes.conf
        ids     = result.boxes.id

        update_ppm(boxes, classes)

        for i in range(len(boxes)):
            x1, y1, x2, y2 = [int(v) for v in boxes[i]]
            cls_id   = int(classes[i])
            conf     = float(confs[i])
            cls_name = VEHICLE_CLASSES.get(cls_id, 'vehicle')
            tid      = int(ids[i]) if ids is not None else -1
            cx, cy   = (x1+x2)//2, (y1+y2)//2

            kmh, mph = compute_speed(tid, frame_n, cx, cy) if tid >= 0 else (None, None)
            if kmh is not None and kmh > 2:
                frame_speeds.append(kmh)

            zone_limit        = env.limit
            color, status     = get_color_and_status(kmh, zone_limit)

            if status == 'PARKED':    n_parked   += 1
            if status == 'SPEEDING !': n_speeding += 1

            plate_text = plates_saved.get(tid)
            if tid >= 0 and cls_id in [2,5,7] and frame_n % 15 == 0 and tid not in plates_saved:
                pt, pc = try_read_plate(result.orig_img, x1, y1, x2, y2)
                if pt:
                    crop_path = f'plates/{tid}_{pt}_f{frame_n}.jpg'
                    crop = result.orig_img[
                        max(0,y1-10):min(VH,y2+10),
                        max(0,x1-10):min(VW,x2+10)
                    ]
                    cv2.imwrite(crop_path, crop)
                    plates_saved[tid] = pt
                    plate_text = pt
                    plate_rows.append({
                        'frame': frame_n, 'track_id': tid, 'class': cls_name,
                        'plate': pt, 'plate_conf': round(pc, 2),
                        'speed_kmh': kmh, 'speed_mph': mph,
                        'status': status, 'zone': env.label,
                        'screenshot': crop_path,
                    })
                    print(f"  PLATE: {pt}  Track#{tid}  {cls_name}  "
                          f"{kmh}km/h / {mph}mph  [{status}]")

            thickness = 3 if status in ('SPEEDING !', 'PARKED') else 2
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, thickness)

            label_parts = [f"{cls_name}#{tid}" if tid >= 0 else cls_name]
            label_parts.append(f"{kmh:.0f}km/h | {mph:.0f}mph" if kmh is not None else "calibrating...")
            label_parts.append(status)
            if plate_text:
                label_parts.append(f"[{plate_text}]")
            label = "  ".join(label_parts)

            FONT = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(label, FONT, 0.42, 1)
            ly = max(y1 - 4, th + 6)
            cv2.rectangle(frame, (x1, ly-th-4), (x1+tw+6, ly+2), color, -1)
            cv2.putText(frame, label, (x1+3, ly-1), FONT, 0.42, (255,255,255), 1, cv2.LINE_AA)

            log_rows.append({
                'frame': frame_n, 'track_id': tid, 'class': cls_name,
                'confidence': round(conf, 2),
                'speed_kmh': kmh, 'speed_mph': mph,
                'status': status, 'zone': env.label,
                'plate': plates_saved.get(tid, ''),
            })

    n_total = len(result.boxes) if result.boxes is not None else 0
    env.observe(frame_speeds, n_total)
    draw_hud(frame, env.label, env.limit, n_total, n_parked, n_speeding)
    out_video.write(frame)

    if frame_n % 100 == 0:
        ppm_display = f'{ppm:.1f}' if ppm else 'calibrating'
        print(f"Frame {frame_n:>5}/{TOTAL}  |  Zone: {env.label}"
              f"  |  ppm: {ppm_display}"
              f"  |  Plates: {len(plates_saved)}")

out_video.release()
print(f"\n{'='*60}")
print(f"DONE  |  {frame_n} frames  |  {len(plates_saved)} plates  |  {len(log_rows)} detections")
print(f"{'='*60}")


# ─────────────────────────────────────────────
# CELL 7 — Save logs and download everything
# ─────────────────────────────────────────────
# Detection log
pd.DataFrame(log_rows).to_csv('detection_log.csv', index=False)
print("Saved: detection_log.csv")

# Plate log
if plate_rows:
    df_p = pd.DataFrame(plate_rows)
    df_p.to_csv('plate_log.csv', index=False)
    print(f"\nPlate summary ({len(plate_rows)} plates read):")
    print(df_p[['track_id','class','plate','speed_kmh','speed_mph','status','zone']].to_string())

# Zip plate screenshots
plate_files = glob.glob('plates/*.jpg')
with zipfile.ZipFile('plate_screenshots.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in plate_files:
        zf.write(f, os.path.basename(f))
print(f"\nZipped {len(plate_files)} plate screenshots.")

# Download
print("\nDownloading files to your computer...")
colab_files.download('output/traffic_v3.mp4')
colab_files.download('detection_log.csv')
colab_files.download('plate_screenshots.zip')
if plate_rows:
    colab_files.download('plate_log.csv')
print("Done. Check your Downloads folder.")
