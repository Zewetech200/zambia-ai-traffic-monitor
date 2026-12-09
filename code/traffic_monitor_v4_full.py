# ================================================================
# AI TRAFFIC MONITORING SYSTEM — Zambia Prototype v4 (Full Code)
# ================================================================
# CELL 1 → CELL 7  |  Paste each section into its own Colab cell
# No plate capture · Audio preserved · HUD bottom center
# ================================================================


# ────────────────────────────────────────────────────────────────
# CELL 1 — Install packages + base imports
# Run this first every session before anything else
# ────────────────────────────────────────────────────────────────
!pip install ultralytics lapx -q

import cv2
import numpy as np
import os
import subprocess
import pandas as pd
from google.colab import files as colab_files

print("Packages and imports ready.")


# ────────────────────────────────────────────────────────────────
# CELL 2 — Upload your traffic video
# ────────────────────────────────────────────────────────────────
print("Upload your traffic video (MP4)...")
uploaded   = colab_files.upload()
video_path = list(uploaded.keys())[0]
print(f"Uploaded: {video_path}")


# ────────────────────────────────────────────────────────────────
# CELL 3 — Zambian road speed zones + colour rules
# ────────────────────────────────────────────────────────────────

# Official Zambian speed limits — Road Traffic Act + RDA standards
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
    Returns (BGR colour, status label) based on speed vs zone limit.

    BLUE   (255,  80,   0) → PARKED    speed < 2 km/h
    GREEN  (  0, 200,  50) → NORMAL    within zone limit
    ORANGE (  0, 140, 255) → CAUTION   up to 25% over limit
    RED    (  0,   0, 220) → SPEEDING  more than 25% over limit
    GREY   (180, 180, 180) → DETECTING still calibrating
    """
    if speed_kmh is None:
        return (180, 180, 180), 'DETECTING'
    if speed_kmh < 2.0:
        return (255, 80, 0),   'PARKED'
    if speed_kmh <= zone_limit:
        return (0, 200, 50),   'NORMAL'
    if speed_kmh <= zone_limit * 1.25:
        return (0, 140, 255),  'CAUTION'
    return (0, 0, 220),        'SPEEDING !'

print("Zambian speed zones loaded:")
for k, v in ZAMBIA_ZONES.items():
    print(f"  {k:<14}  {v['label']}")


# ────────────────────────────────────────────────────────────────
# CELL 4 — Kalman filter + Environment learner
# ────────────────────────────────────────────────────────────────

class SpeedKalman:
    """
    One Kalman filter per tracked vehicle.
    Smooths out noisy frame-to-frame speed estimates.
    State = [speed, acceleration].
    """
    def __init__(self, initial_speed=0.0):
        self.kf = cv2.KalmanFilter(2, 1)
        self.kf.measurementMatrix   = np.array([[1, 0]], np.float32)
        self.kf.transitionMatrix    = np.array([[1, 0.08], [0, 1]], np.float32)
        self.kf.processNoiseCov     = np.eye(2, dtype=np.float32) * 0.04
        self.kf.measurementNoiseCov = np.array([[10]], np.float32)
        self.kf.errorCovPost        = np.eye(2, dtype=np.float32) * 10
        self.kf.statePost           = np.array([[initial_speed], [0]], np.float32)

    def update(self, raw_kmh):
        self.kf.correct(np.array([[np.float32(raw_kmh)]]))
        pred = self.kf.predict()
        return float(max(0.0, pred[0]))


class EnvironmentLearner:
    """
    Watches vehicle speeds and counts every frame.
    Re-classifies road type every 150 frames automatically.

    To manually force a zone:  env.lock('highway')
    Available zones: highway, peri_urban, urban,
                     residential, junction, roundabout, school
    """
    def __init__(self):
        self.speed_pool = []
        self.count_pool = []
        self.zone_key   = 'urban'
        self.zone_limit = 50
        self.frames     = 0
        self._locked    = False

    def lock(self, zone_key):
        """Manually force a zone — disables auto-detection."""
        if zone_key not in ZAMBIA_ZONES:
            print(f"Unknown zone. Choose from: {list(ZAMBIA_ZONES.keys())}")
            return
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
        p85    = float(np.percentile(self.speed_pool, 85))
        median = float(np.median(self.speed_pool))
        avg_n  = float(np.mean(self.count_pool)) if self.count_pool else 5

        if   p85    > 92: self.zone_key, self.zone_limit = 'highway',    100
        elif p85    > 65: self.zone_key, self.zone_limit = 'peri_urban',  70
        elif median < 18 and avg_n > 8:
                          self.zone_key, self.zone_limit = 'junction',    50
        elif median < 22: self.zone_key, self.zone_limit = 'roundabout',  30
        elif avg_n  > 18: self.zone_key, self.zone_limit = 'urban',       50
        else:             self.zone_key, self.zone_limit = 'urban',       50

        print(f"  [AutoZone] → {ZAMBIA_ZONES[self.zone_key]['label']}"
              f"  (p85={p85:.0f} km/h  median={median:.0f}  avg_n={avg_n:.1f})")

    @property
    def label(self):
        return ZAMBIA_ZONES[self.zone_key]['label']

    @property
    def limit(self):
        return self.zone_limit


# Initialise environment learner
env = EnvironmentLearner()

# ── OPTIONAL: manually set zone — uncomment ONE line ──────────────────
# env.lock('highway')      # Great North Road, Great East Road etc.
# env.lock('urban')        # Cairo Road, Lusaka CBD, town centre
# env.lock('residential')  # Side streets, compounds, townships
# env.lock('junction')     # T-junction or traffic light intersection
# env.lock('roundabout')   # Any roundabout
# env.lock('school')       # Near a school or hospital
# env.lock('peri_urban')   # Outskirts / edge of town
# ──────────────────────────────────────────────────────────────────────

print("SpeedKalman and EnvironmentLearner ready.")
print(f"Current zone: {env.label}")
print(f"Auto-detect: {'OFF (manually locked)' if env._locked else 'ON'}")


# ────────────────────────────────────────────────────────────────
# CELL 5 — Load YOLO vehicle detection model
# ────────────────────────────────────────────────────────────────
from ultralytics import YOLO

# All land vehicle classes in the COCO dataset
VEHICLE_CLASSES = {
    1: 'bicycle',
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    6: 'train',
    7: 'truck',
}
CLASS_IDS = list(VEHICLE_CLASSES.keys())

# Real-world widths in metres — used for pixels-per-metre calibration
REAL_WIDTHS_M = {
    1: 0.6,   # bicycle
    2: 2.0,   # car
    3: 0.9,   # motorcycle
    5: 2.5,   # bus
    6: 3.0,   # train
    7: 2.6,   # truck
}

print("Loading YOLOv8 nano model (~6MB download)...")
vehicle_model = YOLO('yolov8n.pt')
print("Vehicle model ready.")
print(f"Detecting: {list(VEHICLE_CLASSES.values())}")


# ────────────────────────────────────────────────────────────────
# CELL 6 — Main detection pipeline
# ────────────────────────────────────────────────────────────────
os.makedirs('output', exist_ok=True)

# ── Video properties ──
cap   = cv2.VideoCapture(video_path)
FPS   = cap.get(cv2.CAP_PROP_FPS) or 25.0
VW    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
VH    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
TOTAL = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()
print(f"Video: {VW}x{VH}  |  {FPS:.1f} fps  |  {TOTAL} frames  |  {TOTAL/FPS:.0f}s")

# ── Output video writer ──
out_video = cv2.VideoWriter(
    'output/traffic_detected.mp4',
    cv2.VideoWriter_fourcc(*'mp4v'),
    FPS, (VW, VH)
)

# ── Per-session state ──
track_history  = {}   # tid → list of (frame_n, cx, cy)
kalman_filters = {}   # tid → SpeedKalman instance
ppm_samples    = {}   # cls_id → list of (pixel_width / real_width) values
ppm            = None # pixels per metre — auto-calibrated
log_rows       = []   # one row per detection per frame
frame_n        = 0


# ────────────────────────────
# Helper — calibrate scale
# ────────────────────────────
def update_ppm(boxes_xyxy, classes_list):
    """
    Samples pixel widths of detected vehicles and divides by their known
    real-world width to build a pixels-per-metre estimate.
    Uses median of last 40 samples per class for robustness.
    """
    global ppm
    for bx, cl in zip(boxes_xyxy, classes_list):
        cid    = int(cl)
        w_px   = float(bx[2] - bx[0])
        h_px   = float(bx[3] - bx[1])
        if h_px == 0:
            continue
        aspect = w_px / h_px
        real_w = REAL_WIDTHS_M.get(cid, 2.0)
        # Accept only plausible side / front-on detections
        if w_px > 35 and 0.7 < aspect < 4.0:
            ppm_samples.setdefault(cid, []).append(w_px / real_w)
    all_s = [v for lst in ppm_samples.values() for v in lst[-40:]]
    if len(all_s) >= 5:
        ppm = float(np.median(all_s))


# ────────────────────────────
# Helper — compute speed
# ────────────────────────────
def compute_speed(tid, fn, cx, cy):
    """
    Estimates vehicle speed from pixel displacement across frames,
    then smooths it through a per-vehicle Kalman filter.
    Returns (km/h, mph) or (None, None) while calibrating.
    """
    if ppm is None or ppm < 1:
        return None, None

    hist = track_history.setdefault(tid, [])
    hist.append((fn, cx, cy))

    if len(hist) < 4:
        return None, None

    look       = min(8, len(hist) - 1)
    of, ox, oy = hist[-look - 1]
    nf, nx, ny = hist[-1]
    fd         = nf - of

    if fd == 0:
        return 0.0, 0.0

    px_dist  = np.hypot(nx - ox, ny - oy)
    raw_kmh  = (px_dist / ppm) / (fd / FPS) * 3.6

    if tid not in kalman_filters:
        kalman_filters[tid] = SpeedKalman(initial_speed=raw_kmh)

    smooth_kmh = kalman_filters[tid].update(raw_kmh)
    return round(smooth_kmh, 1), round(smooth_kmh * 0.621371, 1)


# ────────────────────────────
# Helper — draw HUD
# ────────────────────────────
def draw_hud(frame, zone_lbl, zone_limit, n_total, n_parked, n_speeding):
    """
    Semi-transparent info panel positioned at bottom centre of frame.
    Shows zone, speed limit, live counts, and colour legend.
    """
    fh, fw = frame.shape[:2]
    box_w  = min(500, fw - 20)
    box_h  = 128
    bx     = (fw - box_w) // 2   # centre horizontally
    by     = fh - box_h - 10     # 10 px from bottom edge

    # Semi-transparent dark background
    overlay = frame.copy()
    cv2.rectangle(overlay, (bx, by), (bx + box_w, by + box_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    F = cv2.FONT_HERSHEY_SIMPLEX

    # Zone name
    cv2.putText(frame, f"ZONE: {zone_lbl}",
                (bx + 10, by + 26), F, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

    # Speed limit (km/h and mph)
    cv2.putText(frame, f"Limit: {zone_limit} km/h  ({int(zone_limit * 0.621)} mph)",
                (bx + 10, by + 48), F, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    # Live vehicle counts
    cv2.putText(frame, f"Vehicles: {n_total}   Parked: {n_parked}   Speeding: {n_speeding}",
                (bx + 10, by + 68), F, 0.45, (160, 230, 160), 1, cv2.LINE_AA)

    # Colour legend
    legend      = [
        ("PARKED",   (255, 80,   0)),
        ("NORMAL",   (  0, 200,  50)),
        ("CAUTION",  (  0, 140, 255)),
        ("SPEEDING", (  0,   0, 220)),
    ]
    legend_step = (box_w - 20) // 4
    for i, (lbl, col) in enumerate(legend):
        lx = bx + 10 + i * legend_step
        cv2.rectangle(frame, (lx, by + 84), (lx + 13, by + 99), col, -1)
        cv2.putText(frame, lbl, (lx + 16, by + 98),
                    F, 0.34, (220, 220, 220), 1, cv2.LINE_AA)


# ── Main processing loop ──────────────────────────────────────────
print("Starting detection...\n" + "─" * 62)

for result in vehicle_model.track(
    source=video_path,
    stream=True,
    conf=0.35,
    classes=CLASS_IDS,
    persist=True,
    tracker="bytetrack.yaml"
):
    frame    = result.orig_img.copy()
    frame_n += 1

    n_parked     = 0
    n_speeding   = 0
    frame_speeds = []

    if result.boxes is not None and len(result.boxes):
        boxes   = result.boxes.xyxy
        classes = result.boxes.cls
        confs   = result.boxes.conf
        ids     = result.boxes.id

        # Continuously refine pixels-per-metre estimate
        update_ppm(boxes, classes)

        for i in range(len(boxes)):
            x1, y1, x2, y2 = [int(v) for v in boxes[i]]
            cls_id   = int(classes[i])
            conf     = float(confs[i])
            cls_name = VEHICLE_CLASSES.get(cls_id, 'vehicle')
            tid      = int(ids[i]) if ids is not None else -1
            cx, cy   = (x1 + x2) // 2, (y1 + y2) // 2

            # Speed
            kmh, mph = compute_speed(tid, frame_n, cx, cy) if tid >= 0 else (None, None)
            if kmh is not None and kmh > 2:
                frame_speeds.append(kmh)

            # Colour and status based on current zone
            color, status = get_color_and_status(kmh, env.limit)

            if status == 'PARKED':     n_parked   += 1
            if status == 'SPEEDING !': n_speeding += 1

            # ── Bounding box ──
            thickness = 3 if status in ('SPEEDING !', 'PARKED') else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # ── Label ──
            name_part  = f"{cls_name}#{tid}" if tid >= 0 else cls_name
            speed_part = (f"{kmh:.0f} km/h  |  {mph:.0f} mph"
                          if kmh is not None else "calibrating...")
            label      = f"{name_part}   {speed_part}   {status}"

            FONT = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(label, FONT, 0.42, 1)
            ly = max(y1 - 4, th + 6)
            cv2.rectangle(frame, (x1, ly - th - 4), (x1 + tw + 6, ly + 2), color, -1)
            cv2.putText(frame, label, (x1 + 3, ly - 1),
                        FONT, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

            log_rows.append({
                'frame':      frame_n,
                'track_id':   tid,
                'class':      cls_name,
                'confidence': round(conf, 2),
                'speed_kmh':  kmh,
                'speed_mph':  mph,
                'status':     status,
                'zone':       env.label,
            })

    # Update environment learner with this frame's data
    n_total = len(result.boxes) if result.boxes is not None else 0
    env.observe(frame_speeds, n_total)

    # Draw HUD at bottom centre
    draw_hud(frame, env.label, env.limit, n_total, n_parked, n_speeding)

    out_video.write(frame)

    if frame_n % 100 == 0:
        ppm_str = f'{ppm:.1f}' if ppm else 'calibrating'
        print(f"Frame {frame_n:>5}/{TOTAL}"
              f"  |  Zone: {env.label}"
              f"  |  ppm: {ppm_str}"
              f"  |  Speeding: {n_speeding}")

out_video.release()
print(f"\n{'='*62}")
print(f"DONE  |  {frame_n} frames processed  |  {len(log_rows)} detections logged")
print(f"{'='*62}")


# ────────────────────────────────────────────────────────────────
# CELL 7 — Merge original audio + save logs + download
# ────────────────────────────────────────────────────────────────

# ── Merge original audio into output video using ffmpeg ──
# ffmpeg is pre-installed in Colab.
# It copies the audio track from your original video into the
# processed output. If the original had no audio, it skips silently.
audio_output = 'output/traffic_final.mp4'

ff = subprocess.run([
    'ffmpeg', '-y',
    '-i', 'output/traffic_detected.mp4',   # processed video (no audio)
    '-i', video_path,                       # original video (audio source)
    '-c:v', 'copy',                         # copy video — no re-encoding
    '-c:a', 'aac',                          # encode audio as AAC
    '-map', '0:v:0',                        # take video from processed file
    '-map', '1:a:0',                        # take audio from original file
    '-shortest',                            # match length of shorter stream
    audio_output
], capture_output=True, text=True)

if ff.returncode == 0:
    final_video = audio_output
    print("Audio merged successfully — output video has sound.")
else:
    final_video = 'output/traffic_detected.mp4'
    print("Note: original video had no audio track — output is video only.")
    print("This is normal for dashcam, CCTV, and screen-recorded footage.")

# ── Save detection log ──
df = pd.DataFrame(log_rows)
df.to_csv('detection_log.csv', index=False)
print(f"Saved detection_log.csv  ({len(df)} rows)")

# ── Quick summary ──
if len(df) > 0:
    print("\nDetection summary:")
    print(df.groupby(['class','status'])['track_id'].count().rename('count').to_string())

# ── Download to your computer ──
print("\nDownloading files...")
colab_files.download(final_video)
colab_files.download('detection_log.csv')
print("Done. Check your Downloads folder.")




#iTS BETTER WITHOUT SOUND AND THE DETECTION 
# OF THE AREA IS NOT ACCURATE, SHOULD IIT USE GOOGLE MAPS 
# 3D SATELATE VIEW INORDER TO UNDERDSTAND TYPES OFF AREAS 
# AND ROADS. BECAUSE ITS LIK GUESSING AND NOT 100% ACCURATE
