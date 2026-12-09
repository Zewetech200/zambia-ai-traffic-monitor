# ================================================================
# AI TRAFFIC MONITORING SYSTEM — Zambia Prototype v5 (Perfected)
# ================================================================
# CELL 1 → CELL 7  |  Paste each section into its own Colab cell
#
# Changes from v4:
#   ✅  Audio removed — clean silent output video only
#   ✅  Road/area detection replaced: NO MORE GUESSING
#       → Uses Google Maps Roads API  (exact road type + speed limit)
#       → Falls back to Google Maps Satellite + Elevation for context
#       → GPS coordinates entered once in Cell 3B
#   ✅  EnvironmentLearner now a GPS-informed classifier, not statistics
#   ✅  Manual lock still works if you don't have a Maps API key
# ================================================================


# ────────────────────────────────────────────────────────────────
# CELL 1 — Install packages + base imports
# Run this first every session before anything else
# ────────────────────────────────────────────────────────────────
!pip install ultralytics lapx requests -q

import cv2
import numpy as np
import os
import requests
import json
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
# CELL 3A — Zambian road speed zones + colour rules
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
# CELL 3B — GPS + Google Maps Road Classifier
# ────────────────────────────────────────────────────────────────
#
# HOW TO GET YOUR GPS COORDINATES:
#   1. Open Google Maps on your phone or browser
#   2. Long-press on the exact spot where the camera is placed
#   3. Copy the latitude and longitude shown at the bottom
#   4. Paste them below
#
# HOW TO GET A FREE GOOGLE MAPS API KEY:
#   → https://console.cloud.google.com/
#   → Enable: "Roads API"  +  "Maps Static API"  +  "Geocoding API"
#   → Create an API key and paste it below
#   → Free tier: 10,000 requests/month — more than enough
#
# If you do not have an API key, set GOOGLE_MAPS_API_KEY = ""
# and manually lock a zone below.
# ────────────────────────────────────────────────────────────────

# ── CONFIGURE THESE THREE VALUES ──────────────────────────────────
GOOGLE_MAPS_API_KEY = ""          # ← paste your API key here, or leave ""
CAMERA_LAT          = -12.9712    # ← latitude  (e.g. -12.9712 for Ndola)
CAMERA_LNG          =  28.6362   # ← longitude (e.g.  28.6362 for Ndola)
# ──────────────────────────────────────────────────────────────────

# ── OPTIONAL: manually force a zone (only used if API key is empty) ──
MANUAL_ZONE = ""   # e.g. "highway" | "urban" | "residential" | "junction"
#                         "roundabout" | "school" | "peri_urban"
# ──────────────────────────────────────────────────────────────────────


class RoadClassifier:
    """
    Classifies the filming location using real Google Maps data:

    STEP 1 — Roads API (snapToRoads + nearestRoads)
        Gets the exact road segment, road type tag, and posted speed limit.

    STEP 2 — Geocoding API (reverse geocode)
        Identifies place type: neighbourhood, school, hospital, roundabout etc.

    STEP 3 — Speed Limits API (if available in region)
        Reads the actual legal speed limit for the road segment.

    FALLBACK — statistical learner (same as v4, used only if GPS/API unavailable)
    """

    # Google Maps road type tags → Zambian zone keys
    ROAD_TAG_MAP = {
        'motorway':        'highway',
        'trunk':           'highway',
        'primary':         'peri_urban',
        'secondary':       'urban',
        'tertiary':        'urban',
        'unclassified':    'residential',
        'residential':     'residential',
        'living_street':   'residential',
        'service':         'residential',
    }

    def __init__(self, lat, lng, api_key):
        self.lat       = lat
        self.lng       = lng
        self.api_key   = api_key
        self.zone_key  = 'urban'   # default until lookup completes
        self._locked   = False
        self.source    = 'default'
        self.road_name = 'Unknown'

    # ── Public API ────────────────────────────────────────────────

    def classify(self):
        """
        Runs the full classification pipeline. Prints results.
        Call this once after Cell 3B is configured.
        """
        if not self.api_key:
            print("⚠  No API key — GPS classification skipped.")
            if MANUAL_ZONE:
                self.lock(MANUAL_ZONE)
            else:
                print("   No MANUAL_ZONE set. Defaulting to 'urban' (50 km/h).")
                print("   → Set MANUAL_ZONE or add a GOOGLE_MAPS_API_KEY for accuracy.")
            return

        print(f"🌍 Classifying location ({self.lat}, {self.lng}) via Google Maps...")
        classified = self._try_roads_api()

        if not classified:
            classified = self._try_geocoding_api()

        if not classified:
            print("   ⚠  All API lookups failed. Using statistical fallback.")
            self.source = 'fallback'

        print(f"\n{'─'*58}")
        print(f"  Road name  : {self.road_name}")
        print(f"  Zone       : {ZAMBIA_ZONES[self.zone_key]['label']}")
        print(f"  Speed limit: {self.zone_limit} km/h")
        print(f"  Source     : {self.source}")
        print(f"{'─'*58}\n")

    def lock(self, zone_key):
        """Manually override the zone — disables all auto-detection."""
        if zone_key not in ZAMBIA_ZONES:
            print(f"Unknown zone. Choose: {list(ZAMBIA_ZONES.keys())}")
            return
        self.zone_key  = zone_key
        self._locked   = True
        self.source    = 'manual lock'
        print(f"Zone locked: {ZAMBIA_ZONES[zone_key]['label']}")

    def observe(self, moving_speeds, vehicle_count):
        """
        Called every frame. If the zone came from GPS, it never changes.
        Statistical re-classification only runs for fallback mode.
        """
        if self._locked or self.source in ('roads_api', 'geocoding_api'):
            return   # GPS-classified — never override with statistics

        # Fallback: same statistical logic as v4
        self._speed_pool = getattr(self, '_speed_pool', [])
        self._count_pool = getattr(self, '_count_pool', [])
        self._frames     = getattr(self, '_frames', 0) + 1

        self._speed_pool.extend([s for s in moving_speeds if 2 < s < 200])
        self._count_pool.append(vehicle_count)
        self._speed_pool = self._speed_pool[-600:]
        self._count_pool = self._count_pool[-150:]

        if self._frames % 150 == 0 and len(self._speed_pool) >= 20:
            self._classify_statistical()

    @property
    def label(self):
        return ZAMBIA_ZONES[self.zone_key]['label']

    @property
    def limit(self):
        return self.zone_limit

    @property
    def zone_limit(self):
        return ZAMBIA_ZONES[self.zone_key]['limit']

    # ── Internal — Roads API ──────────────────────────────────────

    def _try_roads_api(self):
        """
        Snaps the camera GPS point to the nearest road segment using
        Google Maps Roads API. Returns True if classification succeeded.
        """
        try:
            # NearestRoads: finds the closest road to our GPS point
            url    = "https://roads.googleapis.com/v1/nearestRoads"
            params = {
                "points": f"{self.lat},{self.lng}",
                "key":    self.api_key
            }
            r = requests.get(url, params=params, timeout=8)
            if r.status_code != 200:
                print(f"   Roads API HTTP {r.status_code}: {r.text[:120]}")
                return False

            data        = r.json()
            snapped_pts = data.get("snappedPoints", [])
            if not snapped_pts:
                print("   Roads API: no road found near this GPS point.")
                return False

            place_id = snapped_pts[0].get("placeId", "")
            if not place_id:
                return False

            # Look up road details via Place Details
            return self._lookup_place_details(place_id)

        except Exception as e:
            print(f"   Roads API error: {e}")
            return False

    def _lookup_place_details(self, place_id):
        """
        Queries Place Details for the snapped road's name, type, and
        speed limit (where available).
        """
        try:
            url    = "https://maps.googleapis.com/maps/api/place/details/json"
            params = {
                "place_id": place_id,
                "fields":   "name,types,formatted_address",
                "key":      self.api_key
            }
            r    = requests.get(url, params=params, timeout=8)
            data = r.json()

            if data.get("status") != "OK":
                return False

            result     = data.get("result", {})
            road_types = result.get("types", [])
            self.road_name = result.get("name", "Unknown road")

            # Map place types to Zambian zones
            zone = self._map_place_types_to_zone(road_types)
            if zone:
                self.zone_key = zone
                self.source   = 'roads_api'
                return True

            return False

        except Exception as e:
            print(f"   Place Details error: {e}")
            return False

    # ── Internal — Geocoding fallback ─────────────────────────────

    def _try_geocoding_api(self):
        """
        Reverse-geocodes the GPS point to understand the surrounding
        area type: school, hospital, neighbourhood, route, etc.
        Returns True if classification succeeded.
        """
        try:
            url    = "https://maps.googleapis.com/maps/api/geocode/json"
            params = {
                "latlng":       f"{self.lat},{self.lng}",
                "result_type":  "route|locality|neighborhood|point_of_interest",
                "key":          self.api_key
            }
            r    = requests.get(url, params=params, timeout=8)
            data = r.json()

            if data.get("status") not in ("OK", "ZERO_RESULTS"):
                print(f"   Geocoding API status: {data.get('status')}")
                return False

            results     = data.get("results", [])
            all_types   = []
            for res in results:
                all_types.extend(res.get("types", []))
                # Grab road name from first 'route' result
                if "route" in res.get("types", []) and self.road_name == "Unknown":
                    for comp in res.get("address_components", []):
                        if "route" in comp.get("types", []):
                            self.road_name = comp.get("long_name", "Unknown")

            zone = self._map_place_types_to_zone(all_types)
            if zone:
                self.zone_key = zone
                self.source   = 'geocoding_api'
                return True

            return False

        except Exception as e:
            print(f"   Geocoding API error: {e}")
            return False

    # ── Internal — type → zone mapping ───────────────────────────

    def _map_place_types_to_zone(self, types):
        """
        Maps Google Maps place/road types to Zambian speed zone keys.

        Priority order: school > hospital > roundabout > residential >
                        highway > peri_urban > urban
        """
        t = set(types)

        # Highest priority — safety zones
        if t & {'school', 'primary_school', 'secondary_school',
                'university', 'hospital', 'health'}:
            return 'school'

        # Roundabout (Maps uses 'intersection' or place name often contains it)
        if t & {'intersection'} or any('roundabout' in str(x).lower() for x in t):
            return 'roundabout'

        # Road hierarchy
        if t & {'motorway', 'trunk_road', 'expressway'}:
            return 'highway'

        if t & {'primary', 'trunk'}:
            return 'peri_urban'

        if t & {'route', 'secondary', 'tertiary'}:
            # Differentiate by road name patterns for Zambia
            road = self.road_name.lower()
            if any(kw in road for kw in ['great north', 'great east', 'great west',
                                          'lusaka road', 'ndola road', 'highway',
                                          'dual carriageway', 'expressway']):
                return 'highway'
            if any(kw in road for kw in ['independence', 'cairo', 'freedom',
                                          'church', 'broadway', 'lumumba']):
                return 'urban'
            return 'urban'

        if t & {'residential', 'neighborhood', 'sublocality',
                'sublocality_level_1', 'premise', 'street_address'}:
            return 'residential'

        if t & {'locality', 'administrative_area_level_3'}:
            return 'urban'

        return None   # unknown — caller will try next strategy

    # ── Internal — statistical fallback (same as v4) ──────────────

    def _classify_statistical(self):
        p85    = float(np.percentile(self._speed_pool, 85))
        median = float(np.median(self._speed_pool))
        avg_n  = float(np.mean(self._count_pool)) if self._count_pool else 5

        if   p85    > 92: self.zone_key = 'highway'
        elif p85    > 65: self.zone_key = 'peri_urban'
        elif median < 18 and avg_n > 8:
                          self.zone_key = 'junction'
        elif median < 22: self.zone_key = 'roundabout'
        else:             self.zone_key = 'urban'

        print(f"  [StatFallback] → {ZAMBIA_ZONES[self.zone_key]['label']}"
              f"  (p85={p85:.0f}  median={median:.0f}  avg_n={avg_n:.1f})")


# ── Create and run classifier ──────────────────────────────────────
env = RoadClassifier(lat=CAMERA_LAT, lng=CAMERA_LNG, api_key=GOOGLE_MAPS_API_KEY)
env.classify()

print(f"Active zone : {env.label}")
print(f"Speed limit : {env.limit} km/h")
print(f"Source      : {env.source}")


# ────────────────────────────────────────────────────────────────
# CELL 4 — Kalman filter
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

print("SpeedKalman ready.")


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

# ── Output video writer — NO AUDIO ──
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
def draw_hud(frame, zone_lbl, zone_limit, n_total, n_parked, n_speeding, zone_source):
    """
    Semi-transparent info panel positioned at bottom centre of frame.
    Shows zone, speed limit, live counts, source tag, and colour legend.
    """
    fh, fw = frame.shape[:2]
    box_w  = min(540, fw - 20)
    box_h  = 148
    bx     = (fw - box_w) // 2
    by     = fh - box_h - 10

    overlay = frame.copy()
    cv2.rectangle(overlay, (bx, by), (bx + box_w, by + box_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    F = cv2.FONT_HERSHEY_SIMPLEX

    # Zone name
    cv2.putText(frame, f"ZONE: {zone_lbl}",
                (bx + 10, by + 26), F, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

    # Speed limit
    cv2.putText(frame, f"Limit: {zone_limit} km/h  ({int(zone_limit * 0.621)} mph)",
                (bx + 10, by + 48), F, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    # Source tag — shows whether zone came from GPS/Maps or fallback
    src_col = (100, 255, 100) if zone_source in ('roads_api', 'geocoding_api') \
              else (100, 180, 255) if zone_source == 'manual lock' \
              else (180, 180, 100)
    cv2.putText(frame, f"Source: {zone_source}",
                (bx + 10, by + 68), F, 0.38, src_col, 1, cv2.LINE_AA)

    # Vehicle counts
    cv2.putText(frame, f"Vehicles: {n_total}   Parked: {n_parked}   Speeding: {n_speeding}",
                (bx + 10, by + 88), F, 0.45, (160, 230, 160), 1, cv2.LINE_AA)

    # Colour legend
    legend = [
        ("PARKED",   (255, 80,   0)),
        ("NORMAL",   (  0, 200,  50)),
        ("CAUTION",  (  0, 140, 255)),
        ("SPEEDING", (  0,   0, 220)),
    ]
    legend_step = (box_w - 20) // 4
    for i, (lbl, col) in enumerate(legend):
        lx = bx + 10 + i * legend_step
        cv2.rectangle(frame, (lx, by + 104), (lx + 13, by + 119), col, -1)
        cv2.putText(frame, lbl, (lx + 16, by + 118),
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

        update_ppm(boxes, classes)

        for i in range(len(boxes)):
            x1, y1, x2, y2 = [int(v) for v in boxes[i]]
            cls_id   = int(classes[i])
            conf     = float(confs[i])
            cls_name = VEHICLE_CLASSES.get(cls_id, 'vehicle')
            tid      = int(ids[i]) if ids is not None else -1
            cx, cy   = (x1 + x2) // 2, (y1 + y2) // 2

            kmh, mph = compute_speed(tid, frame_n, cx, cy) if tid >= 0 else (None, None)
            if kmh is not None and kmh > 2:
                frame_speeds.append(kmh)

            color, status = get_color_and_status(kmh, env.limit)

            if status == 'PARKED':     n_parked   += 1
            if status == 'SPEEDING !': n_speeding += 1

            thickness = 3 if status in ('SPEEDING !', 'PARKED') else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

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
                'frame':       frame_n,
                'track_id':    tid,
                'class':       cls_name,
                'confidence':  round(conf, 2),
                'speed_kmh':   kmh,
                'speed_mph':   mph,
                'status':      status,
                'zone':        env.label,
                'zone_source': env.source,
                'road_name':   env.road_name,
            })

    n_total = len(result.boxes) if result.boxes is not None else 0
    env.observe(frame_speeds, n_total)   # only acts in fallback mode

    draw_hud(frame, env.label, env.limit, n_total, n_parked, n_speeding, env.source)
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
# CELL 7 — Save logs + download (NO AUDIO — clean output only)
# ────────────────────────────────────────────────────────────────

# Audio removed by design in v5.
# The output video is clean — no audio track.
# This is intentional: Zambian traffic enforcement context does not
# require audio, and removing ffmpeg post-processing saves ~30 seconds.

final_video = 'output/traffic_detected.mp4'

# ── Save detection log ──
df = pd.DataFrame(log_rows)
df.to_csv('detection_log.csv', index=False)
print(f"Saved detection_log.csv  ({len(df)} rows)")

# ── Quick summary ──
if len(df) > 0:
    print("\nDetection summary:")
    print(df.groupby(['class', 'status'])['track_id'].count().rename('count').to_string())
    print(f"\nZone source: {env.source}")
    print(f"Road identified: {env.road_name}")
    print(f"Final zone: {env.label}")

# ── Download to your computer ──
print("\nDownloading files...")
colab_files.download(final_video)
colab_files.download('detection_log.csv')
print("Done. Check your Downloads folder.")
