from collections import deque
import csv
from datetime import datetime
import os
import threading
import time
import urllib.request

import cv2
from flask import Flask, Response, jsonify, render_template, request
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "blink_data")
os.makedirs(DATA_DIR, exist_ok=True)

HISTORY_CSV = os.path.join(DATA_DIR, "blink_history_1m.csv")
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# 2 vertical eyelid points (1 top/bottom pair) + 2 corner landmarks for EACH eye (both eyes)
EYE_CONFIGS = [
    {"pairs": [(159, 145)], "corners": (33, 133)},   # Right eye
    {"pairs": [(386, 374)], "corners": (362, 263)},  # Left eye
]
NOSE_TIP_IDX = 1
OUTER_RIGHT_IDX = 33
OUTER_LEFT_IDX = 263
YELLOW_BGR = (0, 255, 255)
VERTICAL_LINE_BGR = (0, 220, 255)
HORIZONTAL_LINE_BGR = (255, 200, 0)

TARGET_BLINKS = 21
GOOD_MIN, GOOD_MAX = 18, 24
WINDOW_SEC = 60.0

# Normal human EAR blink-detection thresholds
MIN_DROP = 0.22
MIN_STEP = 0.12
RECOVERY = 0.83
TROUGH_FACTOR = 0.75
COOLDOWN = 0.22
MIN_BLINK_SEC = 0.02
MAX_YAW_RATIO = 2.35

# Sampling / streaming speed settings
TARGET_FPS = 30
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
JPEG_QUALITY = 70
STREAM_SLEEP_SEC = 0.005

if not os.path.exists(HISTORY_CSV):
    with open(HISTORY_CSV, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch_sec", "timestamp", "blinks_1m"])

if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) == 0:
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

landmarker = mp_vision.FaceLandmarker.create_from_options(
    mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    )
)


def pt_xy(lm, w, h):
    return np.array([lm.x * w, lm.y * h], dtype=np.float32)


def draw_both_eyes_dots(bgr_frame, lms):
    h, w, _ = bgr_frame.shape
    for eye in EYE_CONFIGS:
        c1, c2 = eye["corners"]
        p_c1 = pt_xy(lms[c1], w, h)
        p_c2 = pt_xy(lms[c2], w, h)
        cv2.line(
            bgr_frame,
            (int(round(p_c1[0])), int(round(p_c1[1]))),
            (int(round(p_c2[0])), int(round(p_c2[1]))),
            HORIZONTAL_LINE_BGR,
            1,
        )

        for t_idx, b_idx in eye["pairs"]:
            p_top = pt_xy(lms[t_idx], w, h)
            p_bot = pt_xy(lms[b_idx], w, h)
            cv2.line(
                bgr_frame,
                (int(round(p_top[0])), int(round(p_top[1]))),
                (int(round(p_bot[0])), int(round(p_bot[1]))),
                VERTICAL_LINE_BGR,
                2,
            )
            for idx in (t_idx, b_idx):
                p = pt_xy(lms[idx], w, h)
                cv2.circle(bgr_frame, (int(round(p[0])), int(round(p[1]))), 4, YELLOW_BGR, -1)


def single_eye_ear(lms, w, h, pairs, corners):
    eye_w = max(1e-6, float(np.linalg.norm(pt_xy(lms[corners[0]], w, h) - pt_xy(lms[corners[1]], w, h))))
    return float(np.mean([
        float(np.linalg.norm(pt_xy(lms[t], w, h) - pt_xy(lms[b], w, h))) / eye_w
        for t, b in pairs
    ]))


def both_eyes_ear(lms, w, h):
    ears = [single_eye_ear(lms, w, h, eye["pairs"], eye["corners"]) for eye in EYE_CONFIGS]
    return float(np.mean(ears))


def is_excessive_side_turn(lms, w, h):
    nose = pt_xy(lms[NOSE_TIP_IDX], w, h)
    r_outer = pt_xy(lms[OUTER_RIGHT_IDX], w, h)
    l_outer = pt_xy(lms[OUTER_LEFT_IDX], w, h)
    d_right = max(1e-6, float(np.linalg.norm(nose - r_outer)))
    d_left = max(1e-6, float(np.linalg.norm(nose - l_outer)))
    yaw_ratio = max(d_right / d_left, d_left / d_right)
    return yaw_ratio > MAX_YAW_RATIO


def format_1m_result(count_1m):
    if GOOD_MIN <= count_1m <= GOOD_MAX:
        return "good", f"1-Min Result: {count_1m}/min — GOOD (healthy range {GOOD_MIN}–{GOOD_MAX}/min, target ~{TARGET_BLINKS})"
    if count_1m < GOOD_MIN:
        return "caution", f"1-Min Result: {count_1m}/min — CAUTION (LOW, below ~{TARGET_BLINKS}/min target)"
    return "caution", f"1-Min Result: {count_1m}/min — CAUTION (HIGH, above ~{TARGET_BLINKS}/min target)"


class BlinkTracker:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.view_mode = "clean"  # "clean" or "dots"
        self.cap = None
        self.capture_thread = None
        self.latest_jpg = None
        self.sample_fps = 0.0
        self._fps_frames = 0
        self._fps_t0 = time.time()
        self.face_ok = False
        self.current_ear = 0.0
        self.ref_ear = 0.0
        self.start_t = 0.0
        self.last_1m_eval_t = 0.0
        self.last_blink_t = 0.0
        self.total_blinks = 0
        self.minute_blinks = 0
        self.last_1m_msg = None
        self.last_1m_mode = "baseline"
        self.blinks_1m = deque()
        self.open_hist = deque(maxlen=50)
        self.prev_ear = None
        self.trough_ear = None
        self.dip_start_t = None
        self.dipping = False
        self.dip_counted = False

    def _configure_camera_locked(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _ensure_sampler_thread_locked(self):
        if self.capture_thread is None or not self.capture_thread.is_alive():
            self.capture_thread = threading.Thread(target=self._sample_loop, daemon=True)
            self.capture_thread.start()

    def _sample_loop(self):
        while True:
            with self.lock:
                running = self.running
                cap = self.cap
            if running and cap is not None and cap.isOpened():
                ok, frame = cap.read()
                if ok:
                    self.update_frame(frame)
                else:
                    time.sleep(0.002)
            else:
                time.sleep(0.02)

    def _reset_metrics_locked(self, now):
        self.current_ear = 0.0
        self.ref_ear = 0.0
        self.sample_fps = 0.0
        self._fps_frames = 0
        self._fps_t0 = now
        self.start_t = now
        self.last_1m_eval_t = now
        self.last_blink_t = 0.0
        self.total_blinks = 0
        self.minute_blinks = 0
        self.last_1m_msg = None
        self.last_1m_mode = "baseline"
        self.blinks_1m.clear()
        self.open_hist.clear()
        self.prev_ear = None
        self.trough_ear = None
        self.dip_start_t = None
        self.dipping = False
        self.dip_counted = False

    def start(self):
        with self.lock:
            if self.running:
                self._ensure_sampler_thread_locked()
                return
            now = time.time()
            self.running = True
            self._reset_metrics_locked(now)
            self._configure_camera_locked()
            self._ensure_sampler_thread_locked()

    def restart(self):
        with self.lock:
            now = time.time()
            self._reset_metrics_locked(now)
            if not self.running:
                self.running = True
            if self.cap is None or not self.cap.isOpened():
                self._configure_camera_locked()
            self._ensure_sampler_thread_locked()

    def stop(self):
        with self.lock:
            self.running = False
            self.current_ear = 0.0
            self.sample_fps = 0.0
            if self.cap is not None:
                if self.cap.isOpened():
                    self.cap.release()
                self.cap = None

    def set_view_mode(self, mode):
        with self.lock:
            if mode in ("clean", "dots"):
                self.view_mode = mode
            return self.view_mode

    def _advance_1m_blocks_locked(self, now):
        while self.running and (now - self.last_1m_eval_t >= WINDOW_SEC):
            completed_count = self.minute_blinks
            self.minute_blinks = 0
            self.last_1m_eval_t += WINDOW_SEC
            mode, msg = format_1m_result(completed_count)
            self.last_1m_mode = mode
            self.last_1m_msg = msg

            ep = int(self.last_1m_eval_t // 60) * 60
            ts = datetime.fromtimestamp(ep).strftime("%Y-%m-%d %H:%M:00")
            with open(HISTORY_CSV, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([ep, ts, completed_count])

    def update_frame(self, frame):
        now = time.time()
        with self.lock:
            active_mode = self.view_mode

        out_frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(out_frame, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape

        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        has_face = bool(res.face_landmarks)

        ear = 0.0
        ref_ear = 0.0

        if has_face:
            lms = res.face_landmarks[0]
            if active_mode == "dots":
                draw_both_eyes_dots(out_frame, lms)

            ear = both_eyes_ear(lms, w, h)
            side_turned = is_excessive_side_turn(lms, w, h)

            ref_ear = (
                max(float(np.percentile(self.open_hist, 75)), 0.12)
                if self.open_hist
                else max(ear, 0.15)
            )

            if side_turned:
                self.prev_ear = None
                self.trough_ear = None
                self.dip_start_t = None
                self.dipping = False
                self.dip_counted = False
            else:
                drop = (ref_ear - ear) / max(1e-6, ref_ear)
                step = ((self.prev_ear - ear) / max(1e-6, ref_ear)) if self.prev_ear is not None else 0.0

                if not self.dipping:
                    if drop >= MIN_DROP or step >= MIN_STEP:
                        self.dipping = True
                        self.trough_ear = ear
                        self.dip_start_t = now
                        self.dip_counted = False
                    elif ear >= ref_ear * 0.88:
                        self.open_hist.append(ear)
                else:
                    self.trough_ear = ear if self.trough_ear is None else min(self.trough_ear, ear)
                    dip_duration = (now - self.dip_start_t) if self.dip_start_t is not None else 0.0
                    if ear >= ref_ear * RECOVERY:
                        trough_drop = (ref_ear - self.trough_ear) / max(1e-6, ref_ear)
                        if (
                            not self.dip_counted
                            and dip_duration >= MIN_BLINK_SEC
                            and trough_drop >= (MIN_DROP * TROUGH_FACTOR)
                            and (now - self.last_blink_t) >= COOLDOWN
                        ):
                            with self.lock:
                                self._advance_1m_blocks_locked(now)
                                self.total_blinks += 1
                                self.minute_blinks += 1
                                self.last_blink_t = now
                                self.blinks_1m.append(now)
                            self.dip_counted = True

                        self.dipping = False
                        self.trough_ear = None
                        self.dip_start_t = None
                        self.dip_counted = False
                        if ear >= ref_ear * 0.90:
                            self.open_hist.append(ear)

                self.prev_ear = ear
        else:
            self.prev_ear = None
            self.trough_ear = None
            self.dip_start_t = None
            self.dipping = False
            self.dip_counted = False

        _, jpg = cv2.imencode(".jpg", out_frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])

        with self.lock:
            self._advance_1m_blocks_locked(now)
            self._fps_frames += 1
            dt = now - self._fps_t0
            if dt >= 0.5:
                self.sample_fps = round(self._fps_frames / dt, 1)
                self._fps_frames = 0
                self._fps_t0 = now
            self.face_ok = has_face
            self.current_ear = round(ear, 3) if has_face else 0.0
            self.ref_ear = round(ref_ear, 3) if has_face else 0.0
            self.latest_jpg = jpg.tobytes()

    def status(self):
        now = time.time()
        with self.lock:
            self._advance_1m_blocks_locked(now)
            while self.blinks_1m and (now - self.blinks_1m[0] > WINDOW_SEC):
                self.blinks_1m.popleft()

            rolling_1m = len(self.blinks_1m)
            elapsed = (now - self.start_t) if self.running else 0.0
            sec_in_block = int((now - self.last_1m_eval_t) % WINDOW_SEC) if self.running else 0
            since = round(now - self.last_blink_t, 1) if self.last_blink_t > 0 else 0.0

            if not self.running:
                mode = "idle"
                msg = "Click Start to begin continuous blink monitoring (1-min result every 60s, target ~21/min)"
            elif not self.face_ok:
                mode = "caution"
                msg = f"Face not detected — tracking continues ({sec_in_block}s / 60s in current minute)"
            elif self.last_1m_msg is not None:
                mode = self.last_1m_mode
                msg = f"{self.last_1m_msg} | Current min: {self.minute_blinks} blinks ({sec_in_block}s/60s)"
            else:
                mode = "baseline"
                msg = f"First 1-minute window in progress ({int(elapsed)}s / 60s) — {self.minute_blinks} blinks so far"

            return {
                "running": self.running,
                "view_mode": self.view_mode,
                "blinks_1m": rolling_1m,
                "minute_blinks": self.minute_blinks,
                "sec_in_block": sec_in_block,
                "since_last": since,
                "total_blinks": self.total_blinks,
                "ear": self.current_ear,
                "ref_ear": self.ref_ear,
                "sample_fps": self.sample_fps,
                "target": TARGET_BLINKS,
                "mode": mode,
                "message": msg,
            }

    def bars(self, tf="1d"):
        end_t = time.time()
        buckets = {}
        if os.path.exists(HISTORY_CSV):
            with open(HISTORY_CSV, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    try:
                        buckets[int(float(row["epoch_sec"]))] = float(row["blinks_1m"])
                    except (KeyError, ValueError):
                        pass

        points = []
        if tf == "1m":
            for sec in range(5, 65, 5):
                t_point = (end_t - 60.0) + sec
                with self.lock:
                    cnt = float(sum(1 for t in self.blinks_1m if (t_point - 60.0) < t <= t_point))
                points.append({
                    "label": f"{sec}s",
                    "rate": round(cnt, 1),
                    "good": GOOD_MIN <= cnt <= GOOD_MAX,
                })
            return {"tf": "1m", "axis": "Seconds (1-Min Window)", "points": points}

        configs = {
            "1h": (3600.0, 60, 60.0, "m", "Minutes (1-Hour Avg from 1m)"),
            "1d": (86400.0, 24, 3600.0, "h", "Hours of Data (24-Hour Avg from 1m)"),
            "1mo": (30 * 86400.0, 30, 86400.0, "d", "Days (1-Month Avg from 1m)"),
        }
        span, steps, step_sec, unit, axis_lbl = configs.get(tf, configs["1d"])

        for i in range(steps):
            start_b = (end_t - span) + i * step_sec
            end_b = start_b + step_sec
            vals = [v for ep, v in buckets.items() if start_b <= ep < end_b]
            if vals:
                avg = round(float(np.mean(vals)), 1)
                points.append({
                    "label": f"{i + 1}{unit}",
                    "rate": avg,
                    "good": GOOD_MIN <= avg <= GOOD_MAX,
                })

        return {"tf": tf, "axis": axis_lbl, "points": points}


app = Flask(__name__)
tracker = BlinkTracker()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/start", methods=["POST"])
def api_start():
    tracker.start()
    return jsonify(tracker.status())


@app.route("/api/restart", methods=["POST"])
def api_restart():
    tracker.restart()
    return jsonify(tracker.status())


@app.route("/api/stop", methods=["POST"])
def api_stop():
    tracker.stop()
    return jsonify(tracker.status())


@app.route("/api/mode", methods=["POST"])
def api_mode():
    data = request.get_json(silent=True) or {}
    mode = data.get("mode", request.args.get("mode", "clean"))
    tracker.set_view_mode(mode)
    return jsonify(tracker.status())


@app.route("/api/status")
def api_status():
    return jsonify(tracker.status())


@app.route("/api/chart")
def api_chart():
    tf = request.args.get("tf", "1d")
    return jsonify(tracker.bars(tf))


def stream_camera():
    while True:
        with tracker.lock:
            jpg = tracker.latest_jpg

        if jpg:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        time.sleep(STREAM_SLEEP_SEC)


@app.route("/video_feed")
def video_feed():
    return Response(stream_camera(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)