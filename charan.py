from collections import deque
import csv
from datetime import datetime
import json
import os
import time
import tkinter as tk
import urllib.request

import cv2
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from PIL import Image, ImageTk

# ==============================================================================
# CONFIG & STORAGE
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "blink_data")
os.makedirs(DATA_DIR, exist_ok=True)

SESSION_ID = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
EVENTS_CSV = os.path.join(DATA_DIR, f"session_{SESSION_ID}_events.csv")
SUMMARY_JSON = os.path.join(DATA_DIR, f"session_{SESSION_ID}_summary.json")
HISTORY_1M_CSV = os.path.join(DATA_DIR, "blink_history_1m.csv")
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

WINDOW_SEC = 60.0
TARGET_1M = 21
TOL_1M = 3  # 18..24 -> GOOD (green), else CAUTION (red)
MIN_DROP, RECOVERY, MIN_STEP, TROUGH_FACTOR, COOLDOWN = 0.22, 0.83, 0.12, 0.75, 0.10
CAM_W, CAM_H = 640, 480

EYE_CONFIG = [
    ([(246, 7), (161, 163), (160, 144), (159, 145), (158, 153), (157, 154), (173, 155)], (33, 133)),
    ([(398, 382), (384, 381), (385, 380), (386, 374), (387, 373), (388, 390), (466, 249)], (362, 263)),
]

with open(EVENTS_CSV, "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow(["blink_number", "timestamp", "elapsed_sec", "blinks_1m", "status"])
if not os.path.exists(HISTORY_1M_CSV):
    with open(HISTORY_1M_CSV, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch_sec", "timestamp", "blinks_1m", "status"])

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

# ==============================================================================
# DETECTOR & LOGGING
# ==============================================================================
open_hist = deque(maxlen=45)
blink_times_1m = deque()
all_blinks = []
session_start = time.time()
total_blinks = 0
last_blink_t = 0.0
prev_ratio = trough_ratio = None
state = "OPEN"
dip_counted = False


def is_good(val):
    return (TARGET_1M - TOL_1M) <= val <= (TARGET_1M + TOL_1M)


def status_from_1m(cnt):
    diff = cnt - TARGET_1M
    if abs(diff) <= TOL_1M:
        return "GOOD", f"GOOD: {cnt}/min is right around the ~{TARGET_1M}/min target"
    tag = "LOW" if diff < 0 else "HIGH"
    cmp = "<" if diff < 0 else ">"
    return "CAUTION", f"CAUTION ({tag}): {cnt}/min is {cmp}~{TARGET_1M}/min"


def eye_ratio(lms, w, h, pairs, c1, c2):
    p1 = np.array([lms[c1].x * w, lms[c1].y * h])
    p2 = np.array([lms[c2].x * w, lms[c2].y * h])
    width = max(1e-6, np.linalg.norm(p1 - p2))
    return float(np.mean([
        np.linalg.norm(
            np.array([lms[t].x * w, lms[t].y * h]) - np.array([lms[b].x * w, lms[b].y * h])
        ) / width
        for t, b in pairs
    ]))


def step_detector(rgb, now):
    global prev_ratio, state, trough_ratio, dip_counted, total_blinks, last_blink_t

    h, w, _ = rgb.shape
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    face = bool(res.face_landmarks)

    if face:
        lms = res.face_landmarks[0]
        ratio = 0.5 * sum(eye_ratio(lms, w, h, p, c1, c2) for p, (c1, c2) in EYE_CONFIG)
        ref = max(float(np.percentile(open_hist, 75)), 0.12) if open_hist else max(ratio, 0.15)
        drop = (ref - ratio) / max(1e-6, ref)
        step = ((prev_ratio - ratio) / max(1e-6, ref)) if prev_ratio is not None else 0.0

        if state == "OPEN":
            if drop >= MIN_DROP or step >= MIN_STEP:
                state, trough_ratio, dip_counted = "DIPPING", ratio, False
            elif ratio >= ref * 0.85:
                open_hist.append(ratio)
        else:
            trough_ratio = ratio if trough_ratio is None else min(trough_ratio, ratio)
            if ratio >= ref * RECOVERY:
                if ((ref - trough_ratio) / max(1e-6, ref)) >= (MIN_DROP * TROUGH_FACTOR):
                    if not dip_counted and (now - last_blink_t) >= COOLDOWN:
                        total_blinks += 1
                        last_blink_t = now
                        dip_counted = True
                        all_blinks.append(now)
                        blink_times_1m.append(now)
                        while blink_times_1m and (now - blink_times_1m[0] > WINDOW_SEC):
                            blink_times_1m.popleft()
                        st_txt, _ = status_from_1m(len(blink_times_1m))
                        ts = datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                        with open(EVENTS_CSV, "a", newline="", encoding="utf-8") as f:
                            csv.writer(f).writerow([total_blinks, ts, round(now - session_start, 2), len(blink_times_1m), st_txt])
                        ep = int(now // 60) * 60
                        with open(HISTORY_1M_CSV, "a", newline="", encoding="utf-8") as f:
                            csv.writer(f).writerow([ep, datetime.fromtimestamp(ep).strftime("%Y-%m-%d %H:%M:00"), len(blink_times_1m), st_txt])
                state, trough_ratio, dip_counted = "OPEN", None, False
                if ratio >= ref * 0.88:
                    open_hist.append(ratio)
        prev_ratio = ratio
    else:
        prev_ratio = trough_ratio = None
        state, dip_counted = "OPEN", False

    while blink_times_1m and (now - blink_times_1m[0] > WINDOW_SEC):
        blink_times_1m.popleft()

    cnt_1m = len(blink_times_1m)
    st_code, banner = status_from_1m(cnt_1m)
    return face, cnt_1m, total_blinks, now - session_start, st_code, banner


# ==============================================================================
# MULTI-TIMEFRAME BAR GRAPH & HOVER TOOLTIP
# ==============================================================================
def get_buckets(end_t):
    buckets = {}
    if os.path.exists(HISTORY_1M_CSV):
        with open(HISTORY_1M_CSV, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    buckets[int(float(row["epoch_sec"]))] = float(row["blinks_1m"])
                except (KeyError, ValueError):
                    pass
    arr = np.array(all_blinks, dtype=float)
    for ep in range(int(session_start // 60) * 60, int(end_t // 60) * 60 + 60, 60):
        cnt = int(np.sum((arr >= ep) & (arr < ep + 60))) if len(arr) else 0
        buckets[ep] = float(max(buckets.get(ep, 0.0), cnt))
    return buckets


def series_for(tf, end_t):
    buckets = get_buckets(end_t)
    arr = np.array(all_blinks, dtype=float)

    if tf == "1m":
        ts = np.arange(5.0, 65.0, 5.0)
        ys = [
            float(np.sum((arr > (end_t - 60.0 + dt) - 60.0) & (arr <= (end_t - 60.0 + dt)))) if len(arr) else 0.0
            for dt in ts
        ]
        return ts, np.array(ys), 3.2, "Seconds (1-Minute Window)", range(0, 61, 10), (0, 62), "Sec"

    specs = {
        "1h": (3600.0, 60, 60.0, 0.65, "Minutes (1-Hour Avg from 1m)", range(0, 61, 5), (0, 60), "Min"),
        "1d": (86400.0, 24, 3600.0, 0.62, "Hours (1-Day Avg from 1m)", range(0, 25, 3), (0, 24), "Hour"),
        "1mo": (30 * 86400.0, 30, 86400.0, 0.65, "Days (1-Month Avg from 1m)", range(0, 31, 5), (0, 30), "Day"),
    }
    span, steps, step_sec, bw, xl, xt, xlim, unit = specs[tf]
    xs, ys = [], []
    for i in range(steps):
        s, e = (end_t - span) + i * step_sec, (end_t - span) + (i + 1) * step_sec
        vals = [v for ep, v in buckets.items() if s <= ep < e]
        if vals:
            xs.append(i + 0.5)
            ys.append(float(np.mean(vals)))
    return np.array(xs or [0.5]), np.array(ys or [0.0]), bw, xl, xt, xlim, unit


class BlinkGraphWindow:
    def __init__(self, parent, end_t):
        self.end_t, self.tf = end_t, "1h"
        self.win = tk.Toplevel(parent)
        self.win.title("Blink Rate Analysis Graph")
        self.win.configure(bg="#090e1a")

        bar = tk.Frame(self.win, bg="#0e1626", padx=14, pady=10)
        bar.pack(fill="x", padx=12, pady=(12, 0))
        tk.Label(bar, text="Timeline:", font=("Segoe UI", 10, "bold"), fg="#f8fafc", bg="#0e1626").pack(side="left", padx=(0, 8))

        self.btns = {}
        for t in ["1m", "1h", "1d", "1mo"]:
            b = tk.Button(bar, text=t.upper(), font=("Segoe UI", 9, "bold"), width=5, relief="flat", cursor="hand2", command=lambda x=t: self.draw_tf(x))
            b.pack(side="left", padx=3)
            self.btns[t] = b

        self.saved_lbl = tk.Label(bar, text="", font=("Segoe UI", 8), fg="#22c55e", bg="#0e1626")
        self.saved_lbl.pack(side="right", padx=(8, 0))
        tk.Button(bar, text="Save PNG", font=("Segoe UI", 9, "bold"), fg="#090e1a", bg="#38bdf8", relief="flat", padx=10, pady=4, cursor="hand2", command=self.save_png).pack(side="right")

        self.fig, self.ax = plt.subplots(figsize=(9.5, 4.4), dpi=115)
        self.fig.patch.set_facecolor("#0e1626")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.win)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=12)
        self.canvas.mpl_connect("motion_notify_event", self.on_hover)
        self.bars, self.xs, self.ys, self.unit, self.annot = [], np.array([]), np.array([]), "", None
        self.draw_tf("1h")

    def draw_tf(self, tf):
        self.tf = tf
        for k, b in self.btns.items():
            b.config(bg="#38bdf8" if k == tf else "#131f35", fg="#090e1a" if k == tf else "#94a3b8")

        self.ax.clear()
        self.ax.set_facecolor("#080d18")
        self.xs, self.ys, bw, xl, xt, xlim, self.unit = series_for(tf, self.end_t)
        cols = ["#22c55e" if is_good(v) else "#ef4444" for v in self.ys]

        self.ax.axhspan(TARGET_1M - TOL_1M, TARGET_1M + TOL_1M, color="#22c55e", alpha=0.14)
        self.ax.axhline(TARGET_1M, color="#38bdf8", linestyle="--", linewidth=1.1)
        self.bars = self.ax.bar(self.xs, self.ys, width=bw, color=cols, edgecolor="#080d18", linewidth=0.6, zorder=3)

        self.ax.set_xlim(*xlim)
        self.ax.set_ylim(0, max(35.0, float(np.max(self.ys)) + 4.0))
        self.ax.set_xticks(list(xt))
        self.ax.set_xlabel(xl, color="#cbd5e1", fontsize=10)
        self.ax.set_ylabel("Blink Rate (blinks/min)", color="#cbd5e1", fontsize=10)
        self.ax.set_title(f"Blink Rate [{tf.upper()}] — {SESSION_ID}", color="#38bdf8", fontsize=12, fontweight="bold", pad=10)
        self.ax.tick_params(colors="#94a3b8")
        self.ax.grid(True, axis="y", linestyle=":", color="#1e2d47", alpha=0.8)
        for sp in self.ax.spines.values():
            sp.set_color("#1e2d47")

        handles = [
            Patch(facecolor="#22c55e", edgecolor="#22c55e", alpha=0.25, label=f"GOOD ({TARGET_1M - TOL_1M}-{TARGET_1M + TOL_1M}/min)"),
            plt.Line2D([0], [0], color="#38bdf8", linestyle="--", linewidth=1.1, label=f"Target ({TARGET_1M}/min)"),
            Patch(facecolor="#22c55e", edgecolor="#080d18", label="GOOD (In Range)"),
            Patch(facecolor="#ef4444", edgecolor="#080d18", label="CAUTION / Out of Range"),
        ]
        leg = self.ax.legend(handles=handles, loc="upper right", facecolor="#131f35", edgecolor="#20314f", fontsize=8.5)
        for tx in leg.get_texts():
            tx.set_color("#f8fafc")

        self.annot = self.ax.annotate(
            "", xy=(0, 0), xytext=(12, 12), textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#131f35", edgecolor="#22c55e", lw=1.2),
            color="#f8fafc", fontsize=8.5, zorder=10,
        )
        self.annot.set_visible(False)
        self.fig.tight_layout()
        self.canvas.draw()
        self.save_png()

    def on_hover(self, event):
        if not self.annot:
            return
        hit = next((i for i, r in enumerate(self.bars) if event.inaxes == self.ax and r.contains(event)[0]), None)
        if hit is not None:
            bx, by = float(self.xs[hit]), float(self.ys[hit])
            ok = is_good(by)
            self.annot.xy = (bx, by)
            self.annot.set_text(f"{self.unit}: {bx:.1f}\nRate: {by:.1f} /min\nStatus: {'GOOD' if ok else 'CAUTION'}")
            self.annot.get_bbox_patch().set_edgecolor("#22c55e" if ok else "#ef4444")
            self.annot.set_visible(True)
            self.canvas.draw_idle()
        elif self.annot.get_visible():
            self.annot.set_visible(False)
            self.canvas.draw_idle()

    def save_png(self):
        out = os.path.join(DATA_DIR, f"session_{SESSION_ID}_{self.tf}_bars.png")
        self.fig.savefig(out, facecolor=self.fig.get_facecolor())
        self.saved_lbl.config(text=f"Saved: {os.path.basename(out)}")


# ==============================================================================
# CLEAN LIVE DASHBOARD UI
# ==============================================================================
class BlinkMonitorApp:
    def __init__(self, root):
        self.root, self.running, self.saved = root, True, False
        root.title("Eye Blink & Strain Monitor")
        root.configure(bg="#090e1a")
        root.resizable(False, False)

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

        shell = tk.Frame(root, bg="#0e1626", highlightbackground="#1e2d47", highlightthickness=1, padx=20, pady=20)
        shell.pack(padx=16, pady=16)

        hdr = tk.Frame(shell, bg="#0e1626")
        hdr.pack(fill="x", pady=(0, 14))
        tk.Label(hdr, text="Eye Blink & Strain Monitor", font=("Segoe UI", 16, "bold"), fg="#38bdf8", bg="#0e1626").pack(side="left")
        self.pill = tk.Label(hdr, text="  Live Tracking  ", font=("Segoe UI", 9, "bold"), fg="#22c55e", bg="#07261d", highlightbackground="#114b39", highlightthickness=1, pady=4)
        self.pill.pack(side="right")

        vbox = tk.Frame(shell, bg="#080d18", highlightbackground="#1b2840", highlightthickness=1)
        vbox.pack(pady=(0, 14))
        self.vid = tk.Label(vbox, bg="#080d18", width=520, height=390)
        self.vid.pack()

        row = tk.Frame(shell, bg="#0e1626")
        row.pack(fill="x", pady=(0, 12))
        for c in range(3):
            row.columnconfigure(c, weight=1, uniform="s")

        self.v_1m = self._tile(row, 0, "0", "1-Min Blinks (Target ~21)", (0, 6))
        self.v_since = self._tile(row, 1, "0.0s", "Since Last Blink", 6)
        self.v_tot = self._tile(row, 2, "0", "Total Blinks", (6, 0))

        self.banner = tk.Label(shell, text="Collecting 1-minute blink baseline...", font=("Segoe UI", 10, "bold"), fg="#facc15", bg="#3a2b10", highlightbackground="#a1741e", highlightthickness=1, pady=11)
        self.banner.pack(fill="x", pady=(0, 14))

        ftr = tk.Frame(shell, bg="#0e1626")
        ftr.pack(fill="x")
        tk.Label(ftr, text=f"Folder: blink_data/session_{SESSION_ID}_*", font=("Segoe UI", 8), fg="#64748b", bg="#0e1626").pack(side="left")
        self.stop_btn = tk.Button(ftr, text="Stop Monitor", font=("Segoe UI", 10, "bold"), fg="#ffffff", bg="#ef4444", activebackground="#dc2626", relief="flat", padx=18, pady=8, cursor="hand2", command=self.stop)
        self.stop_btn.pack(side="right")

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.loop()

    def _tile(self, parent, col, val, sub, pad):
        card = tk.Frame(parent, bg="#131f35", highlightbackground="#20314f", highlightthickness=1, pady=12)
        card.grid(row=0, column=col, sticky="ew", padx=pad)
        lbl = tk.Label(card, text=val, font=("Segoe UI", 18, "bold"), fg="#38bdf8", bg="#131f35")
        lbl.pack()
        tk.Label(card, text=sub, font=("Segoe UI", 8), fg="#94a3b8", bg="#131f35").pack(pady=(2, 0))
        return lbl

    def loop(self):
        if not self.running:
            return
        ok, frame = self.cap.read()
        if ok:
            rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
            now = time.time()
            face, c1m, tot, elapsed, st, msg = step_detector(rgb, now)
            since = max(0.0, now - last_blink_t) if last_blink_t > 0 else 0.0

            self.v_1m.config(text=str(c1m))
            self.v_since.config(text=f"{since:.1f}s")
            self.v_tot.config(text=str(tot))

            if not face:
                b_txt, fg, bg, hb = "Face not detected — center your face in clear lighting", "#facc15", "#3a2b10", "#a1741e"
            elif elapsed < WINDOW_SEC:
                b_txt, fg, bg, hb = f"Collecting 1-min baseline ({int(elapsed)}s / 60s) — {c1m} blinks so far", "#facc15", "#3a2b10", "#a1741e"
            elif st == "GOOD":
                b_txt, fg, bg, hb = msg, "#4ade80", "#0b2e22", "#16a34a"
            else:
                b_txt, fg, bg, hb = msg, "#facc15", "#3a2b10", "#a1741e"
            self.banner.config(text=b_txt, fg=fg, bg=bg, highlightbackground=hb)

            img = ImageTk.PhotoImage(Image.fromarray(cv2.resize(rgb, (520, 390))))
            self.vid.imgtk = img
            self.vid.config(image=img)

        self.root.after(15, self.loop)

    def save_summary(self, open_graph):
        if self.saved:
            return
        self.saved = True
        end_t = time.time()
        while blink_times_1m and (end_t - blink_times_1m[0] > WINDOW_SEC):
            blink_times_1m.popleft()
        final_1m = len(blink_times_1m)
        st, _ = status_from_1m(final_1m)
        with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
            json.dump({
                "session_id": SESSION_ID,
                "start_time": datetime.fromtimestamp(session_start).strftime("%Y-%m-%d %H:%M:%S"),
                "end_time": datetime.fromtimestamp(end_t).strftime("%Y-%m-%d %H:%M:%S"),
                "duration_sec": round(end_t - session_start, 2),
                "total_blinks": total_blinks,
                "final_1m_blinks": final_1m,
                "target_blinks_1m": TARGET_1M,
                "status": st,
            }, f, indent=2)
        if open_graph:
            BlinkGraphWindow(self.root, end_t)

    def stop(self):
        if self.running:
            self.running = False
            self.pill.config(text="  Stopped  ", fg="#94a3b8", bg="#1e293b", highlightbackground="#334155")
            self.stop_btn.config(text="Stopped", state="disabled", bg="#64748b")
            if self.cap.isOpened():
                self.cap.release()
        self.save_summary(open_graph=True)

    def on_close(self):
        self.save_summary(open_graph=False)
        if self.cap.isOpened():
            self.cap.release()
        landmarker.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    BlinkMonitorApp(root)
    root.mainloop()
