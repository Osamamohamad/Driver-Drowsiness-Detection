"""
Driver Drowsiness Detection System
====================================
Requirements:
    pip install opencv-python ultralytics customtkinter pygame Pillow numpy

File Structure (all in same folder):
    CV/
     ├── drowsiness_detection.py
     ├── best (2).pt
     └── alarm.mp3
"""

import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk
from ultralytics import YOLO
import threading
import time
import math
import pygame
import os
import sys

# ==================== AUTO PATH SETUP ====================
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'best (2).pt')
ALARM_PATH = os.path.join(BASE_DIR, 'alarm.mp3')

# ==================== AUDIO SETUP ====================
pygame.mixer.init()

def play_alarm_sound():
    try:
        if os.path.exists(ALARM_PATH):
            pygame.mixer.music.load(ALARM_PATH)
            pygame.mixer.music.play(-1)
        else:
            print(f"WARNING: alarm.mp3 not found at: {ALARM_PATH}")
    except Exception as e:
        print(f"Audio error: {e}")

def stop_alarm_sound():
    try:
        pygame.mixer.music.stop()
    except:
        pass

# ==================== UI CONFIG ====================
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

CLASS_MAP = {0: "Drowsy", 1: "Alert"}

COLORS = {
    "safe":    {"hex": "#00FF88", "bgr": (0, 255, 136)},
    "warning": {"hex": "#FFB300", "bgr": (0, 179, 255)},
    "danger":  {"hex": "#FF3333", "bgr": (51, 51, 255)},
    "bg":      "#0D0D1A",
    "card":    "#12122A",
    "border":  "#1E1E3A",
}

# ==================== TUNED THRESHOLDS ====================
THRESHOLD_WARN       = 2.5
THRESHOLD_ALARM      = 5.0
SMOOTHING_WINDOW     = 15
DROWSY_RATIO         = 0.70
CONFIDENCE_THRESHOLD = 0.60

# ==================== NIGHT VISION CONFIG ====================
# لو متوسط إضاءة الفريم أقل من الرقم ده → ليل
NIGHT_BRIGHTNESS_THRESHOLD = 80   # من 0 لـ 255
# قوة الـ CLAHE (كلما زاد كلما زاد التحسين، لكن ممكن يعمل noise)
CLAHE_CLIP_LIMIT           = 3.0
CLAHE_TILE_SIZE            = (8, 8)


# ==================== NIGHT ENHANCEMENT FUNCTION ====================
def enhance_night_frame(frame: np.ndarray):
    """
    بتفحص الإضاءة وتعمل تحسين تلقائي لو الدنيا داكنة.
    بترجع: (الفريم المحسّن, هل الوضع ليلي؟)

    الخطوات:
      1. تحسب متوسط إضاءة الفريم من قناة V في HSV
      2. لو داكن → تحول لـ LAB color space
      3. تطبق CLAHE على قناة L (الإضاءة) بس
      4. ترجع تحول لـ BGR عشان الموديل والعرض
      5. لو داكن جداً (< 40) → ترفع الإضاءة إضافي بـ alpha scaling
    """
    hsv        = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    brightness = hsv[:, :, 2].mean()

    if brightness >= NIGHT_BRIGHTNESS_THRESHOLD:
        return frame, False  # نهار عادي، مفيش تعديل

    # تحويل لـ LAB عشان نعدل الإضاءة بدون ما نأثر على الألوان
    lab     = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # CLAHE على قناة الإضاءة بس
    clahe   = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_SIZE)
    l_clahe = clahe.apply(l)

    # دمج القنوات ورجوع لـ BGR
    lab_enhanced   = cv2.merge([l_clahe, a, b])
    enhanced_frame = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # رفع إضافي للإضاءة لو الصورة داكنة جداً (أقل من 40)
    if brightness < 40:
        factor         = min(2.5, 80 / max(brightness, 1))
        enhanced_frame = cv2.convertScaleAbs(enhanced_frame, alpha=factor, beta=10)

    return enhanced_frame, True


# ==================== MAIN APP ====================
class DrowsinessApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.is_running        = True
        self.alarm_active      = False
        self.drowsy_start_time = None
        self.frame_count       = 0
        self.fps_counter       = 0
        self.fps_time          = time.time()
        self.current_fps       = 0.0
        self.detection_history = []
        self.alert_count       = 0
        self.session_start     = time.time()
        self.is_night_mode     = False

        print(f"Loading model: {MODEL_PATH}")
        if not os.path.exists(MODEL_PATH):
            print(f"ERROR: Model not found at {MODEL_PATH}")
            sys.exit(1)
        try:
            self.model = YOLO(MODEL_PATH)
            print("Model loaded successfully")
        except Exception as e:
            print(f"ERROR loading model: {e}")
            sys.exit(1)

        self._build_ui()

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.cap.isOpened():
            print("ERROR: Cannot open camera!")
            sys.exit(1)
        print("Camera opened successfully")

        self.protocol("WM_DELETE_WINDOW", self.stop_app)
        self.update_frame()

    # ------------------------------------------------------------------
    def _build_ui(self):
        self.title("Driver Safety System")
        self.geometry("1100x900")
        self.configure(fg_color=COLORS["bg"])
        self.resizable(True, True)
        self.minsize(900, 700)

        # Header
        header = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=0, height=70)
        header.pack(fill="x")
        header.pack_propagate(False)

        ctk.CTkLabel(header, text="🚗  DRIVER SAFETY SYSTEM",font=("Segoe UI", 22, "bold"),text_color="#FFFFFF").pack(side="left", padx=30, pady=15)

        # Night mode indicator في الـ header
        self.night_indicator = ctk.CTkLabel(header, text="",font=("Segoe UI", 13),text_color="#4499FF")
        self.night_indicator.pack(side="right", padx=10)

        self.session_label = ctk.CTkLabel(header, text="⏱  00:00:00",font=("Courier New", 16, "bold"),text_color="#888888")
        self.session_label.pack(side="right", padx=20)

        # Main layout
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=15, pady=10)
        content.columnconfigure(0, weight=3)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)

        # Video panel
        video_panel = ctk.CTkFrame(content, fg_color=COLORS["card"],
                                   corner_radius=16, border_width=2,
                                   border_color=COLORS["border"])
        video_panel.grid(row=0, column=0, padx=(0, 8), sticky="nsew")

        self.video_label = ctk.CTkLabel(video_panel, text="", fg_color="transparent")
        self.video_label.pack(fill="both", expand=True, padx=8, pady=8)

        self.fps_label = ctk.CTkLabel(video_panel, text="FPS: --",
                                      font=("Courier New", 12),
                                      text_color="#555577")
        self.fps_label.pack(side="bottom", anchor="e", padx=10, pady=4)

        # Side panel
        side = ctk.CTkFrame(content, fg_color="transparent")
        side.grid(row=0, column=1, padx=(8, 0), sticky="nsew")
        side.rowconfigure((0, 1, 2, 3, 4, 5), weight=1)

        # Status card
        self.status_card = ctk.CTkFrame(side, fg_color=COLORS["card"],
                                        corner_radius=16, border_width=2,
                                        border_color="#00FF88")
        self.status_card.grid(row=0, column=0, sticky="nsew", pady=(0, 8))

        self.status_icon = ctk.CTkLabel(self.status_card, text="✅",
                                        font=("Segoe UI Emoji", 40))
        self.status_icon.pack(pady=(16, 4))

        self.status_label = ctk.CTkLabel(self.status_card, text="SAFE",
                                         font=("Segoe UI", 22, "bold"),
                                         text_color=COLORS["safe"]["hex"])
        self.status_label.pack()

        self.status_sub = ctk.CTkLabel(self.status_card, text="Driver is alert",
                                       font=("Segoe UI", 13), text_color="#666688")
        self.status_sub.pack(pady=(2, 16))

        # Timer card
        timer_card = ctk.CTkFrame(side, fg_color=COLORS["card"],
                                  corner_radius=16, border_width=2,
                                  border_color=COLORS["border"])
        timer_card.grid(row=1, column=0, sticky="nsew", pady=(0, 8))

        ctk.CTkLabel(timer_card, text="⏳  Drowsiness Duration",
                     font=("Segoe UI", 12), text_color="#666688").pack(pady=(14, 2))

        self.timer_label = ctk.CTkLabel(timer_card, text="0.0 s",
                                        font=("Courier New", 28, "bold"),
                                        text_color="#FFFFFF")
        self.timer_label.pack()

        self.timer_bar = ctk.CTkProgressBar(timer_card, height=8, corner_radius=4,
                                            progress_color=COLORS["safe"]["hex"])
        self.timer_bar.pack(fill="x", padx=16, pady=(6, 14))
        self.timer_bar.set(0)

        # Stats card
        stats_card = ctk.CTkFrame(side, fg_color=COLORS["card"],
                                  corner_radius=16, border_width=2,
                                  border_color=COLORS["border"])
        stats_card.grid(row=2, column=0, sticky="nsew", pady=(0, 8))

        ctk.CTkLabel(stats_card, text="📊  Session Statistics",
                     font=("Segoe UI", 12), text_color="#666688").pack(pady=(14, 8))

        self.alerts_label = ctk.CTkLabel(stats_card, text="Alerts: 0",
                                         font=("Segoe UI", 14), text_color="#FFFFFF")
        self.alerts_label.pack()

        self.confidence_label = ctk.CTkLabel(stats_card, text="Confidence: --%",
                                             font=("Segoe UI", 14), text_color="#888888")
        self.confidence_label.pack(pady=(4, 14))

        # Night Vision card (جديد)
        self.night_card = ctk.CTkFrame(side, fg_color=COLORS["card"],
                                       corner_radius=16, border_width=2,
                                       border_color=COLORS["border"])
        self.night_card.grid(row=3, column=0, sticky="nsew", pady=(0, 8))

        ctk.CTkLabel(self.night_card, text="🌙  Night Vision",
                     font=("Segoe UI", 12), text_color="#666688").pack(pady=(14, 4))

        self.night_status_label = ctk.CTkLabel(self.night_card,
                                               text="OFF  —  Good Lighting",
                                               font=("Segoe UI", 12, "bold"),
                                               text_color="#444466")
        self.night_status_label.pack()

        self.brightness_label = ctk.CTkLabel(self.night_card, text="Brightness: --",
                                             font=("Segoe UI", 11),
                                             text_color="#555577")
        self.brightness_label.pack(pady=(2, 14))

        # Alarm card
        alarm_card = ctk.CTkFrame(side, fg_color=COLORS["card"],
                                  corner_radius=16, border_width=2,
                                  border_color=COLORS["border"])
        alarm_card.grid(row=4, column=0, sticky="nsew", pady=(0, 8))

        ctk.CTkLabel(alarm_card, text="🔔  Alarm",
                     font=("Segoe UI", 12), text_color="#666688").pack(pady=(14, 6))

        self.alarm_status = ctk.CTkLabel(alarm_card, text="Silent",
                                         font=("Segoe UI", 16, "bold"),
                                         text_color="#444466")
        self.alarm_status.pack()

        self.btn_silence = ctk.CTkButton(alarm_card, text="🔇  Silence Alarm",
                                         command=self.silence_alarm,
                                         fg_color="#1A1A3A", hover_color="#2A2A5A",
                                         text_color="#888888", height=35,
                                         corner_radius=8, font=("Segoe UI", 13))
        self.btn_silence.pack(padx=12, pady=(6, 14), fill="x")

        # Quit button
        self.btn_quit = ctk.CTkButton(side, text="⛔  Stop System",
                                      command=self.stop_app,
                                      fg_color="#3A0000", hover_color="#660000",
                                      text_color="#FF6666", height=45,
                                      corner_radius=12, font=("Segoe UI", 15, "bold"))
        self.btn_quit.grid(row=5, column=0, sticky="ew")

    # ------------------------------------------------------------------
    def _smooth_detection(self, is_drowsy: bool, confidence: float):
        self.detection_history.append((is_drowsy, confidence))
        if len(self.detection_history) > SMOOTHING_WINDOW:
            self.detection_history.pop(0)

        drowsy_count = sum(1 for d, _ in self.detection_history if d)
        avg_conf     = sum(c for _, c in self.detection_history) / len(self.detection_history)
        smoothed     = drowsy_count >= (len(self.detection_history) * DROWSY_RATIO)
        return smoothed, avg_conf

    # ------------------------------------------------------------------
    def update_frame(self):
        if not self.is_running:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.after(30, self.update_frame)
            return

        self.frame_count += 1

        # FPS
        self.fps_counter += 1
        now = time.time()
        if now - self.fps_time >= 1.0:
            self.current_fps = self.fps_counter / (now - self.fps_time)
            self.fps_counter = 0
            self.fps_time    = now

        # ===== NIGHT VISION =====
        # نحسب الإضاءة من الفريم الأصلي عشان نعرضها في الـ UI
        hsv                = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        current_brightness = hsv[:, :, 2].mean()

        # نحسّن الفريم لو الإضاءة منخفضة
        enhanced_frame, self.is_night_mode = enhance_night_frame(frame)

        # ===== YOLO على الفريم المحسّن =====
        results    = self.model(enhanced_frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
        raw_drowsy = False
        raw_conf   = 0.0

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                label  = CLASS_MAP.get(cls_id, "Unknown")
                color  = COLORS["safe"]["bgr"] if label == "Alert" else COLORS["danger"]["bgr"]

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(enhanced_frame, (x1, y1), (x2, y2), color, 3)

                text = f"{label}  {conf:.0%}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)
                cv2.rectangle(enhanced_frame,
                              (x1, y1 - th - 14), (x1 + tw + 10, y1), color, -1)
                cv2.putText(enhanced_frame, text, (x1 + 5, y1 - 6),
                            cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 0), 2)

                if label == "Drowsy" and conf > raw_conf:
                    raw_drowsy = True
                    raw_conf   = conf

        # نكتب NIGHT MODE على الفريم لو مفعّل
        if self.is_night_mode:
            cv2.putText(enhanced_frame, "NIGHT MODE ON",
                        (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.8,
                        (100, 200, 255), 2)

        # Smooth
        is_drowsy, avg_conf = self._smooth_detection(raw_drowsy, raw_conf)

        # Timing
        elapsed = 0.0
        if is_drowsy:
            if self.drowsy_start_time is None:
                self.drowsy_start_time = time.time()
                self.alert_count += 1
            elapsed = time.time() - self.drowsy_start_time
        else:
            if self.drowsy_start_time is not None:
                self.silence_alarm()
            self.drowsy_start_time = None

        self._update_ui(is_drowsy, elapsed, avg_conf, current_brightness)

        # Trigger alarm
        if is_drowsy and elapsed >= THRESHOLD_ALARM and not self.alarm_active:
            self.alarm_active = True
            threading.Thread(target=play_alarm_sound, daemon=True).start()

        # Red flash overlay
        if is_drowsy:
            alpha   = 0.15 * abs(math.sin(time.time() * 3))
            overlay = enhanced_frame.copy()
            cv2.rectangle(overlay, (0, 0),
                          (enhanced_frame.shape[1], enhanced_frame.shape[0]),
                          (0, 0, 255), -1)
            cv2.addWeighted(overlay, alpha, enhanced_frame, 1 - alpha, 0, enhanced_frame)

        # Resize & display الفريم المحسّن
        target_w = max(600, self.video_label.winfo_width()  - 16)
        target_h = max(400, self.video_label.winfo_height() - 16)
        h, w     = enhanced_frame.shape[:2]
        scale    = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        img    = Image.fromarray(
                     cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB)
                 ).resize((new_w, new_h), Image.LANCZOS)
        img_tk = ImageTk.PhotoImage(image=img)
        self.video_label.configure(image=img_tk)
        self.video_label.image = img_tk

        self.fps_label.configure(text=f"FPS: {self.current_fps:.1f}")

        sess = int(time.time() - self.session_start)
        self.session_label.configure(
            text=f"⏱  {sess//3600:02}:{(sess%3600)//60:02}:{sess%60:02}")

        self.after(10, self.update_frame)

    # ------------------------------------------------------------------
    def _update_ui(self, is_drowsy: bool, elapsed: float, conf: float,
                   brightness: float = 255.0):
        # Status
        if not is_drowsy:
            self.status_card.configure(border_color=COLORS["safe"]["hex"])
            self.status_icon.configure(text="✅")
            self.status_label.configure(text="SAFE",  text_color=COLORS["safe"]["hex"])
            self.status_sub.configure(text="Driver is alert")
            self.timer_label.configure(text="0.0 s", text_color="#FFFFFF")
            self.timer_bar.configure(progress_color=COLORS["safe"]["hex"])
            self.timer_bar.set(0)

        elif elapsed < THRESHOLD_WARN:
            self.status_card.configure(border_color=COLORS["warning"]["hex"])
            self.status_icon.configure(text="👀")
            self.status_label.configure(text="WATCH", text_color=COLORS["warning"]["hex"])
            self.status_sub.configure(text="Monitoring...")
            self.timer_label.configure(text=f"{elapsed:.1f} s",
                                       text_color=COLORS["warning"]["hex"])
            self.timer_bar.configure(progress_color=COLORS["warning"]["hex"])
            self.timer_bar.set(min(elapsed / THRESHOLD_ALARM, 1.0))

        elif elapsed < THRESHOLD_ALARM:
            self.status_card.configure(border_color=COLORS["danger"]["hex"])
            self.status_icon.configure(text="⚠️")
            self.status_label.configure(text="WARNING", text_color=COLORS["danger"]["hex"])
            self.status_sub.configure(text="Drowsiness detected!")
            self.timer_label.configure(text=f"{elapsed:.1f} s",
                                       text_color=COLORS["danger"]["hex"])
            self.timer_bar.configure(progress_color="#FF8800")
            self.timer_bar.set(min(elapsed / THRESHOLD_ALARM, 1.0))

        else:
            self.status_card.configure(border_color=COLORS["danger"]["hex"])
            self.status_icon.configure(text="🚨")
            self.status_label.configure(text="DANGER!", text_color=COLORS["danger"]["hex"])
            self.status_sub.configure(text="⚠️  Pull over immediately!")
            self.timer_label.configure(text=f"{elapsed:.1f} s",
                                       text_color=COLORS["danger"]["hex"])
            self.timer_bar.configure(progress_color=COLORS["danger"]["hex"])
            self.timer_bar.set(1.0)

        self.alerts_label.configure(text=f"Alerts: {self.alert_count}")
        if conf > 0:
            self.confidence_label.configure(text=f"Confidence: {conf:.0%}")

        # ===== Night Vision UI =====
        if self.is_night_mode:
            self.night_card.configure(border_color="#4488FF")
            self.night_status_label.configure(
                text="ON  —  Enhancement Active",
                text_color="#4499FF"
            )
            self.night_indicator.configure(text="🌙  NIGHT MODE")
        else:
            self.night_card.configure(border_color=COLORS["border"])
            self.night_status_label.configure(
                text="OFF  —  Good Lighting",
                text_color="#444466"
            )
            self.night_indicator.configure(text="")

        self.brightness_label.configure(
            text=f"Brightness: {int(brightness)} / 255"
        )

        # Alarm
        if self.alarm_active:
            self.alarm_status.configure(text="🔔  Ringing...",
                                        text_color=COLORS["danger"]["hex"])
            self.btn_silence.configure(fg_color="#3A0A0A", hover_color="#5A1010",
                                       text_color="#FF6666")
        else:
            self.alarm_status.configure(text="Silent", text_color="#444466")
            self.btn_silence.configure(fg_color="#1A1A3A", hover_color="#2A2A5A",text_color="#888888")

    # ------------------------------------------------------------------
    def silence_alarm(self):
        if self.alarm_active:
            self.alarm_active = False
            stop_alarm_sound()

    def stop_app(self):
        self.is_running = False
        self.silence_alarm()
        if self.cap.isOpened():
            self.cap.release()
        pygame.mixer.quit()
        self.destroy()


# ==================== ENTRY POINT ====================
if __name__ == "__main__":
    print("=" * 55)
    print("   Driver Safety System  —  with Night Vision")
    print("=" * 55)
    print(f"   Model              : {MODEL_PATH}")
    print(f"   Alarm              : {ALARM_PATH}")
    print("-" * 55)
    print(f"   Confidence         : {CONFIDENCE_THRESHOLD:.0%}")
    print(f"   Smoothing Window   : {SMOOTHING_WINDOW} frames")
    print(f"   Drowsy Ratio       : {DROWSY_RATIO:.0%}")
    print(f"   Warn  Threshold    : {THRESHOLD_WARN}s")
    print(f"   Alarm Threshold    : {THRESHOLD_ALARM}s")
    print("-" * 55)
    print(f"   Night Mode Below   : brightness < {NIGHT_BRIGHTNESS_THRESHOLD}")
    print(f"   CLAHE Clip Limit   : {CLAHE_CLIP_LIMIT}")
    print("=" * 55)
    app = DrowsinessApp()
    app.mainloop()