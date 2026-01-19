"""
utils_enhanced.py
Feature extraction utilities for fatigue detection
Includes talking detection to avoid false positives
"""

import cv2
import numpy as np
import mediapipe as mp
import dlib
from collections import deque

# backend selection
BACKEND = "mediapipe"  # can be "mediapipe" or "dlib"

# mediapipe setup
mp_face_mesh = mp.solutions.face_mesh
mp_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# dlib setup (optional)
detector = dlib.get_frontal_face_detector()

# quality thresholds
MIN_IOW_PIXELS = 40
MIN_IOW_FRACTION = 0.10


class FeatureExtractor:
    """
    Tracks fatigue features from video frames.
    Handles blink detection, yawn detection, PERCLOS calculation.
    Also detects talking to avoid counting speech as yawning.
    """
    
    def __init__(self, fps=30.0, smooth_k=7):
        self.fps = float(fps or 30.0)
        self.smooth_k = max(3, int(smooth_k))
        
        # EAR calibration
        self.warmup_samples = 120
        self._calib_ears = []
        self.ear_close_thresh = 0.20
        self.ear_open_thresh = 0.25
        
        # MAR calibration
        self._calib_mars = []
        self.mar_open_thresh = 0.12
        self.mar_yawn_thresh = 0.42  # minimum for yawn
        self.mar_yawn_min_duration = 1.2  # seconds
        self.mar_yawn_refractory = 2.0  # seconds between yawns
        
        # histories
        self.ear_hist = deque()
        self.mar_hist = deque()
        
        # blink state machine
        self.eye_closed = False
        self.segment_start_t = None
        self.min_closed_sec = 0.15
        self.refractory_sec = 0.35
        self.last_blink_t = -1e9
        self.blink_ts = deque()
        
        # debounce for closed state
        self._pending_closed_t = None
        self._pending_active = False
        
        # yawn tracking
        self.mouth_open_state = False
        self._open_segment_start = None
        self._open_segment_peak = 0.0
        self.last_yawn_t = -1e9
        self.yawn_ts = deque()
        
        # perclos
        self.perclos_win_sec = 60.0
        self._last_t = None
        self.t_first_valid = None
        self.closed_events = deque()
        self.closed_events.append((0.0, 0))
        
        # talking detection
        self.talking_detected = False
        self._talking_cooldown_until = -1e9
        self._mar_buffer = deque(maxlen=15)
    
    def _smooth_last(self, arr):
        if not arr:
            return 0.0
        med3 = float(np.median(arr[-3:])) if len(arr) >= 3 else float(arr[-1])
        k = min(self.smooth_k, len(arr))
        tail = float(np.mean(arr[-k:])) if k > 0 else med3
        return 0.5 * med3 + 0.5 * tail
    
    def _prune_old(self, dq, cutoff):
        while dq and dq[0][0] < cutoff:
            dq.popleft()
    
    def _effective_window_sec(self, t_now, default_win):
        if self.t_first_valid is None:
            return default_win
        elapsed = max(0.0, t_now - self.t_first_valid)
        return max(1e-3, min(default_win, elapsed))
    
    def _compute_perclos(self, t_now, win_sec=None):
        T = self.perclos_win_sec if win_sec is None else float(win_sec)
        L = self._effective_window_sec(t_now, T)
        
        if not self.closed_events:
            return 0.0
        
        win_start = t_now - L
        events = list(self.closed_events)
        clipped = []
        
        i = 0
        while i + 1 < len(events) and events[i + 1][0] <= win_start:
            i += 1
        
        start_flag = events[i][1] if events[i][0] <= win_start else events[0][1]
        clipped.append((win_start, start_flag))
        
        for et, ef in events:
            if win_start < et < t_now:
                clipped.append((et, ef))
        
        last_flag = events[-1][1] if events[-1][0] <= t_now else start_flag
        clipped.append((t_now, last_flag))
        
        closed_time = 0.0
        for j in range(len(clipped) - 1):
            dt = clipped[j + 1][0] - clipped[j][0]
            if clipped[j][1] == 1:
                closed_time += max(0.0, dt)
        
        return float(np.clip(closed_time / L, 0.0, 1.0))
    
    def _detect_talking(self, mar_now, t_now):
        """
        Detect if person is talking based on mouth movement patterns.
        Talking = rapid fluctuating MAR in speech range, not yawn range.
        """
        self._mar_buffer.append((t_now, mar_now))
        
        if len(self._mar_buffer) < 10:
            if t_now < self._talking_cooldown_until:
                return True
            return False
        
        recent = [m for _, m in self._mar_buffer]
        mar_std = float(np.std(recent))
        mar_mean = float(np.mean(recent))
        mar_max = float(np.max(recent))
        
        # speech has rapid up/down movement
        high_variance = mar_std > 0.015
        
        # speech range: active but not extreme open
        in_speech_range = (0.10 < mar_mean < 0.42) and (mar_max < self.mar_yawn_thresh)
        
        # choppiness = lots of direction changes
        if len(recent) >= 5:
            diffs = np.diff(recent)
            sign_changes = np.sum(np.diff(np.sign(diffs)) != 0)
            choppy = sign_changes >= 3
        else:
            choppy = False
        
        is_talking = high_variance and in_speech_range and choppy
        
        if is_talking:
            self._talking_cooldown_until = t_now + 1.5
            return True
        
        if t_now < self._talking_cooldown_until:
            return True
        
        return False
    
    def update(self, ear, mar, t_video):
        if self._last_t is not None:
            dt = max(1e-3, t_video - self._last_t)
        else:
            dt = 1.0 / self.fps
        self._last_t = t_video
        
        if self.t_first_valid is None:
            self.t_first_valid = t_video
        
        min_closed = max(self.min_closed_sec, 1.5 * dt)
        refractory = max(self.refractory_sec, 2.5 * dt)
        
        # EAR calibration
        if len(self._calib_ears) < self.warmup_samples and ear > 0:
            self._calib_ears.append(float(ear))
            baseline = float(np.median(self._calib_ears))
            self.ear_close_thresh = max(0.12, min(0.28, baseline * 0.68))
            self.ear_open_thresh = self.ear_close_thresh + 0.045
        
        # MAR calibration
        if len(self._calib_mars) < self.warmup_samples and mar > 0:
            self._calib_mars.append(float(mar))
            mar_base = float(np.median(self._calib_mars))
            self.mar_open_thresh = float(np.clip(mar_base * 2.5, 0.15, 0.35))
            self.mar_yawn_thresh = 0.42
        
        # update histories
        self.ear_hist.append((t_video, float(ear)))
        self.mar_hist.append((t_video, float(mar)))
        self._prune_old(self.ear_hist, t_video - 65.0)
        self._prune_old(self.mar_hist, t_video - 65.0)
        
        ear_sm = self._smooth_last([v for _, v in self.ear_hist])
        mar_sm = self._smooth_last([v for _, v in self.mar_hist])
        
        # detect talking before yawn logic
        self.talking_detected = self._detect_talking(mar_sm, t_video)
        
        # blink detection with debounce
        if not self.eye_closed:
            if ear_sm < self.ear_close_thresh:
                if not self._pending_active:
                    self._pending_active = True
                    self._pending_closed_t = t_video
            else:
                self._pending_active = False
                self._pending_closed_t = None
            
            if self._pending_active and (t_video - self._pending_closed_t) >= min_closed:
                self.eye_closed = True
                self.segment_start_t = self._pending_closed_t
                self.closed_events.append((self.segment_start_t, 1))
                self._pending_active = False
                self._pending_closed_t = None
        else:
            if ear_sm > self.ear_open_thresh:
                dur = t_video - (self.segment_start_t or t_video)
                if dur >= min_closed and (t_video - self.last_blink_t) >= refractory:
                    self.blink_ts.append((t_video, 1))
                    self.last_blink_t = t_video
                
                self.eye_closed = False
                self.segment_start_t = None
                self.closed_events.append((t_video, 0))
        
        self._prune_old(self.closed_events, t_video - (self.perclos_win_sec + 0.5))
        self._prune_old(self.blink_ts, t_video - 60.0)
        
        # yawn detection - skip if talking
        if self.talking_detected:
            mouth_open = False
            self._open_segment_start = None
            self._open_segment_peak = 0.0
        else:
            mouth_open = mar_sm > self.mar_open_thresh
        
        if mouth_open:
            if self._open_segment_start is None:
                self._open_segment_start = t_video
                self._open_segment_peak = mar_sm
            else:
                if mar_sm > self._open_segment_peak:
                    self._open_segment_peak = mar_sm
        else:
            if self._open_segment_start is not None:
                open_dur = t_video - self._open_segment_start
                peak = self._open_segment_peak
                
                # yawn requires: long duration, high peak, not talking
                if (open_dur >= self.mar_yawn_min_duration
                    and peak >= self.mar_yawn_thresh
                    and (t_video - self.last_yawn_t) >= self.mar_yawn_refractory
                    and not self.talking_detected):
                    self.yawn_ts.append((t_video, 1))
                    self.last_yawn_t = t_video
            
            self._open_segment_start = None
            self._open_segment_peak = 0.0
        
        self.mouth_open_state = mouth_open
        self._prune_old(self.yawn_ts, t_video - 60.0)
    
    def get_features(self, t_video):
        perclos = self._compute_perclos(t_video, win_sec=self.perclos_win_sec)
        L = self._effective_window_sec(t_video, self.perclos_win_sec)
        
        blink_rate = float(len(self.blink_ts)) * (60.0 / L)
        yawn_freq = float(len(self.yawn_ts)) * (60.0 / L)
        
        blink_rate = float(np.clip(blink_rate, 0.0, 40.0))
        yawn_freq = float(np.clip(yawn_freq, 0.0, 10.0))
        
        mar_now = self.mar_hist[-1][1] if self.mar_hist else 0.0
        
        if self.talking_detected:
            mouth_open_bin = 0
        else:
            if len(self.mar_hist) >= 2:
                mar_prev = self.mar_hist[-2][1]
                if abs(mar_now - mar_prev) < 0.02 and self.mar_open_thresh < mar_now < self.mar_yawn_thresh:
                    mouth_open_bin = 0
                else:
                    mouth_open_bin = 1 if mar_now > self.mar_open_thresh else 0
            else:
                mouth_open_bin = 1 if mar_now > self.mar_open_thresh else 0
        
        return float(perclos), float(blink_rate), float(yawn_freq), int(mouth_open_bin)


def _calc_ear(lm, indices):
    """calculate eye aspect ratio from landmarks"""
    p = np.array([[lm[i].x, lm[i].y] for i in indices], dtype=float)
    A = np.linalg.norm(p[1] - p[5])
    B = np.linalg.norm(p[2] - p[4])
    C = np.linalg.norm(p[0] - p[3])
    return 0.0 if C < 1e-8 else (A + B) / (2.0 * C)


def extract_features(frame, fe=None, dataset_mode=False, t_video=0.0):
    """
    Extract facial features from frame.
    Returns list of tuples: (ear, mar, perclos, blink_rate, yawn_freq, mouth_open)
    """
    feats = []
    
    if BACKEND == "mediapipe":
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mp_mesh.process(rgb)
        
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            
            # EAR calculation
            left_eye = [33, 160, 158, 133, 153, 144]
            right_eye = [362, 385, 387, 263, 373, 380]
            ear_left = _calc_ear(lm, left_eye)
            ear_right = _calc_ear(lm, right_eye)
            ear = (ear_left + ear_right) / 2.0
            
            # MAR calculation
            vert = np.array([[lm[i].x, lm[i].y] for i in [13, 14]], dtype=float)
            horiz = np.array([[lm[i].x, lm[i].y] for i in [78, 308]], dtype=float)
            mar = float(np.linalg.norm(vert[0] - vert[1]) / max(np.linalg.norm(horiz[0] - horiz[1]), 1e-8))
            
            # quality check
            h, w = frame.shape[:2]
            x_left, y_left = lm[33].x * w, lm[33].y * h
            x_right, y_right = lm[263].x * w, lm[263].y * h
            eye_width = abs(x_right - x_left)
            min_width = max(MIN_IOW_PIXELS, MIN_IOW_FRACTION * w)
            
            if fe is not None and eye_width >= min_width:
                fe.update(ear, mar, t_video)
                perclos, blink_rate, yawn_freq, mouth_open = fe.get_features(t_video)
                feats.append((ear, mar, perclos, blink_rate, yawn_freq, mouth_open))
    
    elif BACKEND == "dlib":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = detector(gray, 0)
        for _ in rects:
            pass
    
    return feats