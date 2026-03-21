import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque
import time
import threading
import playsound










# ── Config ─────────────────────────────────────────────────────────────────────
DOWN_THRES        = 70
UP_THRES          = 100
ANGLE_HISTORY_LEN = 10
SYMMETRY_WARN_DEG = 15

# ★ Visibility is naturally lower from above — relaxed thresholds
MIN_VISIBILITY    = 0.3   # was 0.5; top-down scores run lower
MIN_PRESENCE      = 0.5   # used as fallback when visibility is unreliable

# ★ Performance knobs
INFER_WIDTH       = 480
PROCESS_EVERY_N   = 2

# ★ Ceiling-mount flip. -1 = 180°, 0 = vertical only, 1 = horizontal only.
CEILING_FLIP_CODE = -1

# ── State ──────────────────────────────────────────────────────────────────────
pushups       = 0
stage         = "None"
angle_history = deque(maxlen=ANGLE_HISTORY_LEN)
rep_times     = deque(maxlen=5)
angle_history2 = deque(maxlen=ANGLE_HISTORY_LEN)

POSE_CONNECTIONS = (
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 12),
    (11, 23), (12, 24),
    (23, 24),
    (24, 26), (26, 28),
    (23, 25), (25, 27),
)
DRAWN_JOINTS = {11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28}


# ── Helpers ────────────────────────────────────────────────────────────────────
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = (np.arctan2(c[1]-b[1], c[0]-b[0])
             - np.arctan2(a[1]-b[1], a[0]-b[0]))
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180.0 else angle

def get_coords(landmarks, idx):
    return [landmarks[idx].x, landmarks[idx].y]

def landmark_ok(lm):
   
    
    vis = getattr(lm, 'visibility', 0.0) or 0.0
    pre = getattr(lm, 'presence',   0.0) or 0.0
    return vis > MIN_VISIBILITY or pre > MIN_PRESENCE

def landmarks_ok(landmarks, indices):
    return all(landmark_ok(landmarks[i]) for i in indices)


def body_in_pushup_position_topdown(landmarks, frame_w, frame_h):
    
    pts = {}
    for idx in [11, 12, 23, 24]:
        lm = landmarks[idx]
        pts[idx] = np.array([lm.x * frame_w, lm.y * frame_h])

    l_sh, r_sh = pts[11], pts[12]
    l_hp, r_hp = pts[23], pts[24]

    shoulder_mid = (l_sh + r_sh) / 2
    hip_mid      = (l_hp + r_hp) / 2

    shoulder_width = np.linalg.norm(l_sh - r_sh)
    torso_length   = np.linalg.norm(shoulder_mid - hip_mid)

    # Guard against degenerate / all-zero detections
    if shoulder_width < 10 or torso_length < 10:
        return False

    # From above, lying flat: torso_length should exceed shoulder_width.
    # Ratio < 1 usually means standing/sitting; tune 0.6 if needed.
    return torso_length > shoulder_width * 0.6


# ── Threaded camera reader ─────────────────────────────────────────────────────
class CameraStream:
    def __init__(self, src=0):
        self.cap   = cv2.VideoCapture(src)
        self.ret   = False
        self.frame = None
        self.lock  = threading.Lock()
        self._stop = False
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        while not self._stop:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret, self.frame = ret, frame

    def read(self):
        with self.lock:
            return self.ret, (self.frame.copy() if self.frame is not None else None)

    @property
    def fps(self):
        return self.cap.get(cv2.CAP_PROP_FPS) or 30.0

    def release(self):
        self._stop = True
        self.thread.join()
        self.cap.release()


# ── MediaPipe setup ────────────────────────────────────────────────────────────
base_options = python.BaseOptions(model_asset_path='pose_landmarker.task')
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    # ★ Lowered confidence thresholds — top-down poses score lower overall
    min_pose_detection_confidence=0.3,
    min_pose_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)

cam          = CameraStream(0)
frame_index  = 0
last_results = None

# ── Main loop ──────────────────────────────────────────────────────────────────
with vision.PoseLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cam.read()
        if not ret or frame is None:
            continue

        # Correct for ceiling-mount orientation first
        frame = cv2.flip(frame, CEILING_FLIP_CODE)

        timestamp_ms = int(frame_index * (1000.0 / cam.fps))
        frame_index += 1

        if frame_index % PROCESS_EVERY_N == 0:
            infer_h   = int(frame.shape[0] * INFER_WIDTH / frame.shape[1])
            small     = cv2.resize(frame, (INFER_WIDTH, infer_h),
                                   interpolation=cv2.INTER_LINEAR)
            rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small)
            last_results = landmarker.detect_for_video(mp_image, timestamp_ms)

        results = last_results
        h, w, _ = frame.shape

        if results and results.pose_landmarks:
            landmarks = results.pose_landmarks[0]

            # ── Position check (no visibility dependency) ──────────────────
            in_position = body_in_pushup_position_topdown(landmarks, w, h)

            if not in_position:
                cv2.putText(frame, "GET INTO PUSHUP POSITION",
                            (10, 110), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)
            else:
                # ── Angle calc — use relaxed visibility/presence guard ─────
                if landmarks_ok(landmarks, [11, 12, 13, 14, 15, 16]):
                    l_sh = get_coords(landmarks, 11)
                    l_el = get_coords(landmarks, 13)
                    l_wr = get_coords(landmarks, 15)
                    r_sh = get_coords(landmarks, 12)
                    r_el = get_coords(landmarks, 14)
                    r_wr = get_coords(landmarks, 16)
                    l_a = get_coords(landmarks, 27)
                    r_a = get_coords(landmarks, 28)
                    l_k = get_coords(landmarks, 25) 
                    r_k = get_coords(landmarks, 26) 
                    l_h = get_coords(landmarks, 23) 
                    r_h = get_coords(landmarks, 24) 




                    angle_l = calculate_angle(l_sh, l_el, l_wr)
                    angle_r = calculate_angle(r_sh, r_el, r_wr)
                    angle_history.append((angle_l + angle_r) / 2)
                    avg_angle = float(np.mean(angle_history))
                    anglell = calculate_angle(l_a, l_k, l_h)
                    anglerr = calculate_angle(r_a, r_k, r_h)
                    angle_history2.append((anglell + anglerr) / 2)
                    avg_anglel = float(np.mean(angle_history2))

                    if avg_anglel < 178:
                        cv2.putText(frame, "straight leg",
                                    (100, 324), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                    else:
                        if avg_angle < DOWN_THRES:
                            stage = "DOWN"
                        if avg_angle > UP_THRES and stage == "DOWN":
                            stage = "UP"
                            pushups += 1
                            rep_times.append(time.time())

                    cv2.putText(frame, f"{int(avg_angle)}\xb0",
                                (int(l_el[0] * w), int(l_el[1] * h) - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # ── Draw skeleton (relaxed visibility gate) ────────────────
                for (s_idx, e_idx) in POSE_CONNECTIONS:
                    s_lm, e_lm = landmarks[s_idx], landmarks[e_idx]
                    if landmark_ok(s_lm) and landmark_ok(e_lm):
                        c1 = (int(s_lm.x * w), int(s_lm.y * h))
                        c2 = (int(e_lm.x * w), int(e_lm.y * h))
                        cv2.line(frame, c1, c2, (255, 255, 255), 2)

                for idx in DRAWN_JOINTS:
                    lm = landmarks[idx]
                    if landmark_ok(lm):
                        cv2.circle(frame,
                                   (int(lm.x * w), int(lm.y * h)),
                                   5, (0, 255, 0), -1)

        # ── HUD ────────────────────────────────────────────────────────────────
        cv2.rectangle(frame, (0, 0), (240, 100), (0, 0, 0), -1)
        cv2.putText(frame, f'REPS: {pushups}',
                    (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        stage_col = ((0, 255, 0)   if stage == "UP"   else
                     (0, 140, 255) if stage == "DOWN" else
                     (200, 200, 200))
        cv2.putText(frame, f'STAGE: {stage}',
                    (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.75, stage_col, 2)

        cv2.imshow('Pushup Counter', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

cam.release()
cv2.destroyAllWindows()