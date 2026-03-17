import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque
import time
import threading

# ── Config ─────────────────────────────────────────────────────────────────────
DOWN_THRES        = 110
UP_THRES          = 170
ANGLE_HISTORY_LEN = 10
MIN_VISIBILITY    = 0.5
HORIZ_SCALE       = 0.8
JOINT_RADIUS      = 5
SYMMETRY_WARN_DEG = 15

# ★ Performance knobs
INFER_WIDTH       = 480    # width to downscale to before sending to MediaPipe
PROCESS_EVERY_N   = 2      # only run pose detection every N frames

# ── State ──────────────────────────────────────────────────────────────────────
pushups       = 0
stage         = "None"
angle_history = deque(maxlen=ANGLE_HISTORY_LEN)
rep_times     = deque(maxlen=5)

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

def landmarks_visible(landmarks, indices, min_vis=MIN_VISIBILITY):
    return all(landmarks[i].visibility > min_vis for i in indices)

def reps_per_minute(rep_times):
    if len(rep_times) < 2:
        return 0.0
    elapsed = rep_times[-1] - rep_times[0]
    return 0.0 if elapsed <= 0 else (len(rep_times) - 1) / elapsed * 60.0


# ── Threaded camera reader ─────────────────────────────────────────────────────
# Reads frames in a background thread so the main loop never blocks on cap.read()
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
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

cam          = CameraStream(0)
frame_index  = 0
last_results = None   # reuse pose results on skipped frames

# ── Main loop ──────────────────────────────────────────────────────────────────
with vision.PoseLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cam.read()
        if not ret or frame is None:
            continue

        timestamp_ms = int(frame_index * (1000.0 / cam.fps))
        frame_index += 1

        # ★ Only run inference every N frames
        if frame_index % PROCESS_EVERY_N == 0:
            # ★ Downscale before sending to MediaPipe
            infer_h  = int(frame.shape[0] * INFER_WIDTH / frame.shape[1])
            small    = cv2.resize(frame, (INFER_WIDTH, infer_h),
                                  interpolation=cv2.INTER_LINEAR)
            rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small)
            last_results = landmarker.detect_for_video(mp_image, timestamp_ms)

        results = last_results
        h, w, _ = frame.shape

        if results and results.pose_landmarks:
            landmarks = results.pose_landmarks[0]

            if landmarks_visible(landmarks, [11, 12, 13, 14, 15, 16]):
                l_sh = get_coords(landmarks, 11)
                l_el = get_coords(landmarks, 13)
                l_wr = get_coords(landmarks, 15)
                r_sh = get_coords(landmarks, 12)
                r_el = get_coords(landmarks, 14)
                r_wr = get_coords(landmarks, 16)
                nose = get_coords(landmarks, 0)

                angle_l = calculate_angle(l_sh, l_el, l_wr)
                angle_r = calculate_angle(r_sh, r_el, r_wr)
                angle_history.append((angle_l + angle_r) / 2)
                avg_angle = float(np.mean(angle_history))

                asymmetric      = abs(angle_l - angle_r) > SYMMETRY_WARN_DEG
                shoulder_y      = (l_sh[1] + r_sh[1]) / 2
                shoulder_width  = abs(l_sh[0] - r_sh[0])
                body_horizontal = abs(nose[1] - shoulder_y) < shoulder_width * HORIZ_SCALE

                if not body_horizontal:
                    cv2.putText(frame, "GET INTO PUSHUP POSITION",
                                (10, 110), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 0, 255), 2)
                else:
                    if avg_angle < DOWN_THRES:
                        stage = "DOWN"
                    if avg_angle > UP_THRES and stage == "DOWN":
                        stage = "UP"
                        pushups += 1
                        rep_times.append(time.time())

                    for (s_idx, e_idx) in POSE_CONNECTIONS:
                        s_lm, e_lm = landmarks[s_idx], landmarks[e_idx]
                        if (s_lm.visibility > MIN_VISIBILITY
                                and e_lm.visibility > MIN_VISIBILITY):
                            c1 = (int(s_lm.x * w), int(s_lm.y * h))
                            c2 = (int(e_lm.x * w), int(e_lm.y * h))
                            cv2.line(frame, c1, c2, (255, 255, 255), 2)

                    for idx in DRAWN_JOINTS:
                        lm = landmarks[idx]
                        if lm.visibility > MIN_VISIBILITY:
                            cv2.circle(frame,
                                       (int(lm.x * w), int(lm.y * h)),
                                       JOINT_RADIUS, (0, 255, 0), -1)

                    cv2.putText(frame, f"{int(avg_angle)}\xb0",
                                (int(l_el[0] * w), int(l_el[1] * h) - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    if asymmetric:
                        cv2.putText(frame, "UNEVEN ARMS",
                                    (10, 140), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.65, (0, 100, 255), 2)

        # ── HUD ────────────────────────────────────────────────────────────────
        cv2.rectangle(frame, (0, 0), (240, 100), (0, 0, 0), -1)
        cv2.putText(frame, f'REPS: {pushups}',
                    (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        stage_col = ((0, 255, 0)   if stage == "UP"   else
                     (0, 140, 255) if stage == "DOWN" else
                     (200, 200, 200))
        cv2.putText(frame, f'STAGE: {stage}',
                    (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.75, stage_col, 2)
        rpm = reps_per_minute(rep_times)
        if rpm > 0:
            cv2.putText(frame, f'{rpm:.1f} reps/min',
                        (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow('Pushup Counter', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

cam.release()
cv2.destroyAllWindows()