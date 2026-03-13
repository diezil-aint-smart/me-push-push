import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque
import time
import winsound

hour= 18
mini = 14

#while True:
    #current_time = time.localtime()
    #if current_time.tm_hour == hour and current_time.tm_min == mini:
       # winsound.PlaySound('alarm.wav', winsound.SND_FILENAME)
       # break
    #time.sleep(30)





# Logic Variables
pushups = 0
stage = "None"
DOWN_THRES = 110
UP_THRES = 170
angle_history = deque(maxlen=10)  # smoothing buffer

POSE_CONNECTIONS = (
    (11, 13), (13, 15),  # Left arm
    (12, 14), (14, 16),  # Right arm
    (11, 12),            # Shoulders
    (11, 23), (12, 24),  # Torso sides
    (23, 24),            # Hips
    (24, 26), (26, 28),
    (23, 25), (25, 27),
)


def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180.0 else angle


base_options = python.BaseOptions(model_asset_path='pose_landmarker.task')
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

with vision.PoseLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        timestamp = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        results = landmarker.detect_for_video(mp_image, timestamp)

        body_horizontal = False
        knees_straight = False

        if results.pose_landmarks:
            landmarks = results.pose_landmarks[0]
            h, w, _ = frame.shape

            def get_coords(idx):
                return [landmarks[idx].x, landmarks[idx].y]

            l_sh, l_el, l_wr = get_coords(11), get_coords(13), get_coords(15)
            r_sh, r_el, r_wr = get_coords(12), get_coords(14), get_coords(16)
            r_h, r_k, r_a = get_coords(24), get_coords(26), get_coords(28)
            l_h, l_k, l_a = get_coords(23), get_coords(25), get_coords(27)

            # Angles
            angle_l = calculate_angle(l_sh, l_el, l_wr)
            angle_r = calculate_angle(r_sh, r_el, r_wr)
            angle_history.append((angle_l + angle_r) / 2)
            avg_angle = np.mean(angle_history)  # smoothed

            angle_rl = calculate_angle(r_h, r_k, r_a)
            angle_l1 = calculate_angle(l_h, l_k, l_a)
            knees_straight = (angle_l1 + angle_rl) / 2 > 130

            shoulder_y = (l_sh[1] + r_sh[1]) / 2
            hip_y = (l_h[1] + r_h[1]) / 2
            body_horizontal = abs(shoulder_y - hip_y) < 0.2




        # Pushup logic — BUG FIX: warning now shows when knees are NOT straight
        if not body_horizontal:
            if not knees_straight:
                cv2.putText(frame, "KEEP LEGS STRAIGHT", (10, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "LOWER YOUR BODY", (10, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            if avg_angle < DOWN_THRES:
                stage = "DOWN"
            if avg_angle > UP_THRES and stage == "DOWN":
                stage = "UP"
                pushups += 1

            # Draw skeleton
            for connection in POSE_CONNECTIONS:
                start = landmarks[connection[0]]
                end = landmarks[connection[1]]
                c1 = (int(start.x * w), int(start.y * h))
                c2 = (int(end.x * w), int(end.y * h))
                cv2.line(frame, c1, c2, (255, 255, 255), 2)

            for lm in [landmarks[i] for i in [11,12,13,14,15,16]]:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

            cv2.putText(frame, f"{int(avg_angle)} deg",
                        (int(l_el[0]*w), int(l_el[1]*h - 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # UI
        cv2.rectangle(frame, (0, 0), (220, 80), (0, 0, 0), -1)
        cv2.putText(frame, f'REPS: {pushups}', (10, 30), 1, 2, (255, 255, 255), 2)
        stage_col = (0, 255, 0) if stage == "UP" else (0, 140, 255) if stage == "DOWN" else (200, 200, 200)
        cv2.putText(frame, f'STAGE: {stage}', (10, 65), 1, 1.5, stage_col, 2)

        cv2.imshow('Pushup Counter', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()