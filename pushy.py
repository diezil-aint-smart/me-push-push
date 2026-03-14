import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque

# Logic Variables
pushups = 0
stage = "None"
DOWN_THRES = 110
UP_THRES = 170
angle_history = deque(maxlen=10)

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
    a, b, c = np.array(a), np.array(b), np.array(c)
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
        if not ret:
            break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        timestamp = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        results = landmarker.detect_for_video(mp_image, timestamp)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks[0]
            h, w, _ = frame.shape

            def get_coords(idx):
                return [landmarks[idx].x, landmarks[idx].y]

            # Key landmarks
            nose                    = get_coords(0)
            l_sh, l_el, l_wr       = get_coords(11), get_coords(13), get_coords(15)
            r_sh, r_el, r_wr       = get_coords(12), get_coords(14), get_coords(16)

            # Arm angles
            angle_l = calculate_angle(l_sh, l_el, l_wr)
            angle_r = calculate_angle(r_sh, r_el, r_wr)
            angle_history.append((angle_l + angle_r) / 2)
            avg_angle = np.mean(angle_history)

            # ✅ Front-view body orientation check:
            # When horizontal (pushup position), nose Y ≈ shoulder Y in the frame.
            # When standing, nose Y is much smaller (higher up) than shoulder Y.
            shoulder_y = (l_sh[1] + r_sh[1]) / 2
            nose_y = nose[1]
            body_horizontal = abs(nose_y - shoulder_y) < 0.2  # tunable threshold

            if not body_horizontal:
                cv2.putText(frame, "GET INTO PUSHUP POSITION", (10, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                # Count reps
                if avg_angle < DOWN_THRES:
                    stage = "DOWN"
                if avg_angle > UP_THRES and stage == "DOWN":
                    stage = "UP"
                    pushups += 1

                # Draw skeleton
                for connection in POSE_CONNECTIONS:
                    start = landmarks[connection[0]]
                    end   = landmarks[connection[1]]
                    c1 = (int(start.x * w), int(start.y * h))
                    c2 = (int(end.x * w), int(end.y * h))
                    cv2.line(frame, c1, c2, (255, 255, 255), 2)

                for lm in [landmarks[i] for i in [11, 12, 13, 14, 15, 16]]:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

                cv2.putText(frame, f"{int(avg_angle)} deg",
                            (int(l_el[0]*w), int(l_el[1]*h - 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # UI overlay
        cv2.rectangle(frame, (0, 0), (220, 80), (0, 0, 0), -1)
        cv2.putText(frame, f'REPS: {pushups}', (10, 30), 1, 2, (255, 255, 255), 2)
        stage_col = (0, 255, 0) if stage == "UP" else (0, 140, 255) if stage == "DOWN" else (200, 200, 200)
        cv2.putText(frame, f'STAGE: {stage}', (10, 65), 1, 1.5, stage_col, 2)

        cv2.imshow('Pushup Counter', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()