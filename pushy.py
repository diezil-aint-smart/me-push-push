
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions

mp_drawing = vision.drawing_utils

pushups = 0
stage = None
DOWN_THRES = 90
UP_THRES = 180

def calculate_angle(a,b,c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360-angle
        
    return angle 

cap = cv2.VideoCapture(0)
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='pose_landmarker.task'),
    running_mode=vision.RunningMode.IMAGE,
    min_pose_detection_confidence=0.55,
    min_pose_presence_confidence=0.5
)
with PoseLandmarker.create_from_options(options) as pose:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No frame received")
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        results = pose.detect(mp_image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        try:
            if results.pose_landmarks:
                landmarks = results.pose_landmarks[0]
                
                shoulder = [landmarks[vision.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[vision.PoseLandmark.LEFT_SHOULDER.value].y]
                elbow = [landmarks[vision.PoseLandmark.LEFT_ELBOW.value].x, landmarks[vision.PoseLandmark.LEFT_ELBOW.value].y]
                wrist = [landmarks[vision.PoseLandmark.LEFT_WRIST.value].x, landmarks[vision.PoseLandmark.LEFT_WRIST.value].y]

                rshoulder = [landmarks[vision.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[vision.PoseLandmark.RIGHT_SHOULDER.value].y]
                relbow = [landmarks[vision.PoseLandmark.RIGHT_ELBOW.value].x, landmarks[vision.PoseLandmark.RIGHT_ELBOW.value].y]
                rwrist = [landmarks[vision.PoseLandmark.RIGHT_WRIST.value].x, landmarks[vision.PoseLandmark.RIGHT_WRIST.value].y]
            rwrist = [landmarks[vision.PoseLandmark.RIGHT_WRIST.value].x, landmarks[vision.PoseLandmark.RIGHT_WRIST.value].y]
            
            angle = calculate_angle(shoulder, elbow, wrist)
            angle2 = calculate_angle(rshoulder, relbow, rwrist)

            avg_angle = (angle + angle2) / 2
            if avg_angle < DOWN_THRES:
                stage = "bottom"
            if avg_angle > UP_THRES and stage == "bottom":
                pushups += 1
                stage = "top"

            h, w = image.shape[:2]
            elbow_coord = tuple(np.multiply(elbow, [w, h]).astype(int))
            cv2.putText(image, f"{angle:.1f}, {angle2:.1f}",
                        elbow_coord,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)

            cv2.rectangle(image, (0,0), (225,73), (245,117,16), -1)
            
            cv2.putText(image, 'REPS', (15,12), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
            cv2.putText(image, str(pushups), 
                        (10,60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 2, cv2.LINE_AA)
            
            cv2.putText(image, 'STAGE', (65,12), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
            cv2.putText(image, stage, 
                        (60,60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 2, cv2.LINE_AA)

        except:
            pass

        # Draw the pose annotation on the image (only if landmarks detected)
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(image, results.pose_landmarks[0], vision.PoseLandmarker.POSE_CONNECTIONS,
                                      mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                                      mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
                                      )

        cv2.imshow('media pipe feed', image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()