
import cv2
import mediapipe as mp
import numpy as np

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose





cap = cv2.VideoCapture(0)   # 0 = webcam, or pass a file path

while True:
    ret, frame = cap.read()
    if not ret:
        print("No frame received")
        break

    cv2.imshow('Video', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()