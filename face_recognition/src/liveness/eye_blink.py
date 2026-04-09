import cv2
import numpy as np
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class EyeBlinkDetector:
    def __init__(self):
        #  Load model 
        model_path = "/home/tushar/Documents/ai-exam-proctoring/face_recognition/src/liveness/models/face_landmarker.task"

        base_options = python.BaseOptions(model_asset_path=model_path)

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1
        )

        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)

        self.last_blink_time = time.time()
        self.blink_count = 0

        # Eye landmark indices (same as before)
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]

    def eye_aspect_ratio(self, landmarks):
        points = np.array([[landmarks[i].x, landmarks[i].y] for i in self.LEFT_EYE])

        v1 = np.linalg.norm(points[1] - points[5])
        v2 = np.linalg.norm(points[2] - points[4])
        h = np.linalg.norm(points[0] - points[3])

        return (v1 + v2) / (2.0 * h)

    def check(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 🔥 Convert to MediaPipe image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # 🔥 Detect landmarks
        results = self.face_landmarker.detect(mp_image)

        # ❌ No face
        if not results.face_landmarks:
            return False, "No face"

        landmarks = results.face_landmarks[0]

        # Compute EAR
        ear = self.eye_aspect_ratio(landmarks)

        # Blink detected
        if ear < 0.20:
            self.blink_count += 1
            self.last_blink_time = time.time()

        # No blink for 10 sec → suspicious
        if time.time() - self.last_blink_time > 10:
            return False, "No blink"

        return True, "Blink OK"