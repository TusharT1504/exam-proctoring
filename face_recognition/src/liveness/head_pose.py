import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HeadPoseDetector:
    def __init__(self):
        # 🔥 Load model (same file used in eye_blink)
        model_path = "/home/tushar/Documents/ai-exam-proctoring/face_recognition/src/liveness/models/face_landmarker.task"

        base_options = python.BaseOptions(model_asset_path=model_path)

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1
        )

        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)

        # Key points for pose estimation
        self.key_points = [1, 33, 263, 61, 291, 199]

    def check(self, frame):
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 🔥 Convert to MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # 🔥 Detect landmarks
        results = self.face_landmarker.detect(mp_image)

        # ❌ No face
        if not results.face_landmarks:
            return False, "No face"

        landmarks = results.face_landmarks[0]

        face_2d = []
        face_3d = []

        for idx in self.key_points:
            lm = landmarks[idx]
            x, y = int(lm.x * w), int(lm.y * h)

            face_2d.append([x, y])
            face_3d.append([x, y, lm.z])

        face_2d = np.array(face_2d, dtype=np.float64)
        face_3d = np.array(face_3d, dtype=np.float64)

        focal_length = w
        cam_matrix = np.array([
            [focal_length, 0, w / 2],
            [0, focal_length, h / 2],
            [0, 0, 1]
        ])

        dist_matrix = np.zeros((4, 1), dtype=np.float64)

        success, rot_vec, trans_vec = cv2.solvePnP(
            face_3d, face_2d, cam_matrix, dist_matrix
        )

        if not success:
            return False, "Pose error"

        rmat, _ = cv2.Rodrigues(rot_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        pitch, yaw, roll = angles

        # 🔥 Thresholds (tune if needed)
        if abs(yaw) > 15:
            return False, "Looking sideways"
        if abs(pitch) > 15:
            return False, "Looking up/down"

        return True, "Forward"