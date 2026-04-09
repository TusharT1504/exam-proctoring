from src.liveness.eye_blink import EyeBlinkDetector
from src.liveness.head_pose import HeadPoseDetector

class LivenessDetector:
    def __init__(self):
        self.eye = EyeBlinkDetector()
        self.head = HeadPoseDetector()

    def check(self, frame):
        eye_ok, eye_msg = self.eye.check(frame)
        head_ok, head_msg = self.head.check(frame)

        if not eye_ok:
            return False, eye_msg

        if not head_ok:
            return False, head_msg

        return True, "Live"