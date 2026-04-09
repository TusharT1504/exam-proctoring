import torch
from facenet_pytorch import MTCNN
import cv2

class FaceDetector:
    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # MTCNN detector
        self.mtcnn = MTCNN(
            keep_all=True,   # detect multiple faces
            device=self.device
        )

    def detect_faces(self, frame):
        """
        Detect faces and return bounding boxes + probabilities
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, probs = self.mtcnn.detect(rgb_frame)

        return boxes, probs

    def draw_boxes(self, frame, boxes, probs, threshold=0.9):
        """
        Draw bounding boxes on frame
        """
        if boxes is None:
            return frame

        for box, prob in zip(boxes, probs):
            if prob < threshold:
                continue

            x1, y1, x2, y2 = map(int, box)

            # Green box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Confidence text
            cv2.putText(
                frame,
                f"{prob:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        return frame

    def run_webcam(self):
        """
        Simple webcam detection test
        """
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("❌ Cannot access webcam")
            return

        print("🎥 Press 'q' to quit")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            boxes, probs = self.detect_faces(frame)
            frame = self.draw_boxes(frame, boxes, probs)

            cv2.imshow("Face Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()