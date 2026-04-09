import torch
import time
from facenet_pytorch import InceptionResnetV1


class FaceEmbedder:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load FaceNet model
        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    def get_embedding(self, face_tensor):
        """
        Input: face tensor (1, 3, 160, 160)
        Output: normalized embedding (1, 512)
        """
        face_tensor = face_tensor.to(self.device)

        with torch.no_grad():
            embedding = self.model(face_tensor)

        # Normalize (VERY IMPORTANT)
        embedding = embedding / embedding.norm(dim=1, keepdim=True)

        return embedding

    def detect_and_embed(self, detector, capture_time=3):
        """
        Runs webcam → waits for stable face → returns embedding
        """
        import cv2

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("❌ Webcam not accessible")
            return None

        print("🎥 Detecting face for 3 seconds...")

        start_time = None
        face_tensor = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # detect face tensor directly using mtcnn
            face = detector.mtcnn(rgb)

            if face is not None:
                if len(face.shape) == 4:
                    # multiple faces → pick first one
                    face = face[0]

            if face is not None:
                # start timer if first detection
                if start_time is None:
                    start_time = time.time()

                elapsed = time.time() - start_time

                # show timer
                cv2.putText(
                    frame,
                    f"Hold still: {int(elapsed)}s",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

                # store latest face
                face_tensor = face.unsqueeze(0)

                # after 3 sec → break
                if elapsed >= capture_time:
                    print("✅ Face captured for embedding")
                    break
            else:
                # reset timer if face lost
                start_time = None

                cv2.putText(
                    frame,
                    "No face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("Embedding Capture", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

        if face_tensor is not None:
            return self.get_embedding(face_tensor)
        else:
            print("❌ Failed to capture face")
            return None 

