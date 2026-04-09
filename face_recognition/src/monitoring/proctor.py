import cv2
import time

class ProctorSystem:
    def __init__(self, detector, embedder, db, comparator, liveness):
        self.detector = detector
        self.embedder = embedder
        self.db = db
        self.comparator = comparator
        self.liveness = liveness

        self.last_identity_check = time.time()
        self.identity_interval = 5  # seconds

        self.target_embedding = None
        self.target_label = None

    def setup_identity(self):
        embeddings, labels = self.db.get_all()

        if len(labels) == 0:
            print("❌ No registered users")
            return False

        print("\n📌 Registered Users:")
        for i, label in enumerate(labels):
            print(f"{i}: {label}")

        user_input = input("Enter name or index: ")

        if user_input.isdigit():
            idx = int(user_input)
        else:
            idx = labels.index(user_input)

        self.target_embedding = embeddings[idx]
        self.target_label = labels[idx]

        print(f"🎯 Monitoring: {self.target_label}")
        return True

    def run(self):
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("❌ Webcam error")
            return

        if not self.setup_identity():
            return

        print("🚀 Proctoring Started (Press q to quit)")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            current_time = time.time()

            # ---------------- LIVENESS ----------------
            live, msg = self.liveness.check(frame)

            color = (0, 255, 0) if live else (0, 0, 255)
            cv2.putText(frame, f"Liveness: {msg}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # ---------------- IDENTITY (every 5 sec) ----------------
            if current_time - self.last_identity_check > self.identity_interval:
                self.last_identity_check = current_time

                face = self.detector.mtcnn(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                if face is not None:
                    if len(face.shape) == 4:
                        print("🚨 Multiple faces detected!")
                        continue

                    face = face.unsqueeze(0)
                    emb = self.embedder.get_embedding(face)
                    emb = emb.cpu().numpy().flatten()

                    similarity = self.comparator.cosine_similarity(
                        self.target_embedding, emb
                    )

                    print(f"🔍 Similarity: {similarity:.4f}")

                    if similarity < 0.7:
                        print("🚨 Identity Mismatch!")

                else:
                    print("🚨 No face detected!")

            cv2.imshow("AI Proctoring", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()