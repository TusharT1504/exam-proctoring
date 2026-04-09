import numpy as np

class FaceComparator:
    def __init__(self, db, embedder, detector):
        self.db = db
        self.embedder = embedder
        self.detector = detector

    def cosine_similarity(self, emb1, emb2):
        emb1 = emb1 / np.linalg.norm(emb1)
        emb2 = emb2 / np.linalg.norm(emb2)
        return np.dot(emb1, emb2)

    def compare(self, threshold=0.7):
        """
        Compare live face with stored embedding
        """

        # Load DB
        embeddings, labels = self.db.get_all()

        if len(labels) == 0:
            print("❌ No data in database")
            return

        # Show available labels
        print("\n📌 Available Users:")
        for i, label in enumerate(labels):
            print(f"{i}: {label}")

        # Ask user
        idx = int(input("\nEnter index to verify: "))
        target_embedding = embeddings[idx]
        target_label = labels[idx]

        print(f"\n🎯 Verifying: {target_label}")

        # Capture new embedding (3 sec rule)
        new_embedding = self.embedder.detect_and_embed(self.detector)

        if new_embedding is None:
            print("❌ Failed to capture face")
            return

        new_embedding = new_embedding.cpu().numpy().flatten()

        # Compare
        similarity = self.cosine_similarity(target_embedding, new_embedding)

        print(f"\n🔍 Similarity Score: {similarity:.4f}")

        # Decision
        if similarity > threshold:
            print("✅ SAME PERSON")
        else:
            print("❌ DIFFERENT PERSON")