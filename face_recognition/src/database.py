import os
import pickle
import numpy as np

class FaceDatabase:
    def __init__(self, db_path="db"):
        self.db_path = db_path
        self.embeddings_file = os.path.join(db_path, "embeddings.pkl")
        self.labels_file = os.path.join(db_path, "labels.pkl")

        os.makedirs(self.db_path, exist_ok=True)

        self.embeddings = []
        self.labels = []

        self.load()

    def load(self):
        """Load existing database"""
        if os.path.exists(self.embeddings_file):
            with open(self.embeddings_file, "rb") as f:
                self.embeddings = pickle.load(f)

        if os.path.exists(self.labels_file):
            with open(self.labels_file, "rb") as f:
                self.labels = pickle.load(f)

    def save(self):
        """Save database"""
        with open(self.embeddings_file, "wb") as f:
            pickle.dump(self.embeddings, f)

        with open(self.labels_file, "wb") as f:
            pickle.dump(self.labels, f)

    def add(self, name, embedding):
        """
        Add new face embedding
        """
        embedding = embedding.cpu().numpy().flatten()

        self.embeddings.append(embedding)
        self.labels.append(name)

        self.save()
        print(f"✅ Saved embedding for {name}")

    def get_all(self):
        return np.array(self.embeddings), self.labels