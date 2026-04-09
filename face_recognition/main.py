from src.detect import FaceDetector
from src.embed import FaceEmbedder
from src.database import FaceDatabase
from src.compare import FaceComparator
from src.liveness.liveness_main import LivenessDetector
from src.monitoring.proctor import ProctorSystem

detector = FaceDetector()
embedder = FaceEmbedder()
db = FaceDatabase()
comparator = FaceComparator(db, embedder, detector)
liveness = LivenessDetector()

system = ProctorSystem(detector, embedder, db, comparator, liveness)
system.run()