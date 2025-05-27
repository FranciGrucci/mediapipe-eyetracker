import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Percorso al modello (assicurati di averlo scaricato e messo in models/)
MODEL_PATH = "models/face_landmarker_v2_with_blendshapes.task"

# Inizializza il face landmarker
BaseOptions = mp.tasks.BaseOptions
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE
)

with vision.FaceLandmarker.create_from_options(options) as landmarker:
    # Carica immagine
    image = mp.Image.create_from_file("immagine_di_test.jpg")
    results = landmarker.detect(image)

    # Stampa numero di volti rilevati
    print(f"Volti rilevati: {len(results.face_landmarks)}")