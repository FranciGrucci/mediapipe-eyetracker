import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2

# === CONFIGURATION ===
MODEL_PATH = "models/face_landmarker_v2_with_blendshapes.task"
IMAGE_PATH = "immagine_di_test.jpg"  # <-- put your real image path here

# === Initialize MediaPipe Face Landmarker ===
BaseOptions = python.BaseOptions
FaceLandmarkerOptions = vision.FaceLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1
)

with vision.FaceLandmarker.create_from_options(options) as landmarker:
    # Load image via MediaPipe
    image = mp.Image.create_from_file(IMAGE_PATH)

    # Detect face landmarks
    results = landmarker.detect(image)

    if not results.face_landmarks:
        print("Nessun volto rilevato.")
        exit()

    print(f"Volti rilevati: {len(results.face_landmarks)}")

    # Load image via OpenCV for drawing
    img_cv = cv2.imread(IMAGE_PATH)
    img_height, img_width, _ = img_cv.shape

    # Draw landmarks for the first detected face
    for landmark in results.face_landmarks[0]:
        x = int(landmark.x * img_width)
        y = int(landmark.y * img_height)
        cv2.circle(img_cv, (x, y), 2, (0, 255, 0), -1)  # green dot

    # Show image with landmarks using OpenCV window
    cv2.imshow("Face Landmarks", img_cv)
    print("Premi un tasto qualsiasi per chiudere la finestra...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
