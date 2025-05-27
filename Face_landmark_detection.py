import mediapipe as mp
from mediapipe.framework.formats import landmark_pb2
from mediapipe import solutions
import numpy as np
import cv2
from mediapipe.tasks.python import vision

# Percorso al modello e all'immagine
MODEL_PATH = "models/face_landmarker_v2_with_blendshapes.task"
IMAGE_PATH = "immagine_di_test.jpg"  # Cambia con il percorso della tua immagine

# Inizializza il face landmarker
BaseOptions = mp.tasks.BaseOptions
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE
)

def draw_iris_and_pupil_bboxes(annotated_image, face_landmarks):
    h, w, _ = annotated_image.shape
    
    # Landmark iride destro
    iris_indices = [474, 475, 476, 477]
    center_iris_index = 468
    
    # Controllo dimensioni lista landmark
    if max(iris_indices + [center_iris_index]) >= len(face_landmarks):
        print("Errore: indice landmark iride fuori range")
        return annotated_image
    
    iris_points = [face_landmarks[i] for i in iris_indices]
    center_point = face_landmarks[center_iris_index]
    
    xs = [pt.x for pt in iris_points]
    ys = [pt.y for pt in iris_points]
    
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    
    xmin_px, xmax_px = int(xmin * w), int(xmax * w)
    ymin_px, ymax_px = int(ymin * h), int(ymax * h)
    
    # Bounding box iride (verde)
    cv2.rectangle(annotated_image, (xmin_px, ymin_px), (xmax_px, ymax_px), (0, 255, 0), 2)
    
    # Bounding box pupilla (blu), 1/3 dimensione iride
    center_x_px = int(center_point.x * w)
    center_y_px = int(center_point.y * h)
    box_width = (xmax_px - xmin_px) // 3
    box_height = (ymax_px - ymin_px) // 3
    
    pup_min_x = center_x_px - box_width // 2
    pup_min_y = center_y_px - box_height // 2
    pup_max_x = center_x_px + box_width // 2
    pup_max_y = center_y_px + box_height // 2
    
    cv2.rectangle(annotated_image, (pup_min_x, pup_min_y), (pup_max_x, pup_max_y), (255, 0, 0), 2)
    
    return annotated_image

def draw_landmarks_on_image(rgb_image, detection_result):
    face_landmarks_list = detection_result.face_landmarks
    annotated_image = np.copy(rgb_image)

    for idx in range(len(face_landmarks_list)):
        face_landmarks = face_landmarks_list[idx]

        # Converto in formato protobuf NormalizedLandmarkList
        face_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        face_landmarks_proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z)
            for landmark in face_landmarks
        ])

        # Disegno la mesh completa (tesselazione)
        solutions.drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks_proto,
            connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style())

        # Disegno i contorni del viso
        solutions.drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks_proto,
            connections=mp.solutions.face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_contours_style())

        # Disegno le connessioni degli iridi
        solutions.drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks_proto,
            connections=mp.solutions.face_mesh.FACEMESH_IRISES,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_iris_connections_style())

        # Disegno bounding box iride e pupilla
        annotated_image = draw_iris_and_pupil_bboxes(annotated_image, face_landmarks)

    return annotated_image


with vision.FaceLandmarker.create_from_options(options) as landmarker:
    # Carica immagine con OpenCV (BGR)
    img_bgr = cv2.imread(IMAGE_PATH)
    if img_bgr is None:
        print(f"Errore: impossibile caricare immagine da {IMAGE_PATH}")
        exit()

    # Converto in RGB per MediaPipe
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Creo immagine MediaPipe
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    # Rilevo landmarks
    results = landmarker.detect(mp_image)

    if not results.face_landmarks:
        print("Nessun volto rilevato.")
        exit()

    print(f"Volti rilevati: {len(results.face_landmarks)}")

    # Disegno landmarks e mesh sull'immagine RGB
    annotated_img = draw_landmarks_on_image(img_rgb, results)

    # Converti immagine annotata RGB -> BGR per OpenCV
    annotated_bgr = cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR)

    # Mostra immagine annotata con OpenCV
    cv2.imshow("Face Landmarks con Mesh, Contorni e Bounding Box", annotated_bgr)
    print("Premi un tasto qualsiasi per chiudere la finestra...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
