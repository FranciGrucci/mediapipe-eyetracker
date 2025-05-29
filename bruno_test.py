#@markdown We implemented some functions to visualize the face landmark detection results. <br/> Run the following cell to activate the functions.
 # STEP 1: Import the necessary modules.
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2

from mediapipe import solutions
import matplotlib.pyplot as plt

import utilities
from test_script.test import eye_landmark_test,draw_iris_pupils_and_centers_landmarks_on_image 
PUPIL_SCALE_FACTOR = 2

def convert_points_to_yolo_bbox(points, image_width, image_height):
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    x_min = min(x_coords)
    x_max = max(x_coords)
    y_min = min(y_coords)
    y_max = max(y_coords)
    x_center = ((x_min + x_max) / 2) / image_width
    y_center = ((y_min + y_max) / 2) / image_height
    width = (x_max - x_min) / image_width
    height = (y_max - y_min) / image_height
    return x_center, y_center, width, height

def generate_yolo_labels(eye_landmark_dict, image_shape):
    image_height, image_width, _ = image_shape
    yolo_labels = []
    class_mapping = {
        "left_iris": 0,
        "right_iris": 1,
        "left_pupil": 2,
        "right_pupil": 3
    }
    for key, points in eye_landmark_dict.items():
        if key not in class_mapping:
            continue
        class_id = class_mapping[key]
        bbox = convert_points_to_yolo_bbox(points, image_width, image_height)
        yolo_labels.append(f"{class_id} {' '.join([str(round(v, 6)) for v in bbox])}")
    return yolo_labels

def save_yolo_labels_to_file(yolo_labels, output_path):
    with open(output_path, 'w') as f:
        for label in yolo_labels:
            f.write(label + "\n")

# def plot_face_blendshapes_bar_graph(face_blendshapes):
#   # Extract the face blendshapes category names and scores.
#   face_blendshapes_names = [face_blendshapes_category.category_name for face_blendshapes_category in face_blendshapes]
#   face_blendshapes_scores = [face_blendshapes_category.score for face_blendshapes_category in face_blendshapes]
#   # The blendshapes are ordered in decreasing score value.
#   face_blendshapes_ranks = range(len(face_blendshapes_names))

#   fig, ax = plt.subplots(figsize=(12, 12))
#   bar = ax.barh(face_blendshapes_ranks, face_blendshapes_scores, label=[str(x) for x in face_blendshapes_ranks])
#   ax.set_yticks(face_blendshapes_ranks, face_blendshapes_names)
#   ax.invert_yaxis()

#   # Label each bar with values
#   for score, patch in zip(face_blendshapes_scores, bar.patches):
#     plt.text(patch.get_x() + patch.get_width(), patch.get_y(), f"{score:.4f}", va="top")

#   ax.set_xlabel('Score')
#   ax.set_title("Face Blendshapes")
#   plt.tight_layout()
#   plt.show()

 
base_options = python.BaseOptions(model_asset_path='models/face_landmarker_v2_with_blendshapes.task')
options = vision.FaceLandmarkerOptions(base_options=base_options,
                                       output_face_blendshapes=True,
                                       output_facial_transformation_matrixes=True,
                                       num_faces=1)
detector = vision.FaceLandmarker.create_from_options(options)

# STEP 3: Load the input image.
image = mp.Image.create_from_file("immagine_di_test.jpg")
import os
os.makedirs("labels", exist_ok=True)

# STEP 4: Detect face landmarks from the input image.
detection_result = detector.detect(image)

eye_landmark = utilities.get_eye_landmarks(image.numpy_view(), detection_result, PUPIL_SCALE_FACTOR)
print("Detection result:", detection_result)  # DEBUG

# Genera YOLO bbox e salvale su file (!!! NON SO PERCHE NON SALVA SUL FILE|||)

print("eye_landmark:", eye_landmark)  # DEBUG

yolo_labels = generate_yolo_labels(eye_landmark, image.numpy_view().shape)
print("YOLO Labels generate:")
for label in yolo_labels:
    print(label)

save_yolo_labels_to_file(yolo_labels, "labels/immagine_di_test.txt")

with open("labels/immagine_di_test.txt", "r") as f:
    print("Contenuto del file YOLO labels:")
    print(f.read())



# STEP 5: Process the detection result. In this case, visualize it.
annotated_image1 = draw_iris_pupils_and_centers_landmarks_on_image(image.numpy_view(), detection_result,PUPIL_SCALE_FACTOR)

# Genera YOLO bbox e salvale su file
yolo_labels = generate_yolo_labels(eye_landmark, image.numpy_view().shape)
save_yolo_labels_to_file(yolo_labels, "labels/immagine_di_test.txt")

eye_landmark = utilities.get_eye_landmarks(image.numpy_view(),detection_result,PUPIL_SCALE_FACTOR)
annotated_image = eye_landmark_test(image.numpy_view(),eye_landmark)
cv2.imshow("Annotated Image1", cv2.cvtColor(annotated_image1, cv2.COLOR_RGB2BGR))

cv2.imshow("Annotated Image", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
cv2.waitKey(0)
cv2.destroyAllWindows()