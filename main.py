# @markdown We implemented some functions to visualize the face landmark detection results. <br/> Run the following cell to activate the functions.
# STEP 1: Import the necessary modules.
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2

from mediapipe import solutions
import matplotlib.pyplot as plt

import utilities
from test_script.test import eye_landmark_test, draw_iris_pupils_and_centers_landmarks_on_image, draw_iris_pupils_bounding_boxes
from const import PUPIL_SCALE_FACTOR, MODEL_PATH,DATASET_PATH
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(base_options=base_options,
                                       output_face_blendshapes=True,
                                       output_facial_transformation_matrixes=True,
                                       num_faces=1)
detector = vision.FaceLandmarker.create_from_options(options)

# Load the input image.
image = mp.Image.create_from_file("/home/bruno/Desktop/mediapipe-eyetracker/Dataset/images/train/00002_2.jpg")
#os.makedirs("labels", exist_ok=True)

# Detect face landmarks from the input image.
detection_result = detector.detect(image)

# Process the detection result. In this case, visualize it.

# annotated_image1 = draw_iris_pupils_and_centers_landmarks_on_image(image.numpy_view(), detection_result,PUPIL_SCALE_FACTOR)


eye_landmark = utilities.get_eye_landmarks(
    image.numpy_view(), detection_result, PUPIL_SCALE_FACTOR)

#annotated_image = eye_landmark_test(image.numpy_view(), eye_landmark)

# utilities.show_image(annotated_image,"Image",True)

yolo_labels = utilities.generate_yolo_labels(
    eye_landmark, image.numpy_view().shape)

utilities.save_yolo_labels_to_file(yolo_labels, "/home/bruno/Desktop/mediapipe-eyetracker/Dataset/labels/train/00002_2.txt")

image = draw_iris_pupils_bounding_boxes("/home/bruno/Desktop/mediapipe-eyetracker/Dataset/images/train/00002_2.jpg",
                                        "/home/bruno/Desktop/mediapipe-eyetracker/Dataset/labels/train/00002_2.txt")

utilities.show_image(image, "YOLO", False)
#utilities.automatic_labelling(DATASET_PATH)


