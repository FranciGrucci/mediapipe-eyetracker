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
from const import *
import argparse

from ultralytics import YOLO
import dlib


def main():
    parser = argparse.ArgumentParser(description="Training main")
    # parser.add_argument("--model", type=str, help="model to train can be yolo or",required=True)
    # parser.add_argument("--yolo_size", type=str, help="Choose yolo model size, can be n,s,m" ,required=False,default="s")

    parser.add_argument("--mode", type=str,
                        help= "can be visualize, dlib or --- ", default="train")
    parser.add_argument("--set", type=str,
                        help="sample_id belonging set {train,val,test}")

    parser.add_argument("--sample_id", type=str,
                        help="Sample id to predict")
    

    args = parser.parse_args()

    if args.mode == 'visualize': 
        if args.sample_id and args.set:

            base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
            options = vision.FaceLandmarkerOptions(base_options=base_options,
                                                output_face_blendshapes=True,
                                                output_facial_transformation_matrixes=True,
                                                num_faces=1)
            detector = vision.FaceLandmarker.create_from_options(options)

            # Load the input image.
            images_path = os.path.join(DATASET_PATH, "images")
            image_path = os.path.join(
                images_path, args.set, args.sample_id + ".jpg")

            dest_path = os.path.join(DEST_PATH, args.sample_id + ".txt")

            utilities.create_sample(images_path, dest_path,
                                    args.set, args.sample_id+".jpg", detector,SQUARE_BBOX)

            image = draw_iris_pupils_bounding_boxes(image_path,
                                                    dest_path)

            utilities.show_image(image, "YOLO", False)
        else:
            raise argparse.ArgumentTypeError("Incorrect argument combination: --sample_id and --set cannot be omitted when --mode is 'visualize'.")    
    
    elif args.mode == "dlib":
        cap = cv2.VideoCapture(0)

        hog_face_detector = dlib.get_frontal_face_detector()

        dlib_facelandmark = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

        while True:
            _, frame = cap.read()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = hog_face_detector(gray)
            for face in faces:

                face_landmarks = dlib_facelandmark(gray, face)

                for n in range(0, 68):
                    x = face_landmarks.part(n).x
                    y = face_landmarks.part(n).y
                    cv2.circle(frame, (x, y), 1, (0, 255, 255), 1)


            cv2.imshow("Face Landmarks", frame)

            key = cv2.waitKey(1)
            if key == 27:
                break
        cap.release()
        cv2.destroyAllWindows()

    elif args.mode == "auto_label":

        utilities.automatic_labelling(DATASET_PATH,SQUARE_BBOX)
    
    else: #args.mode == "train"
        dataset_folder = os.path.join(DATASET_PATH,"data.yaml")
        model = YOLO(YOLO_CHECKPOINT)
        model.train(**yolo_params)

if __name__ == "__main__":
    main()
