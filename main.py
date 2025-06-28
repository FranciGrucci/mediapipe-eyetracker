
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import utilities
from test_script.test import eye_landmark_test, draw_iris_pupils_and_centers_landmarks_on_image, draw_iris_pupils_bounding_boxes
from const import *
import argparse

from ultralytics import YOLO

from DualYolo import DualYOLOEyeDetector
from tqdm import tqdm
from eye_dlib import EyeDlib
from comparator import Comparator
import os


def main():
    parser = argparse.ArgumentParser(description="Training main")
    # parser.add_argument("--model", type=str, help="model to train can be yolo or",required=True)
    # parser.add_argument("--yolo_size", type=str, help="Choose yolo model size, can be n,s,m" ,required=False,default="s")

    parser.add_argument("--mode", type=str,
                        help="can be visualize, dlib or --- ", default="train")
    parser.add_argument("--model", type=str,
                        help="can be visualize, dlib or --- ", default="mediapipe")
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
                                    args.set, args.sample_id+".jpg", detector, SQUARE_BBOX)

            image = draw_iris_pupils_bounding_boxes(image_path,
                                                    dest_path)

            utilities.show_image(image, "YOLO", True)

        elif args.model == "dlib":

            eye_dlib = EyeDlib()
            eye_dlib.view_from_webcam()

        elif args.model == "dual":

            dual = DualYOLOEyeDetector(YOLO_FACE_PT, YOLO_EYE_PT)
            dual.view_from_webcam()

    elif args.mode == "auto_label":

        if args.model == "dlib":

            eye_dlib = EyeDlib()
            for image in tqdm(os.listdir(models_test_labels_path["mediapipe"]["images"])):
                eye_dlib.predict(models_test_labels_path["mediapipe"]["images"] + "/" + image,
                                 models_test_labels_path["dlib"] + image.split(".")[0]+".txt")

        else: #Mediapipe
            utilities.automatic_labelling(DATASET_PATH, SQUARE_BBOX)

    elif args.mode == "compare":
        if args.model == "dual":
            comparator = Comparator(models_test_labels_path["mediapipe"]["labels"],
                                    models_test_labels_path["dual"], models_test_labels_path["mediapipe"]["images"])
            comparator.evaluate()
        if args.model == "dlib":
            comparator = Comparator(
                models_test_labels_path["mediapipe"]["labels"], models_test_labels_path["dlib"])
            comparator.evaluate()

    else:  # args.mode == "train"
        model = YOLO(YOLO_CHECKPOINT)
        model.train(**yolo_params)


if __name__ == "__main__":
    main()
