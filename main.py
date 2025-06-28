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
import numpy as np

import torch
from DualYolo import DualYOLOEyeDetector
import time
from tqdm import tqdm
from eye_dlib import EyeDlib
from comparator import Comparator
import os
from ultralytics.utils.metrics import box_iou
import torch


def parse_predictions(file_path):
    with open(file_path, "r") as f:
        lines = f.readlines()

    detections = []
    for line in lines:
        parts = line.strip().split()
        cls = int(parts[0])
        conf = float(parts[5])
        bbox = list(map(float, parts[1:5]))  # [x_center, y_center, width, height]
        detections.append((cls, conf, bbox))

    return detections

def best_per_class(detections):
    result = {}

    for cls, conf, bbox in detections:
        if cls not in result or conf > result[cls][0]:
            result[cls] = (conf, bbox)

    final_results = []
    for cls in range(4):  # Assuming classes 0 to 3
        if cls in result:
            conf, bbox = result[cls]
            if conf>0.25:
                final_results.append([cls, *bbox])
            else:
                final_results.append([4, 0.0, 0.0, 0.0, 0.0])
        else:
            final_results.append([4, 0.0, 0.0, 0.0, 0.0])  # Default for missing classes

    return final_results

def process_all_txts(input_dir):
    for filename in tqdm(os.listdir(input_dir)):
        if filename.endswith(".txt"):
            full_path = os.path.join(input_dir, filename)
            detections = parse_predictions(full_path)
            filtered = best_per_class(detections)

            with open(full_path, "w") as f:  # Overwrite original file
                for item in filtered:
                    f.write(" ".join(map(str, item)) + "\n")

            print(f"Overwritten: {filename}")


def main():
    parser = argparse.ArgumentParser(description="Training main")
    # parser.add_argument("--model", type=str, help="model to train can be yolo or",required=True)
    # parser.add_argument("--yolo_size", type=str, help="Choose yolo model size, can be n,s,m" ,required=False,default="s")

    parser.add_argument("--mode", type=str,
                        help= "can be visualize, dlib or --- ", default="train")
    parser.add_argument("--model", type=str,
                        help= "can be visualize, dlib or --- ", default="mediapipe")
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
        
        elif args.model == "dlib":
            
            eye_dlib = EyeDlib()
            eye_dlib.view_from_webcam()

        elif args.model == "dual":

            dual = DualYOLOEyeDetector(YOLO_FACE_PT,YOLO_EYE_PT)
            dual.view_from_webcam()
            
    elif args.mode == "auto_label":
        if args.model =="dlib":
            
            eye_dlib = EyeDlib()
            for image in tqdm(os.listdir(TEST_PATH)):
                eye_dlib.predict(TEST_PATH + "/" + image ,DLIB_RESULTS_PATH + image.split(".")[0]+".txt")


        else:
            utilities.automatic_labelling(DATASET_PATH,SQUARE_BBOX)
        
    elif args.mode == "compare":
        if args.model == "dual":
            # model = YOLO(YOLO_EYE_PT)
            # model.val(data=DATASET_PATH + "/data.yaml",split="test",save_txt=True,save_conf = True) #test on the cropped dataset
            # Run the script
            # INPUT_DIR = "/home/bruno/Desktop/mediapipe-eyetracker/runs/detect/val2/labels_try"  # Replace with your actual folder path

            # process_all_txts(INPUT_DIR)
            
            comparator = Comparator("/home/bruno/Desktop/mediapipe-eyetracker/annotate/labels/test", "/home/bruno/Desktop/mediapipe-eyetracker/runs/detect/val2/labels_try","/home/bruno/Desktop/mediapipe-eyetracker/annotate/images/test",CLASS_NAMES)
            comparator.evaluate()
        if args.model ==  "dlib":
            comparator = Comparator(TEST_LABELS_PATH, DLIB_RESULTS_PATH,CLASS_NAMES)
            comparator.evaluate()
        


    else: #args.mode == "train"
        dataset_folder = os.path.join(DATASET_PATH,"data.yaml")
        model = YOLO(YOLO_CHECKPOINT)
        model.train(**yolo_params)

if __name__ == "__main__":
    main()
