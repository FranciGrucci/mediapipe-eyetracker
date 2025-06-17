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
from comparator import evaluate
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
            for image in tqdm(os.listdir(TEST_PATH+"/test")):
                eye_dlib.predict(TEST_PATH+"/test/" +image ,"/home/bruno/Desktop/mediapipe-eyetracker/results/labels/test/" + image.split(".")[0]+".txt")


        else:
            utilities.automatic_labelling(DATASET_PATH,SQUARE_BBOX)
        
    elif args.mode == "compare":
        if args.model == "dual_yolo":
            model = YOLO(YOLO_EYE_PT)
            model.val(data=DATASET_PATH + "/data.yaml",split="test") #test on the cropped dataset
        
        if args.model ==  "dlib":
            evaluate("/home/bruno/Desktop/mediapipe-eyetracker/annotate/labels/test","/home/bruno/Desktop/mediapipe-eyetracker/results/DLIB/labels/test/",["l_iris", "l_pupil", "r_iris", "r_pupil"])
    
        


    else: #args.mode == "train"
        dataset_folder = os.path.join(DATASET_PATH,"data.yaml")
        model = YOLO(YOLO_CHECKPOINT)
        model.train(**yolo_params)

if __name__ == "__main__":
    main()
