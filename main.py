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
        else:
            raise argparse.ArgumentTypeError("Incorrect argument combination: --sample_id and --set cannot be omitted when --mode is 'visualize'.")    
    
    elif args.mode == "dlib":
        
        cap = cv2.VideoCapture(0)

        hog_face_detector = dlib.get_frontal_face_detector()
        dlib_facelandmark = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = hog_face_detector(gray)
            for face in faces:
                face_landmarks = dlib_facelandmark(gray, face)

                # Draw landmarks
                for n in range(0, 68):
                    x = face_landmarks.part(n).x
                    y = face_landmarks.part(n).y
                    cv2.circle(frame, (x, y), 1, (0, 255, 255), 1)

                # Correct eye landmark indices (0-based)
                left_eye_points = [36, 37, 38, 39, 40, 41]
                right_eye_points = [42, 43, 44, 45, 46, 47]

                def get_eye_region(eye_points):
                    x_coords = [face_landmarks.part(n).x for n in eye_points]
                    y_coords = [face_landmarks.part(n).y for n in eye_points]
                    x_min, x_max = min(x_coords), max(x_coords)
                    y_min, y_max = min(y_coords), max(y_coords)
                    
                    # Add padding to ensure we capture the full eye region
                    padding = 5
                    x_min = max(0, x_min - padding)
                    y_min = max(0, y_min - padding)
                    x_max = min(frame.shape[1], x_max + padding)
                    y_max = min(frame.shape[0], y_max + padding)
                    
                    return x_min, y_min, x_max, y_max

                def detect_iris(x_min, y_min, x_max, y_max):
                    eye = gray[y_min:y_max, x_min:x_max]
                    
                    # Check if eye region is valid
                    if eye.size == 0:
                        return
                    
                    # Create a copy for processing
                    eye_processed = eye.copy()
                    
                    # Apply histogram equalization for better contrast
                    eye_processed = cv2.equalizeHist(eye_processed)
                    
                    # Apply Gaussian blur to reduce noise
                    eye_processed = cv2.GaussianBlur(eye_processed, (3, 3), 0)
                    
                    # Detect iris using HoughCircles
                    iris_circles = cv2.HoughCircles(
                        eye_processed,
                        cv2.HOUGH_GRADIENT,
                        dp=1,
                        minDist=int(min(eye.shape) * 0.5),  # Minimum distance between circles
                        param1=100,  # Higher threshold for edge detection
                        param2=10,   # Accumulator threshold for circle detection
                        minRadius=int(min(eye.shape) * 0.3),  # Iris minimum size
                        maxRadius=int(min(eye.shape) * 0.7)   # Iris maximum size
                    )
                    
                    # Draw iris
                    if iris_circles is not None:
                        iris_circles = np.uint16(np.around(iris_circles))
                        for circle in iris_circles[0, :1]:  # Take the best iris detection
                            cx, cy, r = circle
                            # Draw iris circle (green)
                            cv2.circle(frame, (cx + x_min, cy + y_min), r, (0, 255, 0), 2)
                            # Draw iris center
                            cv2.circle(frame, (cx + x_min, cy + y_min), 2, (0, 255, 0), -1)
                            
                            # Add text label
                            cv2.putText(frame, 'Iris', (cx + x_min - 10, cy + y_min - r - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)

                # Detect iris and pupil in both eyes
                try:
                    lx1, ly1, lx2, ly2 = get_eye_region(left_eye_points)
                    rx1, ry1, rx2, ry2 = get_eye_region(right_eye_points)

                    detect_iris(lx1, ly1, lx2, ly2)
                    detect_iris(rx1, ry1, rx2, ry2)
                    
                    # Optional: Draw eye bounding boxes for debugging
                    cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (255, 0, 0), 1)
                    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 0, 0), 1)
                    
                except Exception as e:
                    print(f"Error in iris detection: {e}")

            cv2.imshow("Face Landmarks with Iris Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC key
                break

        cap.release()
        cv2.destroyAllWindows()

    elif args.mode == "auto_label":

        #utilities.automatic_labelling(DATASET_PATH,SQUARE_BBOX)
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.FaceLandmarkerOptions(base_options=base_options,
                                            output_face_blendshapes=True,
                                            output_facial_transformation_matrixes=True,
                                            num_faces=1)
        detector = vision.FaceLandmarker.create_from_options(options)

        for set_ in os.listdir(TEST_PATH):
            if not set_ == "test":
                continue
            print(set_)
            time.sleep(3)
            for persona in tqdm(os.listdir(os.path.join(TEST_PATH, set_))):
                output_path = os.path.join(
                    SAVE_COMPARE_PATH, "labels", set_, persona.split(".")[0]+".txt")
                success = utilities.create_sample(TEST_PATH, output_path, set_, persona, detector,False)

                if not success:
                    # Deletes the image if no face landmarks are found
                    os.remove(os.path.join(TEST_PATH, set_, persona))
                    print(f"Deleted: {os.path.join(TEST_PATH,set_,persona)}")
        
    elif args.mode == "predict_dual":

        # Initialize the detector with your model paths
        # Replace these paths with your actual YOLO model files
        face_model_path = YOLO_FACE_PT
        eye_model_path = YOLO_EYE_PT
        
        try:
            detector = DualYOLOEyeDetector(face_model_path, eye_model_path)
        except Exception as e:
            print(f"Error loading models: {e}")
            print("Please make sure your model paths are correct and the files exist.")
            return
        
        # Initialize webcam
        cap = cv2.VideoCapture(0)
        
        # Set webcam properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("Starting dual YOLO eye detection...")
        print("Press 'q' to quit")
        
        # FPS calculation variables
        fps_counter = 0
        fps_timer = cv2.getTickCount()
        # FPS calculation variables
        fps_counter = 0
        fps_timer = cv2.getTickCount()
        current_fps = 0.0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame")
                    break
                
                # Process frame through both YOLO models with class filtering
                # Examples of class filtering:
                # - Only detect class 0 faces: face_classes=[0]
                # - Only detect classes 0,1 for eyes: eye_classes=[0, 1]
                # - Detect all eye classes: eye_classes=None (default)
                processed_frame = detector.process_frame(
                    frame, 
                    face_classes=[0],  # Only detect class 0 faces
                    eye_classes=None   # Detect all eye classes (or specify [0,1] for specific classes)
                )
                
                # Calculate and display FPS
                fps_counter += 1
                if fps_counter >= 30:
                    current_fps = 30 / ((cv2.getTickCount() - fps_timer) / cv2.getTickFrequency())
                    fps_timer = cv2.getTickCount()
                    fps_counter = 0
            
                # Always display FPS on screen
                cv2.putText(processed_frame, f'FPS: {current_fps:.1f}', 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
                
                # Display the frame
                cv2.imshow('Dual YOLO: Face and Eye Detection', processed_frame)
                
                # Break on 'q' key press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            print("Webcam released and windows closed")
    elif args.mode == "compare" and args.model:
        if(args.model == "mediapipe"):
            base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
            options = vision.FaceLandmarkerOptions(base_options=base_options,
                                                output_face_blendshapes=True,
                                                output_facial_transformation_matrixes=True,
                                                num_faces=1)
            detector = vision.FaceLandmarker.create_from_options(options)


            # Load the input image.
            images_path = TEST_PATH
            for image in os.listdir(os.path.join(images_path,"test")):
                
                image_name_list = image.split(".jpg")
                image_name = ''
                for elem in range(len(image_name_list)-1):
                    image_name += str(image_name_list[elem])
                    print(image_name)

                dest_path = os.path.join(SAVE_COMPARE_PATH,image_name + ".txt")#os.path.join(DEST_PATH, args.sample_id + ".txt")
                utilities.create_sample(images_path, dest_path,
                                        "test", image, detector,SQUARE_BBOX)
                image_path = os.path.join(images_path,"test",image_name+".jpg")
                image = draw_iris_pupils_bounding_boxes(image_path,
                                                        dest_path)

                utilities.show_image(image, "YOLO", False)

    else: #args.mode == "train"
        dataset_folder = os.path.join(DATASET_PATH,"data.yaml")
        model = YOLO(YOLO_CHECKPOINT)
        model.train(**yolo_params)

if __name__ == "__main__":
    main()
