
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
import filter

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
    parser.add_argument('--video', action='store_true', help='Flag for video labelling')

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
        if not args.video:
            if args.model == "dlib":

                eye_dlib = EyeDlib()
                for image in tqdm(os.listdir(models_test_labels_path["mediapipe"]["images"])):
                    eye_dlib.predict(models_test_labels_path["mediapipe"]["images"] + "/" + image,
                                    models_test_labels_path["dlib"]["labels"] + image.split(".")[0]+".txt")
            elif args.model == "dual":
                model = YOLO(YOLO_EYE_PT)
                model.val(data=DATASET_PATH + "/data.yaml", split="test", save_txt=True, save_conf=True)# ← Set this to the correct path before running

                filter.process_all_txts(FILTER_INPUT_DIR)
            
            else: #Mediapipe
                utilities.automatic_labelling(DATASET_PATH, SQUARE_BBOX)
        else:
            if args.model == "dlib":
                eye_dlib = EyeDlib()
                eye_dlib.process_video(INPUT_VIDEO, "output_video.mp4",save_labels=True,labels_dir=models_test_labels_path["dlib"]["labels_video"])


            elif args.model == "dual":
                detector =  DualYOLOEyeDetector(YOLO_FACE_PT, YOLO_EYE_PT)
                detector.process_video(input_video_path=INPUT_VIDEO,output_video_path=None,show_preview=False,save_txt=True,txt_output_dir=models_test_labels_path["dual"]["labels_video"])
                filter.process_all_txts(models_test_labels_path["dual"]["labels_video"])
            else:
                stats = utilities.automatic_video_labelling(
                    video_path=INPUT_VIDEO,
                    output_labels_path="/home/bruno/Desktop/mediapipe-eyetracker/results/MEDIAPIPE",
                    square_bbox=False,
                    save_frames=False,  # Set to True if you want to save frame images
                    frames_output_path=None
                )
                utilities.visualize_video_with_mediapipe(INPUT_VIDEO,save_output=True)
                

    elif args.mode == "compare":
        if not args.video:

            if args.model == "dual":
                comparator = Comparator(models_test_labels_path["mediapipe"]["labels"],
                                        models_test_labels_path["dual"]["labels"], models_test_labels_path["mediapipe"]["images"])
                comparator.evaluate()
            elif args.model == "dlib":
                comparator = Comparator(
                    models_test_labels_path["mediapipe"]["labels"], models_test_labels_path["dlib"]["labels"])
                comparator.evaluate()
        else:
            if args.model == "dual":
                comparator = Comparator(models_test_labels_path["mediapipe"]["labels_video"],
                                        models_test_labels_path["dual"]["labels_video"], None)
                comparator.evaluate_video(INPUT_VIDEO)
            elif args.model == "dlib":
                comparator = Comparator(
                    models_test_labels_path["mediapipe"]["labels_video"], models_test_labels_path["dlib"]["labels_video"],None)
                comparator.evaluate_video(INPUT_VIDEO)
            


    else:  # args.mode == "train"
        model = YOLO(YOLO_CHECKPOINT)
        model.train(**yolo_params)


if __name__ == "__main__":
    main()
