
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import utilities
from test_script.test import draw_iris_pupils_bounding_boxes
from const import *
import argparse

from ultralytics import YOLO
from dual_yolo import DualYOLOEyeDetector
from tqdm import tqdm
from eye_dlib import EyeDlib
from comparator import Comparator
import os
import time
import filter
import cv2
from eye_mediapipe import EyeMediaPipe


def main():
    parser = argparse.ArgumentParser(description="Training main")

    parser.add_argument("--mode", type=str,
                        help="can be visualize, dlib or --- ", default="train")
    parser.add_argument("--model", type=str,
                        help="can be visualize, dlib or --- ", default="mediapipe")
    parser.add_argument("--set", type=str,
                        help="sample_id belonging set {train,val,test}")

    parser.add_argument("--sample_id", type=str,
                        help="Sample id to predict")
    parser.add_argument('--video', action='store_true',
                        help='Flag for video labelling')

    args = parser.parse_args()

    if args.mode == 'visualize':

        if args.model == "dlib":

            eye_dlib = EyeDlib(DLIB_MODEL_PATH)
            eye_dlib.view_from_webcam()

        elif args.model == "dual":

            dual = DualYOLOEyeDetector(YOLO_FACE_PT, YOLO_EYE_PT)
            dual.view_from_webcam()
        else:

            mediapipe = EyeMediaPipe(MODEL_PATH)
            mediapipe.view_from_webcam()

    elif args.mode == "auto_label":
        if not args.video:  # Only images
            if args.model == "dlib":

                eye_dlib = EyeDlib(DLIB_MODEL_PATH)
                for image in tqdm(os.listdir(models_test_labels_path["mediapipe"]["images"])):
                    eye_dlib.predict(models_test_labels_path["mediapipe"]["images"] + "/" + image,
                                     os.path.join(models_test_labels_path["dlib"]["labels"], image.split(".")[0]+".txt"))
            elif args.model == "dual":
                model = YOLO(YOLO_EYE_PT)
                model.val(data=DATASET_PATH + "/data.yaml",
                          split="test", save_txt=True, save_conf=True)

                #filter.process_all_txts(FILTER_INPUT_DIR)  # Rerun commenting the previous line and uncommenting this to finalize autolabelling (refer to README)

            else:  # Mediapipe
                utilities.automatic_labelling(DATASET_PATH, SQUARE_BBOX)
        else:
            if args.model == "dlib":
                eye_dlib = EyeDlib(DLIB_MODEL_PATH)
                eye_dlib.process_video(INPUT_VIDEO, "output_video.mp4", save_labels=False,
                                       labels_dir=models_test_labels_path["dlib"]["labels_video"],show_preview=False)

            elif args.model == "dual":
                detector = DualYOLOEyeDetector(YOLO_FACE_PT, YOLO_EYE_PT)
                detector.process_video(input_video_path=INPUT_VIDEO, output_video_path=None, show_preview=False,
                                       save_txt=False, txt_output_dir=models_test_labels_path["dual"]["labels_video"])
                filter.process_all_txts(
                    models_test_labels_path["dual"]["labels_video"])
            else:
                mediapipe = EyeMediaPipe(MODEL_PATH)
                stats = mediapipe.process_video(
                    input_video_path=INPUT_VIDEO,
                    txt_output_dir="/home/bruno/Desktop/mediapipe-eyetracker/results/MEDIAPIPE",
                    show_preview=False,save_txt=False,
                )
                
    elif args.mode == "compare":
        if not args.video:

            if args.model == "dual":
                comparator = Comparator(models_test_labels_path["mediapipe"]["labels"],
                                        models_test_labels_path["dual"]["labels"], models_test_labels_path["mediapipe"]["images"])
                comparator.evaluate()
            elif args.model == "dlib":
                comparator = Comparator(
                    models_test_labels_path["mediapipe"]["labels"], models_test_labels_path["dlib"]["labels"], models_test_labels_path["mediapipe"]["images"])
                comparator.evaluate()
        else:
            if args.model == "dual":
                comparator = Comparator(models_test_labels_path["mediapipe"]["labels_video"],
                                        models_test_labels_path["dual"]["labels_video"], None)
                comparator.evaluate_video(INPUT_VIDEO)
            elif args.model == "dlib":
                comparator = Comparator(
                    models_test_labels_path["mediapipe"]["labels_video"], models_test_labels_path["dlib"]["labels_video"], None)
                comparator.evaluate_video(INPUT_VIDEO)

    else:  # args.mode == "train"
        model = YOLO(YOLO_CHECKPOINT)
        model.train(**yolo_params)


if __name__ == "__main__":
    main()
