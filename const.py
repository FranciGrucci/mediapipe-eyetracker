import os

PUPIL_SCALE_FACTOR = 2
SQUARE_BBOX = True

PATH = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(PATH, "Dataset")
IMAGES_PATH = os.path.join(PATH, "Dataset/images")
LABEL_PATH = os.path.join(PATH, "Dataset/labels")
DEST_PATH = os.path.join(PATH)

MODEL_PATH = 'models/face_landmarker_v2_with_blendshapes.task'

YOLO_CHECKPOINT = "yolov9s.pt"