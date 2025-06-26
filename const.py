import os

PUPIL_SCALE_FACTOR = 2
SQUARE_BBOX = True

PATH = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(PATH, "Dataset")
IMAGES_PATH = os.path.join(PATH, "Dataset/images")
LABEL_PATH = os.path.join(PATH, "Dataset/labels")
DEST_PATH = os.path.join(PATH)
TEST_PATH = os.path.join(PATH,"annotate","images","test")
TEST_LABELS_PATH = os.path.join(PATH,"annotate","labels","test")
SAVE_COMPARE_PATH = os.path.join(PATH,"annotate")
MODEL_PATH = 'models/face_landmarker_v2_with_blendshapes.task'

YOLO_CHECKPOINT = "yolov9s.pt"
YOLO_FACE_PT = "/home/bruno/Desktop/mediapipe-eyetracker/dual_weights/face.pt"
YOLO_EYE_PT = "/home/bruno/Desktop/mediapipe-eyetracker/dual_weights/eye.pt"
yolo_params = {
        "data": DATASET_PATH + "/data.yaml", 
        # "fraction":1.0, #Allows for training on a subset of the full dataset
        "epochs": 5, 
        "imgsz": 640,
        "batch":-1,
        "lr0":1e-3,
        "patience":2,
        "save_period":-1,
        "workers": 2,
        "optimizer":"AdamW",
        #"freeze":10,
        "dropout":0.2,
        "warmup_epochs":2,
        "plots": True,
        ##AUGMENTATION##
        "degrees":90.0,
        "perspective":0.0001,
        "fliplr":0.0,
        "mosaic":0.0,

        }
DLIB_RESULTS_PATH = os.path.join(PATH,"results","DLIB","labels","test")
CLASS_NAMES = ["l_iris", "l_pupil", "r_iris", "r_pupil","background"]