import os

PUPIL_SCALE_FACTOR = 2
SQUARE_BBOX = True

PATH = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(PATH, "Dataset_")
IMAGES_PATH = os.path.join(PATH, "Dataset/images")
LABEL_PATH = os.path.join(PATH, "Dataset/labels")

DEST_PATH = os.path.join(PATH)

MODEL_PATH = 'models/face_landmarker_v2_with_blendshapes.task'
DLIB_MODEL_PATH = os.path.join(PATH,"models","shape_predictor_68_face_landmarks.dat")
YOLO_CHECKPOINT = "yolov9s.pt"
YOLO_FACE_PT = os.path.join(PATH,"models","dual_weights","face.pt")
YOLO_EYE_PT = os.path.join(PATH,"models","dual_weights","eye.pt")

FILTER_INPUT_DIR = "/home/bruno/Desktop/mediapipe-eyetracker/runs/detect/val3/labels"
INPUT_VIDEO = os.path.join(PATH,"demo.mp4")
models_test_labels_path = {
    "mediapipe":
        {
            "labels": os.path.join(PATH, "Dataset", "labels", "test"),
            "images": os.path.join(PATH, "Dataset", "images", "test"),
            "labels_video": os.path.join(PATH, "results", "MEDIAPIPE", "labels_video")
        },
        "dlib":
        {
            "labels":os.path.join(PATH, "results", "DLIB", "labels", "test"),
            "labels_video": os.path.join(PATH, "results", "DLIB", "labels_video")
        },
        "dual":
        {
            "labels":  os.path.join(PATH, "results", "DUAL", "labels"),
            "labels_video": os.path.join(PATH, "results", "DUAL", "labels_video")
        }
}


yolo_params = {
    "data": DATASET_PATH + "/data.yaml",
    # "fraction":1.0, #Allows for training on a subset of the full dataset
    "epochs": 5,
    "imgsz": 640,
    "batch": -1,
    "lr0": 1e-3,
    "patience": 2,
    "save_period": -1,
    "workers": 2,
    "optimizer": "AdamW",
    # "freeze":10,
    "dropout": 0.2,
    "warmup_epochs": 2,
    "plots": True,
    ## AUGMENTATION##
    "degrees": 90.0,
    "perspective": 0.0001,
    "fliplr": 0.0,
    "mosaic": 0.0,

}
