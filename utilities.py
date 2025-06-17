import numpy as np
from mediapipe.framework.formats import landmark_pb2
import cv2
import os
import mediapipe as mp
import time
from tqdm import tqdm
import yaml
from mediapipe.tasks.python import vision
from const import *
from mediapipe.tasks import python


def get_pupils_landmark_from_iris(left_iris_landmark, left_iris_center, right_iris_landmark, right_iris_center, pupil_scale_factor):
    """Auxilirary function that generates pupils landmarks for both eyes scaling iris landmarks of a factor equal to pupil_scale_factor

    Args:
        left_iris_landmark (List[tuple(int,int)]): List of 4 tuples containing left iris landmarks coordinates i.e. [(x1,y1),...,(x4,y4)]
        left_iris_center (tuple(int,int)): Tuple containing left iris center i.e. (x,y)
        right_iris_landmark (List[tuple(int,int)]): List of 4 tuples containing right iris landmarks coordinates i.e. [(x1,y1),...,(x4,y4)]
        right_iris_center (tuple(int,int)): Tuple containing right iris center i.e. (x,y)
        pupil_scale_factor (int): Iris landmarks scale factor

    Returns:
        left_pupil_landmark,right_pupil_landmark: return a tuple containing the list of left and right pupil landmarks as List[tuple(int,int)], i.e. ([(x1,y1),...,(x4,y4), [(x1,y1),...,(x4,y4)])
    """
    left_pupil_landmark = []
    x = left_iris_center[0]
    y = left_iris_center[1]

    for landmark in left_iris_landmark:
        left_pupil_x = x + (landmark[0] - x) / pupil_scale_factor
        left_pupil_y = y + (landmark[1] - y) / pupil_scale_factor
        left_pupil_landmark.append((int(left_pupil_x), int(left_pupil_y)))

    right_pupil_landmark = []
    x = right_iris_center[0]
    y = right_iris_center[1]

    for landmark in right_iris_landmark:
        right_pupil_x = x + (landmark[0] - x) / pupil_scale_factor
        right_pupil_y = y + (landmark[1] - y) / pupil_scale_factor
        right_pupil_landmark.append((int(right_pupil_x), int(right_pupil_y)))

    return left_pupil_landmark, right_pupil_landmark


def get_eye_landmarks(rgb_image, detection_result, pupil_scale_factor):
    """Returns eye landmarks from input image

    Args:
        rgb_image (numpy Array): Input image as image.numpy_view()
        detection_result: Detection result obtained as detection_result = detector.detect(image) from mediapipe

        pupil_scale_factor (int): Iris landmarks scale factor

    Returns:
        dict: Dictionary containing all landmarks information structured as: {"left_iris_landmarks":[],"left_iris_center":(),"left_pupil_landmarks":[],"right_iris_landmarks":[],"right_iris_center":(),"right_pupil_landmarks":[]}
        where:
            left_iris_landmark (List[tuple(int,int)]): List of 4 tuples containing left iris landmarks coordinates i.e. [(x1,y1),...,(x4,y4)]
            left_iris_center (tuple(int,int)): Tuple containing left iris center i.e. (x,y)
            right_iris_landmark (List[tuple(int,int)]): List of 4 tuples containing right iris landmarks coordinates i.e. [(x1,y1),...,(x4,y4)]
            right_iris_center (tuple(int,int)): Tuple containing right iris center i.e. (x,y)
            left_pupil_landmark (List[tuple(int,int)]): List of 4 tuples containing left pupil landmarks coordinates i.e. [(x1,y1),...,(x4,y4)] (obtained as left_iris_landmarks/pupil_scale_factor)
            right_iris_landmark (List[tuple(int,int)]): List of 4 tuples containing right pupil landmarks coordinates i.e. [(x1,y1),...,(x4,y4)] (obtained as right_iris_landmarks/pupil_scale_factor)
        Example:
            eye_landmark = utilities.get_eye_landmarks(image.numpy_view(), detection_result, PUPIL_SCALE_FACTOR)
            annotated_image = eye_landmark_test(image.numpy_view(), eye_landmark)
            utilities.show_image(annotated_image,"Image",True)
    """
    face_landmarks_list = detection_result.face_landmarks
    annotated_image = np.copy(rgb_image)

    # Loop through the detected faces to visualize.
    for idx in range(len(face_landmarks_list)):
        face_landmarks = face_landmarks_list[idx]

        # Draw the face landmarks.
        face_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        face_landmarks_proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in face_landmarks
        ])

        # Define iris landmark indices (MediaPipe face mesh)
        # Left iris: 468-477 (5 points around iris + center)
        # Right iris: 473-477 (5 points around iris + center)
        left_iris = [469, 470, 471, 472]    # Left iris boundary points
        right_iris = [474, 475, 476, 477]   # Right iris boundary points
        left_iris_center = 468               # Left iris center
        right_iris_center = 473             # Right iris center

        # Combine all iris points
        iris_landmarks = left_iris + right_iris + \
            [left_iris_center, right_iris_center]
        iris_centers = [left_iris_center, right_iris_center]
        res = {"left_iris_landmarks": [], "left_iris_center": (), "left_pupil_landmarks": [
        ], "right_iris_landmarks": [], "right_iris_center": (), "right_pupil_landmarks": []}
    # Draw iris landmarks, pupil landmarks, and iris centers
        for i, landmark in enumerate(face_landmarks):
            if i in iris_landmarks:
                x = int(landmark.x * annotated_image.shape[1])
                y = int(landmark.y * annotated_image.shape[0])
                if i in left_iris:
                    res["left_iris_landmarks"].append((x, y))

                elif i in right_iris:
                    res["right_iris_landmarks"].append((x, y))

                elif i in iris_centers:
                    if i == left_iris_center:
                        res["left_iris_center"] = (x, y)
                    else:
                        res["right_iris_center"] = (x, y)
        if res["left_iris_landmarks"] and res["left_iris_center"] and res["right_iris_landmarks"] and res["right_iris_center"]:
        
            res["left_pupil_landmarks"], res["right_pupil_landmarks"] = get_pupils_landmark_from_iris(
                res["left_iris_landmarks"], res["left_iris_center"], res["right_iris_landmarks"], res["right_iris_center"], pupil_scale_factor)

            return res
        else:
            return False


def convert_points_to_yolo_bbox(points, image_width, image_height, square_bbox=False):
    """Take landmarks from mediapipe and makes a YOLO bounding box.

    Args:
        points (list): list of tuples containing mediapipe landmarks
        image_width (int): image width
        image_height (int): image height
        square_bbox (bool, optional): Ensure square bounding boxes if True. Defaults to False.
        Note: squares are built by taking the maximum between width and height as side length.

    Returns:
        tuple: Tuple containing YOLO bounding box. It is a square if square_bbox is True.
    """
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    x_min = min(x_coords)
    x_max = max(x_coords)
    y_min = min(y_coords)
    y_max = max(y_coords)
    x_center = ((x_min + x_max) / 2) / image_width
    y_center = ((y_min + y_max) / 2) / image_height
    width = (x_max - x_min) / image_width
    height = (y_max - y_min) / image_height
    if square_bbox:
        side = max(width, height)
        return x_center, y_center, side, side
    else:

        return x_center, y_center, width, height



def generate_yolo_labels(eye_landmark_dict, image_shape,square_bbox = False):
    """Take landmarks from mediapipe and return a list containing YOLO bounding boxes for a sample

    Args:
        eye_landmark_dict (dict): Dictionary containing all landmarks information structured as: {"left_iris_landmarks":[],"left_iris_center":(),"left_pupil_landmarks":[],"right_iris_landmarks":[],"right_iris_center":(),"right_pupil_landmarks":[]}
        where:
            left_iris_landmark (List[tuple(int,int)]): List of 4 tuples containing left iris landmarks coordinates i.e. [(x1,y1),...,(x4,y4)]
            left_iris_center (tuple(int,int)): Tuple containing left iris center i.e. (x,y)
            right_iris_landmark (List[tuple(int,int)]): List of 4 tuples containing right iris landmarks coordinates i.e. [(x1,y1),...,(x4,y4)]
            right_iris_center (tuple(int,int)): Tuple containing right iris center i.e. (x,y)
            left_pupil_landmark (List[tuple(int,int)]): List of 4 tuples containing left pupil landmarks coordinates i.e. [(x1,y1),...,(x4,y4)] (obtained as left_iris_landmarks/pupil_scale_factor)
            right_iris_landmark (List[tuple(int,int)]): List of 4 tuples containing right pupil landmarks coordinates i.e. [(x1,y1),...,(x4,y4)] (obtained as right_iris_landmarks/pupil_scale_factor)
        
        image_shape (tuple): image shape (height,width)
        square_bbox (bool, optional): Ensure square bounding boxes if True. Defaults to False.
        Note: squares are built by taking the maximum between width and height as side length.

    Returns:
        List: List containing YOLO bounding boxes for left and right iris and pupil. Square if square_bbox is True
    """
    image_height, image_width, _ = image_shape
    yolo_labels = []

    class_mapping = {
        "left_iris_landmarks": 0,
        "left_pupil_landmarks": 1,
        "right_iris_landmarks": 2,
        "right_pupil_landmarks": 3
    }

    for key, points in eye_landmark_dict.items():
        if key not in class_mapping:
            continue
        class_id = class_mapping[key]
        bbox = convert_points_to_yolo_bbox(
            points, image_width, image_height,square_bbox)
        yolo_labels.append(
            f"{class_id} {' '.join([str(round(v, 6)) for v in bbox])}")
    return yolo_labels


def save_yolo_labels_to_file(yolo_labels, output_path):
    """Save labels in yolo_labels into a txt

    Args:
        yolo_labels (List): List containing bounding boxes of left and right iris and pupil for a sample
        output_path (str): Path to save the .txt with the labels
    """
    with open(output_path, 'w') as f:
        for label in yolo_labels:
            print(label)
            f.write(label + "\n")


def show_image(image, window_name, color_conversion):
    if color_conversion:
        cv2.imshow(window_name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    else:

        cv2.imshow(window_name, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def write_list(elem_list, dest_folder, file_name):
    """Aux function for writing all the bounding boxes (in elem_list) for an image in a .txt file. The .txt file will have a row for each class.

    Args:
        elem_list (List): List of list of bounding boxes parameters.
        dest_folder (str): path where we want to save the .txt.
        file_name (str): Name we want to give to the .txt
    """
    with open(os.path.join(dest_folder, file_name + ".txt"), "a") as file:

        # Add class ID based on line index
        for class_id, bbox_params in enumerate(elem_list):
            line = f"{class_id} " + " ".join(map(str, bbox_params))
            file.write(line + "\n")


def write_dataset_yaml(src_folder, class_names, output_filename="data.yaml"):
    """Create yaml file of the dataset for YoLo

    Args:
        src_folder (str): Path to dataset folder
        class_names (List): Class list
        output_filename (str, optional): file output name. Defaults to "data.yaml".
    """
    # Definizione delle sottocartelle per train, val e test (se esiste)
    train_path = os.path.join(src_folder, "images/train")
    val_path = os.path.join(src_folder, "images/val")
    test_path = os.path.join(src_folder, "images/test")  # Opzionale

    # Creazione del dizionario per il file YAML
    data = {
        "path": src_folder,
        "train": train_path if os.path.exists(train_path) else None,
        "val": val_path if os.path.exists(val_path) else None,
        "test": test_path if os.path.exists(test_path) else None,
        "nc": len(class_names),
        "names": class_names
    }

    # Rimuove chiavi con valore None
    data = {k: v for k, v in data.items() if v is not None}

    # Scrittura del file YAML
    yaml_path = os.path.join(src_folder, output_filename)
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False)

    print(f"File YAML salvato in: {yaml_path}")


def create_sample(images_path, output_path, set, persona, detector,square_bbox=False):
    """
    Create a YoLo sample

    Args:
        images_path (str): Path to images folder
        output_path (str): .txt with labels destination
        set (str): sample belonging set {train,val,test} 
        persona (str): sample_id of the image
        detector: Mediapipe detector
        square_bbox (bool, optional): Ensure square bounding boxes if True. Defaults to False.
        Note: squares are built by taking the maximum between width and height as side length.

    Returns:
        bool: True if detection is successfull, False otherwise.
    """
    image = mp.Image.create_from_file(os.path.join(images_path, set, persona))
    detection_result = detector.detect(image)
    eye_landmark = get_eye_landmarks(
        image.numpy_view(), detection_result, PUPIL_SCALE_FACTOR)

    if detection_result and eye_landmark:
        yolo_labels = generate_yolo_labels(
            eye_landmark, image.numpy_view().shape,square_bbox)

        save_yolo_labels_to_file(yolo_labels, output_path)
        return True
    else:
        return False


def automatic_labelling(path,square_bbox=False):
    """Automatically label the dataset. Detect the eyes with mediapipe and creates bounding boxes in YOLO format

    Args:
        path (str): path to dataset
        square_bbox (bool, optional): Ensure square bounding boxes if True. Defaults to False.
        Note: squares are built by taking the maximum between width and height as side length.
    """
    images_path = os.path.join(path, "images")
    
    os.makedirs(os.path.join(path, "labels"), exist_ok=True)
    os.makedirs(os.path.join(path, "labels","test"), exist_ok=True)
    os.makedirs(os.path.join(path, "labels","val"), exist_ok=True)
    os.makedirs(os.path.join(path, "labels","train"), exist_ok=True)

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(base_options=base_options,
                                           output_face_blendshapes=True,
                                           output_facial_transformation_matrixes=True,
                                           num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(options)

    for set_ in os.listdir(images_path):
        print(set_)
        time.sleep(3)
        for persona in tqdm(os.listdir(os.path.join(images_path, set_))):
            output_path = os.path.join(
                path, "labels", set_, persona.split(".")[0]+".txt")
            success = create_sample(images_path, output_path, set_, persona, detector,square_bbox)

            if not success:
                # Deletes the image if no face landmarks are found
                os.remove(os.path.join(images_path, set_, persona))
                print(f"Deleted: {os.path.join(images_path,set_,persona)}")

    write_dataset_yaml(path+"/", ["l_iris", "l_pupil", "r_iris", "r_pupil"])
    print("YAML CREATED")
