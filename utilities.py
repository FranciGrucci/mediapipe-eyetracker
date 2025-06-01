import numpy as np
from mediapipe.framework.formats import landmark_pb2
import cv2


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

    res["left_pupil_landmarks"], res["right_pupil_landmarks"] = get_pupils_landmark_from_iris(
        res["left_iris_landmarks"], res["left_iris_center"], res["right_iris_landmarks"], res["right_iris_center"], pupil_scale_factor)

    return res


def convert_points_to_yolo_bbox(points, image_width, image_height, class_id):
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
    return x_center, y_center, width, height


def generate_yolo_labels(eye_landmark_dict, image_shape):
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
            points, image_width, image_height, class_id)
        yolo_labels.append(
            f"{class_id} {' '.join([str(round(v, 6)) for v in bbox])}")
    return yolo_labels


def save_yolo_labels_to_file(yolo_labels, output_path):
    with open(output_path, 'w') as f:
        for label in yolo_labels:
            f.write(label + "\n")


def show_image(image, window_name, color_conversion):
    if color_conversion:
        cv2.imshow(window_name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    else:

        cv2.imshow(window_name, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
