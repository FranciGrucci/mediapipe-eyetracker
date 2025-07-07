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

    for idx in range(len(face_landmarks_list)):
        face_landmarks = face_landmarks_list[idx]

        face_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        face_landmarks_proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in face_landmarks
        ])

        # Define iris landmark indices 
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


def generate_yolo_labels(eye_landmark_dict, image_shape, square_bbox=False):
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
            points, image_width, image_height, square_bbox)
        yolo_labels.append(
            f"{class_id} {' '.join([str(round(v, 6)) for v in bbox])}")
    return yolo_labels


def save_yolo_labels_to_file(yolo_labels, output_path):
    """Save labels in yolo_labels into a .txt

    Args:
        yolo_labels (List): List containing bounding boxes of left and right iris and pupil for a sample
        output_path (str): Path to save the .txt with the labels
    """
    with open(output_path, 'w') as f:
        for label in yolo_labels:
            # print(label)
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
    
    train_path = os.path.join(src_folder, "images/train")
    val_path = os.path.join(src_folder, "images/val")
    test_path = os.path.join(src_folder, "images/test")  # Opzionale

    data = {
        "path": src_folder,
        "train": train_path if os.path.exists(train_path) else None,
        "val": val_path if os.path.exists(val_path) else None,
        "test": test_path if os.path.exists(test_path) else None,
        "nc": len(class_names),
        "names": class_names
    }

    data = {k: v for k, v in data.items() if v is not None}

    yaml_path = os.path.join(src_folder, output_filename)
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False)

    print(f"YAML saved in: {yaml_path}")


def create_sample(images_path, output_path, set, persona, detector, square_bbox=False):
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
            eye_landmark, image.numpy_view().shape, square_bbox)

        save_yolo_labels_to_file(yolo_labels, output_path)
        return True
    else:
        return False


def automatic_labelling(path, square_bbox=False):
    """Automatically label the dataset. Detect the eyes with MediaPipe and creates bounding boxes in YOLO format

    Args:
        path (str): path to dataset
        square_bbox (bool, optional): Ensure square bounding boxes if True. Defaults to False.
        Note: squares are built by taking the maximum between width and height as side length.
    """
    images_path = os.path.join(path, "images")

    os.makedirs(os.path.join(path, "labels"), exist_ok=True)
    os.makedirs(os.path.join(path, "labels", "test"), exist_ok=True)
    os.makedirs(os.path.join(path, "labels", "val"), exist_ok=True)
    os.makedirs(os.path.join(path, "labels", "train"), exist_ok=True)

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
            success = create_sample(
                images_path, output_path, set_, persona, detector, square_bbox)

            if not success:
                # Deletes the image if no face landmarks are found
                os.remove(os.path.join(images_path, set_, persona))
                print(f"Deleted: {os.path.join(images_path, set_, persona)}")

    write_dataset_yaml(path+"/", ["l_iris", "l_pupil", "r_iris", "r_pupil"])
    print("YAML CREATED")


def automatic_video_labelling(video_path, output_labels_path, square_bbox=False, save_frames=False, frames_output_path=None):
    """Automatically label a video by detecting eyes with mediapipe and creating bounding boxes in YOLO format for each frame

    Args:
        video_path (str): Path to input video file
        output_labels_path (str): Path to directory where label files will be saved
        square_bbox (bool, optional): Ensure square bounding boxes if True. Defaults to False.
        save_frames (bool, optional): Whether to save frame images. Defaults to False.
        frames_output_path (str, optional): Path to save frame images if save_frames is True. Defaults to None.

    Returns:
        dict: Statistics about the labeling process (total_frames, successful_detections, failed_detections)
    """
    import cv2
    import os
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from tqdm import tqdm
    from const import MODEL_PATH, PUPIL_SCALE_FACTOR

    # Create output directory
    os.makedirs(output_labels_path, exist_ok=True)
    if save_frames and frames_output_path:
        os.makedirs(frames_output_path, exist_ok=True)

    # Initialize MediaPipe detector
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(base_options=base_options,
                                           output_face_blendshapes=True,
                                           output_facial_transformation_matrixes=True,
                                           num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(options)

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    # Get video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"Processing video: {video_path}")
    print(f"Total frames: {total_frames}, FPS: {fps}")

    successful_detections = 0
    failed_detections = 0
    frame_count = 0

    # Process each frame
    with tqdm(total=total_frames, desc="Processing frames") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Create MediaPipe Image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            try:
                # Detect face landmarks
                detection_result = detector.detect(mp_image)

                # Get eye landmarks
                eye_landmark = get_eye_landmarks(
                    rgb_frame, detection_result, PUPIL_SCALE_FACTOR)

                if eye_landmark:
                    # Generate YOLO labels
                    yolo_labels = generate_yolo_labels(
                        eye_landmark, rgb_frame.shape, square_bbox)

                    # Save labels to file
                    label_filename = f"frame_{frame_count:06d}.txt"
                    label_path = os.path.join(
                        output_labels_path, label_filename)
                    save_yolo_labels_to_file(yolo_labels, label_path)

                    # Optionally save frame image
                    if save_frames and frames_output_path:
                        frame_filename = f"frame_{frame_count:06d}.jpg"
                        frame_path = os.path.join(
                            frames_output_path, frame_filename)
                        cv2.imwrite(frame_path, frame)

                    successful_detections += 1
                else:
                    failed_detections += 1

            except Exception as e:
                print(f"Error processing frame {frame_count}: {e}")
                failed_detections += 1

            frame_count += 1
            pbar.update(1)

    # Release video capture
    cap.release()

    # Print statistics
    print(f"\nLabeling completed!")
    print(f"Total frames processed: {frame_count}")
    print(f"Successful detections: {successful_detections}")
    print(f"Failed detections: {failed_detections}")
    print(f"Success rate: {successful_detections/frame_count*100:.2f}%")

    return {
        'total_frames': frame_count,
        'successful_detections': successful_detections,
        'failed_detections': failed_detections,
        'success_rate': successful_detections/frame_count*100 if frame_count > 0 else 0
    }


def draw_eye_landmarks_on_frame(frame, eye_landmark_dict):
    """Draw eye landmarks and bounding circles on a frame

    Args:
        frame (numpy.ndarray): Input frame (BGR format)
        eye_landmark_dict (dict): Dictionary containing eye landmarks

    Returns:
        numpy.ndarray: Annotated frame
    """
    import cv2

    if not eye_landmark_dict:
        return frame

    annotated_frame = frame.copy()

    # Colors for different elements (BGR format)
    colors = {
        'left_iris': (0, 255, 0),      # Blue
        'right_iris': (0, 255, 0),     # Green
        'left_pupil': (0, 0, 255),     # Red
        'right_pupil': (255, 0, 255),  # Magenta
        'centers': (0, 255, 255)       # Yellow
    }

    # Draw iris landmarks and bounding circles
    if eye_landmark_dict.get('left_iris_landmarks'):
        points = eye_landmark_dict['left_iris_landmarks']
        # Draw landmarks
        # for point in points:
        #     cv2.circle(annotated_frame, point, 1, colors['left_iris'], -1)
        # Draw bounding circle
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        # Calculate circle from bounding box
        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2
        radius = max(x_max - x_min, y_max - y_min) // 2

        cv2.circle(annotated_frame, (center_x, center_y),
                   radius, colors['left_iris'], 1)
        # cv2.putText(annotated_frame, 'L_IRIS', (center_x, center_y-radius-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['left_iris'], 1)

    if eye_landmark_dict.get('right_iris_landmarks'):
        points = eye_landmark_dict['right_iris_landmarks']
        # Draw landmarks
        # for point in points:
        #     cv2.circle(annotated_frame, point, 2, colors['right_iris'], -1)
        # Draw bounding circle
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        # Calculate circle from bounding box
        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2
        radius = max(x_max - x_min, y_max - y_min) // 2

        cv2.circle(annotated_frame, (center_x, center_y),
                   radius, colors['right_iris'], 1)
        # cv2.putText(annotated_frame, 'R_IRIS', (center_x, center_y-radius-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['right_iris'], 1)

    # Draw pupil landmarks and bounding circles
    if eye_landmark_dict.get('left_pupil_landmarks'):
        points = eye_landmark_dict['left_pupil_landmarks']
        # Draw landmarks
        # for point in points:
        #     cv2.circle(annotated_frame, point, 1, colors['left_pupil'], -1)
        # Draw bounding circle
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        # Calculate circle from bounding box
        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2
        radius = max(x_max - x_min, y_max - y_min) // 2

        cv2.circle(annotated_frame, (center_x, center_y),
                   radius, colors['left_pupil'], 1)
        # cv2.putText(annotated_frame, 'L_PUPIL', (center_x, center_y-radius-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['left_pupil'], 1)

    if eye_landmark_dict.get('right_pupil_landmarks'):
        points = eye_landmark_dict['right_pupil_landmarks']
        # Draw landmarks
        # for point in points:
        #     cv2.circle(annotated_frame, point,1, colors['right_pupil'], -1)
        # Draw bounding circle
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        # Calculate circle from bounding box
        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2
        radius = max(x_max - x_min, y_max - y_min) // 2

        cv2.circle(annotated_frame, (center_x, center_y),
                   radius, colors['right_pupil'], 1)
        # cv2.putText(annotated_frame, 'R_PUPIL', (center_x, center_y-radius-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['right_pupil'], 1)

    # Draw iris centers
    if eye_landmark_dict.get('left_iris_center'):
        center = eye_landmark_dict['left_iris_center']
        cv2.circle(annotated_frame, center, 1, colors['centers'], -1)
        # cv2.putText(annotated_frame, 'L_CENTER', (center[0]+5, center[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors['centers'], 1)

    if eye_landmark_dict.get('right_iris_center'):
        center = eye_landmark_dict['right_iris_center']
        cv2.circle(annotated_frame, center, 1, colors['centers'], -1)
        # cv2.putText(annotated_frame, 'R_CENTER', (center[0]+5, center[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors['centers'], 1)

    return annotated_frame

# def visualize_video_with_mediapipe(video_path, window_name="MediaPipe Eye Detection", show_fps=True, save_output=False, output_path=None):
#     """Visualize video with live MediaPipe eye detection and labeling

#     Args:
#         video_path (str): Path to input video file
#         window_name (str): Name of the display window
#         show_fps (bool): Whether to display FPS counter
#         save_output (bool): Whether to save annotated video
#         output_path (str): Path for output video (optional, will auto-generate if None)

#     Controls:
#         - Press 'q' to quit
#         - Press 'p' to pause/unpause
#         - Press 's' to save current frame
#         - Press 'r' to reset to beginning
#         - Press 'v' to toggle video recording on/off
#     """
#     import cv2
#     import mediapipe as mp
#     from mediapipe.tasks import python
#     from mediapipe.tasks.python import vision
#     import time
#     import os
#     from const import MODEL_PATH, PUPIL_SCALE_FACTOR

#     # Initialize MediaPipe detector
#     base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
#     options = vision.FaceLandmarkerOptions(base_options=base_options,
#                                            output_face_blendshapes=True,
#                                            output_facial_transformation_matrixes=True,
#                                            num_faces=1)
#     detector = vision.FaceLandmarker.create_from_options(options)

#     # Open video
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise ValueError(f"Could not open video file: {video_path}")

#     # Get video properties
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

#     print(f"Video properties: {frame_width}x{frame_height}, {fps} FPS, {total_frames} frames")

#     # Setup video writer if saving is enabled
#     video_writer = None
#     recording = save_output

#     if save_output:
#         if output_path is None:
#             # Auto-generate output filename
#             base_name = os.path.splitext(os.path.basename(video_path))[0]
#             output_path = f"{base_name}_annotated.mp4"

#         # Define codec and create VideoWriter
#         fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#         video_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

#         if not video_writer.isOpened():
#             print(f"Warning: Could not open video writer for {output_path}")
#             recording = False
#         else:
#             print(f"Recording enabled: Output will be saved to {output_path}")

#     print("Controls:")
#     print("- Press 'q' to quit")
#     print("- Press 'p' to pause/unpause")
#     print("- Press 's' to save current frame")
#     print("- Press 'r' to reset to beginning")
#     print("- Press 'v' to toggle video recording on/off")

#     # Initialize variables
#     paused = False
#     frame_count = 0
#     detection_count = 0
#     recorded_frames = 0
#     start_time = time.time()

#     while True:
#         if not paused:
#             ret, frame = cap.read()
#             if not ret:
#                 print("End of video reached")
#                 break

#             frame_count += 1
#             current_frame = frame.copy()

#             # Convert BGR to RGB for MediaPipe
#             rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

#             try:
#                 # Detect face landmarks
#                 detection_result = detector.detect(mp_image)

#                 # Get eye landmarks
#                 eye_landmark = get_eye_landmarks(rgb_frame, detection_result, PUPIL_SCALE_FACTOR)

#                 if eye_landmark:
#                     # Draw landmarks on frame
#                     current_frame = draw_eye_landmarks_on_frame(current_frame, eye_landmark)
#                     detection_count += 1

#                 #     # Add detection status
#                 #     cv2.putText(current_frame, "DETECTED", (10, 30),
#                 #               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
#                 # else:
#                 #     cv2.putText(current_frame, "NO DETECTION", (10, 30),
#                 #               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

#             except Exception as e:
#                 cv2.putText(current_frame, f"ERROR: {str(e)[:50]}", (10, 30),
#                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

#             # # Add frame info
#             # cv2.putText(current_frame, f"Frame: {frame_count}/{total_frames}", (10, frame_height - 90),
#             #            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
#             # cv2.putText(current_frame, f"Detections: {detection_count}", (10, frame_height - 60),
#             #            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

#             # # Add recording status
#             # if recording and video_writer:
#             #     cv2.putText(current_frame, f"REC: {recorded_frames}", (10, frame_height - 30),
#             #                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
#             #     cv2.circle(current_frame, (frame_width - 30, 30), 10, (0, 0, 255), -1)  # Red recording dot
#             # else:
#             #     cv2.putText(current_frame, "NOT RECORDING", (10, frame_height - 30),
#             #                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)

#             # Add FPS counter
#             if show_fps and frame_count > 0:
#                 elapsed_time = time.time() - start_time
#                 progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0
#                 processing_fps = frame_count / elapsed_time if elapsed_time > 0 else 0

#                 # Add processing info to frame
#                 cv2.putText(current_frame, f'Frame: {frame_count}/{total_frames} ({progress:.1f}%)',
#                         (10, frame_height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
#                 cv2.putText(current_frame, f'Avg FPS: {processing_fps:.2f}',
#                         (10, frame_height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


#             # Write frame to video file if recording
#             if recording and video_writer:
#                 video_writer.write(current_frame)
#                 recorded_frames += 1

#         # Display frame
#         cv2.imshow(window_name, current_frame)

#         # Handle key presses
#         key = cv2.waitKey(1) & 0xFF

#         if key == ord('q'):
#             break
#         elif key == ord('p'):
#             paused = not paused
#             print(f"{'Paused' if paused else 'Resumed'}")
#         elif key == ord('s'):
#             # Save current frame
#             save_path = f"saved_frame_{frame_count:06d}.jpg"
#             cv2.imwrite(save_path, current_frame)
#             print(f"Frame saved as: {save_path}")
#         elif key == ord('r'):
#             # Reset to beginning
#             cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
#             frame_count = 0
#             detection_count = 0
#             recorded_frames = 0
#             start_time = time.time()
#             paused = False
#             print("Video reset to beginning")
#         elif key == ord('v'):
#             # Toggle video recording
#             if video_writer is None:
#                 # Initialize video writer
#                 if output_path is None:
#                     base_name = os.path.splitext(os.path.basename(video_path))[0]
#                     output_path = f"{base_name}_annotated_{int(time.time())}.mp4"

#                 fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#                 video_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

#                 if video_writer.isOpened():
#                     recording = True
#                     recorded_frames = 0
#                     print(f"Recording started: {output_path}")
#                 else:
#                     print("Failed to initialize video writer")
#                     video_writer = None
#             else:
#                 # Toggle recording state
#                 recording = not recording
#                 if recording:
#                     print("Recording resumed")
#                 else:
#                     print("Recording paused")

#     # Cleanup
#     cap.release()
#     if video_writer:
#         video_writer.release()
#         print(f"Video saved: {output_path} ({recorded_frames} frames)")
#     cv2.destroyAllWindows()

#     # Print final statistics
#     elapsed_time = time.time() - start_time
#     print(f"\nPlayback completed:")
#     print(f"Total frames processed: {frame_count}")
#     print(f"Successful detections: {detection_count}")
#     print(f"Detection rate: {detection_count/frame_count*100:.2f}%")
#     print(f"Average FPS: {frame_count/elapsed_time:.2f}")
#     if recorded_frames > 0:
#         print(f"Frames recorded: {recorded_frames}")
def visualize_video_with_mediapipe(video_path, window_name="MediaPipe Eye Detection", show_fps=True, save_output=False, output_path=None):
    """Visualize video with live MediaPipe eye detection and labeling

    Args:
        video_path (str): Path to input video file
        window_name (str): Name of the display window
        show_fps (bool): Whether to display FPS counter
        save_output (bool): Whether to save annotated video
        output_path (str): Path for output video (optional, will auto-generate if None)

    Controls:
        - Press 'q' to quit
        - Press 'p' to pause/unpause
        - Press 's' to save current frame
        - Press 'r' to reset to beginning
        - Press 'v' to toggle video recording on/off
    """
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    import time
    import os
    from const import MODEL_PATH, PUPIL_SCALE_FACTOR

    # Initialize MediaPipe detector
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(base_options=base_options,
                                           output_face_blendshapes=True,
                                           output_facial_transformation_matrixes=True,
                                           num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(options)

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    # Get video properties with better FPS handling
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Validate and handle FPS
    if not fps or fps <= 0:
        print("Warning: Invalid FPS detected, defaulting to 30 FPS")
        fps = 30.0

    duration = total_frames / fps if total_frames > 0 else 0

    print(
        f"Video properties: {frame_width}x{frame_height}, {fps:.2f} FPS, {total_frames} frames")
    print(f"Duration: {duration:.2f} seconds")

    # Setup video writer if saving is enabled
    video_writer = None
    recording = save_output

    if save_output:
        if output_path is None:
            # Auto-generate output filename
            base_name = os.path.splitext(os.path.basename(video_path))[0]
            output_path = f"{base_name}_annotated.mp4"

        # Define codec and create VideoWriter with proper FPS
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(
            output_path, fourcc, fps, (frame_width, frame_height))

        if not video_writer.isOpened():
            print(f"Warning: Could not open video writer for {output_path}")
            recording = False
        else:
            print(f"Recording enabled: Output will be saved to {output_path}")

    print("Controls:")
    print("- Press 'q' to quit")
    print("- Press 'p' to pause/unpause")
    print("- Press 's' to save current frame")
    print("- Press 'r' to reset to beginning")
    print("- Press 'v' to toggle video recording on/off")

    # Enhanced FPS calculation variables
    paused = False
    frame_count = 0
    detection_count = 0
    recorded_frames = 0

    # High-precision timing with OpenCV
    start_time = cv2.getTickCount()
    last_progress_time = start_time

    # Instantaneous FPS calculation (rolling window)
    fps_counter = 0
    fps_timer = cv2.getTickCount()
    current_fps = 0.0
    instantaneous_fps = 0.0

    # Performance monitoring
    detection_times = []

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("End of video reached")
                break

            frame_count += 1
            current_frame = frame.copy()

            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Time the detection process
            detection_start = cv2.getTickCount()

            try:
                # Detect face landmarks
                detection_result = detector.detect(mp_image)

                # Get eye landmarks
                eye_landmark = get_eye_landmarks(
                    rgb_frame, detection_result, PUPIL_SCALE_FACTOR)

                if eye_landmark:
                    # Draw landmarks on frame
                    current_frame = draw_eye_landmarks_on_frame(
                        current_frame, eye_landmark)
                    detection_count += 1

            except Exception as e:
                cv2.putText(current_frame, f"ERROR: {str(e)[:50]}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Record detection time
            detection_end = cv2.getTickCount()
            detection_time = (detection_end - detection_start) / \
                cv2.getTickFrequency()
            detection_times.append(detection_time)

            # Keep only last 100 detection times for average calculation
            if len(detection_times) > 100:
                detection_times.pop(0)

            # Calculate current processing times
            current_time = cv2.getTickCount()
            elapsed_time = (current_time - start_time) / cv2.getTickFrequency()

            # Calculate average FPS (more precise than original)
            processing_fps = frame_count / elapsed_time if elapsed_time > 0 else 0

            # Calculate instantaneous FPS (rolling 30-frame window like YOLO)
            fps_counter += 1
            if fps_counter >= 30:
                time_for_30_frames = (
                    current_time - fps_timer) / cv2.getTickFrequency()
                instantaneous_fps = 30 / time_for_30_frames if time_for_30_frames > 0 else 0
                fps_timer = current_time
                fps_counter = 0

            # Calculate progress and ETA
            progress = (frame_count / total_frames) * \
                100 if total_frames > 0 else 0

            # Calculate ETA
            if processing_fps > 0:
                remaining_frames = total_frames - frame_count
                eta_seconds = remaining_frames / processing_fps
                eta_minutes = eta_seconds / 60

                if eta_minutes > 1:
                    eta_str = f"ETA: {eta_minutes:.1f}min"
                else:
                    eta_str = f"ETA: {eta_seconds:.0f}s"
            else:
                eta_str = "ETA: calc..."

            # Calculate processing speed relative to real-time
            realtime_duration = frame_count / fps if fps > 0 else 0
            speed_factor = realtime_duration / elapsed_time if elapsed_time > 0 else 0

            # Calculate average detection time
            avg_detection_time = sum(detection_times) / \
                len(detection_times) if detection_times else 0

            # Add enhanced FPS and performance info
            if show_fps and frame_count > 0:
                # Main progress info
                cv2.putText(current_frame, f'Frame: {frame_count}/{total_frames} ({progress:.1f}%)',
                            (10, frame_height - 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # FPS information
                cv2.putText(current_frame, f'Avg FPS: {processing_fps:.2f}',
                            (10, frame_height - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # Show instantaneous FPS only after first 30 frames
                if frame_count >= 30:
                    cv2.putText(current_frame, f'Inst FPS: {instantaneous_fps:.2f}',
                                (10, frame_height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # Performance metrics
                cv2.putText(current_frame, f'Speed: {speed_factor:.2f}x | Det: {avg_detection_time*1000:.1f}ms',
                            (10, frame_height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # ETA (top right)
                cv2.putText(current_frame, eta_str,
                            (frame_width - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # Detection rate
                detection_rate = (detection_count / frame_count) * \
                    100 if frame_count > 0 else 0
                cv2.putText(current_frame, f'Detect: {detection_rate:.1f}%',
                            (frame_width - 150, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Add recording status
            if recording and video_writer:
                cv2.putText(current_frame, f"REC: {recorded_frames}", (frame_width - 150, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.circle(current_frame, (frame_width - 30, 30),
                           8, (0, 0, 255), -1)  # Red recording dot

            # Write frame to video file if recording
            if recording and video_writer:
                video_writer.write(current_frame)
                recorded_frames += 1

            # Print progress periodically (every 100 frames or every 2 seconds)
            time_since_last_progress = (
                current_time - last_progress_time) / cv2.getTickFrequency()
            if (frame_count % 100 == 0) or (time_since_last_progress >= 2.0):
                print(f"Processed {frame_count}/{total_frames} frames ({progress:.1f}%) - "
                      f"Avg FPS: {processing_fps:.2f} - Inst FPS: {instantaneous_fps:.2f} - {eta_str}")
                last_progress_time = current_time

        # Display frame
        cv2.imshow(window_name, current_frame)

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            if paused:
                pause_start = cv2.getTickCount()
                print("Paused")
            else:
                pause_end = cv2.getTickCount()
                # Adjust timing to account for pause duration
                pause_duration = pause_end - pause_start
                start_time += pause_duration
                fps_timer += pause_duration
                last_progress_time += pause_duration
                print("Resumed")
        elif key == ord('s'):
            # Save current frame
            save_path = f"saved_frame_{frame_count:06d}.jpg"
            cv2.imwrite(save_path, current_frame)
            print(f"Frame saved as: {save_path}")
        elif key == ord('r'):
            # Reset to beginning
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_count = 0
            detection_count = 0
            recorded_frames = 0
            start_time = cv2.getTickCount()
            fps_timer = cv2.getTickCount()
            last_progress_time = start_time
            fps_counter = 0
            current_fps = 0.0
            instantaneous_fps = 0.0
            detection_times.clear()
            paused = False
            print("Video reset to beginning")
        elif key == ord('v'):
            # Toggle video recording
            if video_writer is None:
                # Initialize video writer
                if output_path is None:
                    base_name = os.path.splitext(
                        os.path.basename(video_path))[0]
                    output_path = f"{base_name}_annotated_{int(time.time())}.mp4"

                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(
                    output_path, fourcc, fps, (frame_width, frame_height))

                if video_writer.isOpened():
                    recording = True
                    recorded_frames = 0
                    print(f"Recording started: {output_path}")
                else:
                    print("Failed to initialize video writer")
                    video_writer = None
            else:
                # Toggle recording state
                recording = not recording
                if recording:
                    print("Recording resumed")
                else:
                    print("Recording paused")

    # Cleanup
    cap.release()
    if video_writer:
        video_writer.release()
        print(f"Video saved: {output_path} ({recorded_frames} frames)")
    cv2.destroyAllWindows()

    # Enhanced final statistics
    end_time = cv2.getTickCount()
    total_time = (end_time - start_time) / cv2.getTickFrequency()
    avg_fps = frame_count / total_time if total_time > 0 else 0

    # Calculate processing speed relative to real-time
    realtime_duration = frame_count / fps if fps > 0 else 0
    speed_factor = realtime_duration / total_time if total_time > 0 else 0

    # Detection statistics
    detection_rate = (detection_count / frame_count) * \
        100 if frame_count > 0 else 0
    avg_detection_time = sum(detection_times) / \
        len(detection_times) if detection_times else 0

    print(f"\n{'='*60}")
    print(f"PROCESSING COMPLETED")
    print(f"{'='*60}")
    print(f"Total frames processed: {frame_count}")
    print(f"Processing time: {total_time:.2f} seconds")
    print(f"Average processing FPS: {avg_fps:.2f}")
    print(f"Processing speed: {speed_factor:.2f}x real-time")
    print(f"Successful detections: {detection_count}")
    print(f"Detection rate: {detection_rate:.2f}%")
    print(f"Average detection time: {avg_detection_time*1000:.2f}ms per frame")

    if recorded_frames > 0:
        print(f"Frames recorded: {recorded_frames}")
        print(f"Output saved to: {output_path}")

    return {
        'total_frames': frame_count,
        'processing_time': total_time,
        'avg_fps': avg_fps,
        'speed_factor': speed_factor,
        'detection_count': detection_count,
        'detection_rate': detection_rate,
        'avg_detection_time': avg_detection_time,
        'output_path': output_path if recorded_frames > 0 else None
    }

# Example usage functions


def save_annotated_video(input_video_path, output_video_path=None):
    """Convenience function to process and save annotated video without display

    Args:
        input_video_path (str): Path to input video
        output_video_path (str): Path for output video (optional)
    """
    visualize_video_with_mediapipe(
        video_path=input_video_path,
        save_output=True,
        output_path=output_video_path,
        show_fps=False
    )


def preview_with_save_option(input_video_path):
    """Preview video with option to save during playback

    Args:
        input_video_path (str): Path to input video
    """
    visualize_video_with_mediapipe(
        video_path=input_video_path,
        save_output=False,  # Can be toggled during playback with 'v'
        show_fps=True
    )


def visualize_webcam_with_mediapipe(window_name="MediaPipe Eye Detection", show_fps=True, save_output=False, output_path=None):
    """
    Visualize live webcam with MediaPipe eye detection and labeling.

    Controls:
        - Press 'q' to quit
        - Press 'p' to pause/unpause
        - Press 's' to save current frame
        - Press 'v' to toggle video recording on/off
    """
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    import time
    import os
    from const import MODEL_PATH, PUPIL_SCALE_FACTOR

    # Initialize MediaPipe detector
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    # Open webcam (use 0 for default camera)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    print(f"Webcam resolution: {frame_width}x{frame_height}, FPS: {fps:.2f}")

    # Video writer setup
    video_writer = None
    recording = save_output
    recorded_frames = 0

    if save_output:
        if output_path is None:
            timestamp = int(time.time())
            output_path = f"webcam_annotated_{timestamp}.mp4"

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

        if not video_writer.isOpened():
            print(f"Failed to open video writer: {output_path}")
            recording = False
        else:
            print(f"Recording started. Saving to {output_path}")

    paused = False
    frame_count = 0
    detection_count = 0
    detection_times = []

    # FPS monitoring
    start_time = cv2.getTickCount()
    fps_counter = 0
    fps_timer = cv2.getTickCount()
    instantaneous_fps = 0.0

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("Webcam read failed.")
                break

            frame_count += 1
            current_frame = frame.copy()

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Detection timing
            detection_start = cv2.getTickCount()
            try:
                detection_result = detector.detect(mp_image)
                eye_landmark = get_eye_landmarks(rgb_frame, detection_result, PUPIL_SCALE_FACTOR)
                if eye_landmark:
                    current_frame = draw_eye_landmarks_on_frame(current_frame, eye_landmark)
                    detection_count += 1
            except Exception as e:
                cv2.putText(current_frame, f"ERROR: {str(e)[:50]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            detection_end = cv2.getTickCount()
            detection_time = (detection_end - detection_start) / cv2.getTickFrequency()
            detection_times.append(detection_time)
            if len(detection_times) > 100:
                detection_times.pop(0)

            # Calculate FPS
            elapsed_time = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
            avg_fps = frame_count / elapsed_time if elapsed_time > 0 else 0

            fps_counter += 1
            if fps_counter >= 30:
                now = cv2.getTickCount()
                dt = (now - fps_timer) / cv2.getTickFrequency()
                instantaneous_fps = 30 / dt if dt > 0 else 0
                fps_timer = now
                fps_counter = 0

            # Overlay performance metrics
            if show_fps:
                cv2.putText(current_frame, f"Avg FPS: {avg_fps:.2f}", (10, frame_height - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(current_frame, f"Inst FPS: {instantaneous_fps:.2f}", (10, frame_height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(current_frame, f"Detect Time: {sum(detection_times)/len(detection_times)*1000:.1f}ms", (10, frame_height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if recording and video_writer:
                video_writer.write(current_frame)
                recorded_frames += 1
                cv2.circle(current_frame, (frame_width - 30, 30), 8, (0, 0, 255), -1)
                cv2.putText(current_frame, f"REC", (frame_width - 90, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Show frame
        cv2.imshow(window_name, current_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            print("Paused" if paused else "Resumed")
        elif key == ord('s'):
            filename = f"webcam_frame_{frame_count:06d}.jpg"
            cv2.imwrite(filename, current_frame)
            print(f"Frame saved: {filename}")
        elif key == ord('v'):
            if video_writer is None:
                timestamp = int(time.time())
                output_path = f"webcam_recording_{timestamp}.mp4"
                video_writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))
                if video_writer.isOpened():
                    recording = True
                    print(f"Recording started: {output_path}")
            else:
                recording = not recording
                print("Recording resumed" if recording else "Recording paused")

    # Cleanup
    cap.release()
    if video_writer:
        video_writer.release()
        print(f"Video saved: {output_path} ({recorded_frames} frames)")
    cv2.destroyAllWindows()
