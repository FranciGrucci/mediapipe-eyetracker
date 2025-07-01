import os
import glob
import numpy as np
from tqdm import tqdm
from sklearn.metrics import mean_squared_error
from PIL import Image
import cv2
import time
class Comparator():
    def __init__(self, gt_dir, pred_dir, image_dir):
        """Comparator init function

        Args:
            gt_dir (str): Ground truth labels .txt directory
            pred_dir (str): Predictions labels .txt directory
            image_dir (str): Test image dir
        """
        self.gt_dir = gt_dir
        self.pred_dir = pred_dir
        self.image_dir = image_dir

    def bbox_to_center(self, bboxes):
        """Return the center of the bounding box

        Args:
            bbox (List[float]): List of bounding box values

        Returns:
            [(x,y)]: List of center coordinates    
        """
        centers = []
        for bbox in bboxes:
            if bbox:
                x_min, y_min, width, height = bbox
                x_center = x_min + width / 2
                y_center = y_min + height / 2
                centers.append([x_center, y_center])
            else:
                centers.append(None)

        return centers

    def yolo_to_pixel_coords(self, yolo_coords, img_height, img_width):
        """
        Convert YOLO normalized coordinates to pixel coordinates.

        Args:
            yolo_coords (list): [x_center, y_center, width, height] in normalized format
            img_height (int): Image height in pixels
            img_width (int): Image width in pixels

        Returns:
            list: [x_min, y_min, x_max, y_max] in pixel coordinates
        """
        if not yolo_coords or len(yolo_coords) != 4:
            return None

        x_center_norm, y_center_norm, width_norm, height_norm = yolo_coords

        # Convert to pixel coordinates
        x_center = x_center_norm * img_width
        y_center = y_center_norm * img_height
        width = width_norm * img_width
        height = height_norm * img_height

        # Calculate bounding box corners
        x_min = x_center - width / 2
        y_min = y_center - height / 2
        x_max = x_center + width / 2
        y_max = y_center + height / 2

        return [x_min, y_min, x_max, y_max]
    def yolo_to_pixel_coords2(self, yolo_coords, img_height, img_width):
        """
        Convert YOLO normalized coordinates to pixel coordinates.

        Args:
            yolo_coords (list): [x_center, y_center, width, height] in normalized format
            img_height (int): Image height in pixels
            img_width (int): Image width in pixels

        Returns:
            list: [x_min, y_min, x_max, y_max] in pixel coordinates
        """
        if not yolo_coords or len(yolo_coords) != 4:
            return None

        x_center_norm, y_center_norm, width_norm, height_norm = yolo_coords

        # Convert to pixel coordinates
        x_center = x_center_norm #* img_width
        y_center = y_center_norm #* img_height
        width = width_norm #* img_width
        height = height_norm# * img_height

        # Calculate bounding box corners
        x_min = x_center - width / 2
        y_min = y_center - height / 2
        x_max = x_center + width / 2
        y_max = y_center + height / 2

        return [x_min, y_min, x_max, y_max]

    def read_class_id(self, txt_path):
        """Read .txt containing yolo labels and return class id. Input .txt is expected to have maximum 4 classes in sorted order.

        Args:
            txt_path (str): .txt path

        Returns:
            ndarray: Numpy array containing all read labels in YoLo format
        """
        boxes = []
        classes = []
        with open(txt_path, 'r') as f:
            for line in f.readlines():
                parts = list(map(float, line.strip().split()))
                class_id = parts[0]
                classes.append(class_id)
                if (class_id == 4):
                    boxes.append(None)
                else:

                    boxes.append(parts[1:])
        if len(boxes) != 4 or len(boxes) != 4:
            print(
                f"Warning: not 4 lines in  {txt_path}")
        return np.array(classes), boxes

    def get_image_shape(self, img_path):
        """
        Get image dimensions (height, width).

        Args:
            img_path (str): Path to image file

        Returns:
            tuple: (height, width) of the image
        """

        with Image.open(img_path) as img:
            width, height = img.size
            return height, width

    def find_corresponding_image(self, txt_filename):
        """
        Find the corresponding image file for a given txt filename.

        Args:
            txt_filename (str): Name of the txt file (without path)

        Returns:
            str: Path to corresponding image file, or None if not found
        """
        base_name = os.path.splitext(txt_filename)[0]

        extensions = '.jpg'  # , '.jpeg', '.png', '.bmp', '.tiff', '.tif']

        img_path = os.path.join(self.image_dir, base_name + extensions)
        if os.path.exists(img_path):
            return img_path

        else:

            return None

    def evaluate(self):
        """Perform the comparison between all the .txt in ground truth folder and prediction folder

        Args:
            gt_dir (str): Ground truth folder path 
            pred_dir (str): Prediction folder path
            class_names (List[str], optional): List containing class names. Defaults to None.
            iou_thresholds (ndarray, optional): Array containing iou thresholds. Defaults to np.linspace(0.5, 0.95, 10).
        """
        stats = {
            "left_iris": {
                "true": [],
                "predictions": []
            },
            "left_pupil": {
                "true": [],
                "predictions": []
            },
            "right_iris": {
                "true": [],
                "predictions": []
            },
            "right_pupil": {
                "true": [],
                "predictions": []
            },
            "missed": {
                "left_iris": 0,
                "left_pupil": 0,
                "right_iris": 0,
                "right_pupil": 0
            }

        }

        gt_files = glob.glob(os.path.join(self.gt_dir, '*.txt'))
        print(f"Found {len(gt_files)} ground truth files.")

        for label_path in tqdm(gt_files):
            img_id = os.path.basename(label_path)
            img_path = self.find_corresponding_image(img_id)
            if img_path is None:
                print(f"Warning: No corresponding image found for {img_id}")
                continue

            pred_path = os.path.join(self.pred_dir, img_id)
            if not os.path.exists(pred_path):
                continue

            img_height, img_width = self.get_image_shape(img_path)

            if img_height is None or img_width is None:
                print(
                    f"Warning: Could not get image dimensions for {img_path}")
                continue

            gt_class_id, gt_boxes_norm = self.read_class_id(label_path)

            if len(gt_class_id) == 0:
                continue

            gt_boxes_pixel = []

            for box_norm in gt_boxes_norm:
                if box_norm is not None:
                    pixel_box = self.yolo_to_pixel_coords(
                        box_norm, img_height, img_width)
                    gt_boxes_pixel.append(pixel_box)
                else:

                    gt_boxes_pixel.append(None)

            pred_class_id, pred_boxes_norm = self.read_class_id(pred_path)

            # Convert predictions to pixel coordinates
            pred_boxes_pixel = []

            for box_norm in pred_boxes_norm:
                if box_norm is not None:
                    pixel_box = self.yolo_to_pixel_coords(
                        box_norm, img_height, img_width)
                    pred_boxes_pixel.append(pixel_box)
                else:
                    pred_boxes_pixel.append(None)

            pred_center = self.bbox_to_center(pred_boxes_pixel)

            gt_center = self.bbox_to_center(gt_boxes_pixel)

            for i in range(len(pred_center)):
                if not pred_center[i]:
                    if (i == 0):
                        stats["missed"]["left_iris"] += 1
                    elif (i == 1):
                        stats["missed"]["left_pupil"] += 1
                    elif (i == 2):
                        stats["missed"]["right_iris"] += 1
                    else:
                        stats["missed"]["right_pupil"] += 1

                else:

                    if (i == 0):
                        stats["left_iris"]["true"].append(gt_center[i])
                        stats["left_iris"]["predictions"].append(
                            pred_center[i])
                    elif (i == 1):
                        stats["left_pupil"]["true"].append(gt_center[i])
                        stats["left_pupil"]["predictions"].append(
                            pred_center[i])

                    elif (i == 2):
                        stats["right_iris"]["true"].append(gt_center[i])
                        stats["right_iris"]["predictions"].append(
                            pred_center[i])
                    else:
                        stats["right_pupil"]["true"].append(gt_center[i])
                        stats["right_pupil"]["predictions"].append(
                            pred_center[i])

        print("\n LEFT IRIS", mean_squared_error(stats["left_iris"]["true"],
                                                 stats["left_iris"]["predictions"], multioutput="raw_values"))
        print("\n LEFT PUPIL", mean_squared_error(stats["left_pupil"]["true"],
                                                  stats["left_pupil"]["predictions"], multioutput="raw_values"))
        print("\n RIGHT IRIS", mean_squared_error(stats["right_iris"]["true"],
                                                  stats["right_iris"]["predictions"], multioutput="raw_values"))
        print("\n RIGHT PUPIL", mean_squared_error(stats["right_pupil"]["true"],
                                                   stats["right_pupil"]["predictions"], multioutput="raw_values"))

        print("Left iris misses", stats["missed"]["left_iris"], "Left pupil misses", stats["missed"]["left_pupil"], "Right IRIS misses",
              stats["missed"]["right_iris"], "Right pupil misses", stats["missed"]["right_pupil"],)
    

    def evaluate_video(self, video_path):
        """Perform the comparison between ground truth data and predictions on video frames
        
        Args:
            video_path (str): Path to the input video file
        """
        stats = {
            "left_iris": {
                "true": [],
                "predictions": []
            },
            "left_pupil": {
                "true": [],
                "predictions": []
            },
            "right_iris": {
                "true": [],
                "predictions": []
            },
            "right_pupil": {
                "true": [],
                "predictions": []
            },
            "missed": {
                "left_iris": 0,
                "left_pupil": 0,
                "right_iris": 0,
                "right_pupil": 0
            }
        }

        # Open video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video file {video_path}")
            return stats

        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"Processing video: {video_path}")
        print(f"Total frames: {total_frames}, FPS: {fps}")

        frame_count = 0
        processed_frames = 0

        with tqdm(total=total_frames, desc="Processing frames") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Get frame dimensions
                img_height, img_width = frame.shape[:2]
                print(img_height,img_width)
                
                # Generate frame identifier (you may want to customize this)
                frame_id = f"frame_{frame_count:06d}.txt"
                print(frame_id)
                
                # Check if ground truth exists for this frame
                gt_path = os.path.join(self.gt_dir, frame_id)
                if not os.path.exists(gt_path):
                    frame_count += 1
                    pbar.update(1)
                    continue

                # Check if prediction exists for this frame
                pred_path = os.path.join(self.pred_dir, frame_id)
                if not os.path.exists(pred_path):
                    frame_count += 1
                    pbar.update(1)
                    continue

                # Read ground truth
                gt_class_id, gt_boxes_norm = self.read_class_id(gt_path)
                if len(gt_class_id) == 0:
                    frame_count += 1
                    pbar.update(1)
                    continue

                # Convert ground truth to pixel coordinates
                gt_boxes_pixel = []
                for box_norm in gt_boxes_norm:
                    if box_norm is not None:
                        pixel_box = self.yolo_to_pixel_coords(
                            box_norm, img_height, img_width)
                        #print(pixel_box)
                        gt_boxes_pixel.append(pixel_box)
                    else:
                        gt_boxes_pixel.append(None)
                

                # Read predictions
                pred_class_id, pred_boxes_norm = self.read_class_id(pred_path)

                # Convert predictions to pixel coordinates
                pred_boxes_pixel = []
                for box_norm in pred_boxes_norm:
                    if box_norm is not None:
                        pixel_box = self.yolo_to_pixel_coords(
                            box_norm, img_height, img_width)
                        pred_boxes_pixel.append(pixel_box)

                    else:
                        pred_boxes_pixel.append(None)

                # Convert to center coordinates
                pred_center = self.bbox_to_center(pred_boxes_pixel)
                gt_center = self.bbox_to_center(gt_boxes_pixel)
                print(pred_center)
                print(gt_center)
                # print(pred_boxes_pixel)
                # print(gt_boxes_pixel)
                # print(gt_boxes_norm)
                print("_____________________")

                # time.sleep(1)
                # Process each class (left_iris, left_pupil, right_iris, right_pupil)
                for i in range(len(pred_center)):
                    if not pred_center[i]:
                        # Count missed detections
                        if i == 0:
                            stats["missed"]["left_iris"] += 1
                        elif i == 1:
                            stats["missed"]["left_pupil"] += 1
                        elif i == 2:
                            stats["missed"]["right_iris"] += 1
                        else:
                            stats["missed"]["right_pupil"] += 1
                    else:
                        # Add valid predictions and ground truth
                        if i == 0:
                            stats["left_iris"]["true"].append(gt_center[i])
                            stats["left_iris"]["predictions"].append(pred_center[i])
                        elif i == 1:
                            stats["left_pupil"]["true"].append(gt_center[i])
                            stats["left_pupil"]["predictions"].append(pred_center[i])
                        elif i == 2:
                            stats["right_iris"]["true"].append(gt_center[i])
                            stats["right_iris"]["predictions"].append(pred_center[i])
                        else:
                            stats["right_pupil"]["true"].append(gt_center[i])
                            stats["right_pupil"]["predictions"].append(pred_center[i])

                processed_frames += 1
                frame_count += 1
                pbar.update(1)

        # Release video capture
        cap.release()
        
        print(f"\nProcessed {processed_frames} frames out of {total_frames} total frames")

        # Calculate and print results
        if stats["left_iris"]["true"]:
            print("\nLEFT IRIS", mean_squared_error(stats["left_iris"]["true"],
                                                stats["left_iris"]["predictions"], multioutput="raw_values"))
        else:
            print("\nLEFT IRIS: No valid data points")

        if stats["left_pupil"]["true"]:
            print("\nLEFT PUPIL", mean_squared_error(stats["left_pupil"]["true"],
                                                    stats["left_pupil"]["predictions"], multioutput="raw_values"))
        else:
            print("\nLEFT PUPIL: No valid data points")

        if stats["right_iris"]["true"]:
            print("\nRIGHT IRIS", mean_squared_error(stats["right_iris"]["true"],
                                                    stats["right_iris"]["predictions"], multioutput="raw_values"))
        else:
            print("\nRIGHT IRIS: No valid data points")

        if stats["right_pupil"]["true"]:
            print("\nRIGHT PUPIL", mean_squared_error(stats["right_pupil"]["true"],
                                                    stats["right_pupil"]["predictions"], multioutput="raw_values"))
        else:
            print("\nRIGHT PUPIL: No valid data points")

        print("Left iris misses", stats["missed"]["left_iris"], 
            "Left pupil misses", stats["missed"]["left_pupil"], 
            "Right iris misses", stats["missed"]["right_iris"], 
            "Right pupil misses", stats["missed"]["right_pupil"])
        
        return stats