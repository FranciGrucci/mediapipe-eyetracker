import tqdm
import os

def parse_predictions(file_path):
    """
    Parse YOLO-format prediction data from a given text file.

    Each line in the file is expected to contain the following space-separated fields:
    class_id x_center y_center width height confidence

    Args:
        file_path (str): Path to the .txt file containing detection predictions.

    Returns:
        list of tuples: Each tuple contains (class_id, confidence, [x_center, y_center, width, height])
    """
    with open(file_path, "r") as f:
        lines = f.readlines()

    detections = []
    for line in lines:
        parts = line.strip().split()
        cls = int(parts[0])
        conf = float(parts[5])
        bbox = list(map(float, parts[1:5]))  # [x_center, y_center, width, height]
        detections.append((cls, conf, bbox))

    return detections


def best_per_class(detections):
    """
    Select the best (highest confidence) detection per class from the list.

    Assumes that class IDs range from 0 to 3. Any class missing or with confidence ≤ 0.25
    is replaced with a placeholder indicating no detection (class ID 4).

    Args:
        detections (list): List of tuples (class_id, confidence, bbox).

    Returns:
        list: A list of 4 items (for classes 0 to 3), each in the format:
              [class_id, x_center, y_center, width, height].
              If a class is missing or has low confidence, it is represented as:
              [4, 0.0, 0.0, 0.0, 0.0].
    """
    result = {}

    for cls, conf, bbox in detections:
        if cls not in result or conf > result[cls][0]:
            result[cls] = (conf, bbox)

    final_results = []
    for cls in range(4):  # Expected class IDs: 0 to 3
        if cls in result:
            conf, bbox = result[cls]
            if conf > 0.25:
                final_results.append([cls, *bbox])
            else:
                final_results.append([4, 0.0, 0.0, 0.0, 0.0])
        else:
            final_results.append([4, 0.0, 0.0, 0.0, 0.0])  # No detection for this class

    return final_results


def process_all_txts(input_dir):
    """
    Process all YOLO-format .txt files in a directory.

    For each file:
      - Parse predictions.
      - Filter to retain the best detection per class.
      - Overwrite the file with the filtered detections.

    Args:
        input_dir (str): Directory containing YOLO prediction .txt files.
    """
    for filename in tqdm.tqdm(os.listdir(input_dir)):
        if filename.endswith(".txt"):
            full_path = os.path.join(input_dir, filename)
            detections = parse_predictions(full_path)
            filtered = best_per_class(detections)

            with open(full_path, "w") as f:  # Overwrite original file
                for item in filtered:
                    f.write(" ".join(map(str, item)) + "\n")

            print(f"Overwritten: {filename}")


# --- Configuration and Execution ---

# Set the path to the directory containing YOLO val output .txt files.
# Example usage:
#   model = YOLO(YOLO_EYE_PT)
#   model.val(data=DATASET_PATH + "/data.yaml", split="test", save_txt=True, save_conf=True)

# INPUT_DIR = "/home/bruno/Desktop/mediapipe-eyetracker/2025-06-29 18-22-06_predictions"  # ← Set this to the correct path before running

# process_all_txts(INPUT_DIR)
