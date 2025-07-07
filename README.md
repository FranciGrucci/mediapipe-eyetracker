# Iris and Pupil Detector

A Python-based tool for iris and pupil detection with support for dataset visualization, automatic labeling, training, comparison, and real-time webcam preview using Dlib, YOLO, or MediaPipe models.

## Features

- **Webcam Preview**: Real-time eye/iris detection using MediaPipe, Dlib, or Dual YOLO models.
- **Auto Labeling**: Automatically generate image or video labels using any of the supported models.
- **Model Training**: Train a YOLO model on your dataset.
- **Model Comparison**: Evaluate and compare predictions across different models.
- **Video Support**: Run labeling or comparison on video files as well as images.

## Prerequisites

- Python 3.x
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

---

## Quick Start

### 1. Auto Labeling

#### On Images

- MediaPipe (default):
  ```bash
  python main.py --mode auto_label
  ```
- Dlib:
  ```bash
  python main.py --mode auto_label --model dlib
  ```
- Dual YOLO:
  ```bash
  python main.py --mode auto_label --model dual
  ```
##### Note

Since YOLO uses the Ultralytics framework, generating `.txt` labels for comparison with MediaPipe requires an extra step.

1. First, run the auto-labeling command as usual.
2. Locate the folder where YOLO saved the generated labels and set its path to the `FILTER_INPUT_DIR` variable in `const.py`.
3. In `main.py`, **uncomment** the line:
   ```python
   filter.process_all_txts(FILTER_INPUT_DIR)
   ```
   (line 69), and **comment out** the lines:
   ```python
   model.val(...)
   ```
   (lines 65 and 66).
4. Rerun the command to apply filtering and finalize the YOLO labels for comparison.
#### On Video

- MediaPipe:
  ```bash
  python main.py --mode auto_label --model mediapipe --video
  ```
- Dlib:
  ```bash
  python main.py --mode auto_label --model dlib --video
  ```
- Dual YOLO:
  ```bash
  python main.py --mode auto_label --model dual --video
  ```

---

### 2. Train Model

Train a YOLO model using the configuration in `const.py`:
```bash
python main.py
```
#### Note

For ease of use and reduced storage, this code is provided with a cropped version of the dataset (face regions only).  
To train the face detector from scratch:

1. Download the full GazeCapture dataset from [https://gazecapture.csail.mit.edu/download.php](https://gazecapture.csail.mit.edu/download.php).
2. Extract all `.zip` files.
3. Run the function `convert_gazecapture_for_yolo()` from `dataset_utilities.py`.
4. Update `const.py` with the correct paths for training.

This will prepare the dataset for YOLO training.

---

### 3. Visualize with Webcam

Use your webcam to preview detections:

- MediaPipe (default):
  ```bash
  python main.py --mode visualize
  ```
- Dlib:
  ```bash
  python main.py --mode visualize --model dlib
  ```
- Dual YOLO:
  ```bash
  python main.py --mode visualize --model dual
  ```

---

### 4. Compare Predictions

#### On Image Labels

- Compare Dlib vs MediaPipe:
  ```bash
  python main.py --mode compare --model dlib
  ```
- Compare Dual YOLO vs MediaPipe:
  ```bash
  python main.py --mode compare --model dual
  ```

#### On Video Labels

Add `--video` to compare results from videos:
```bash
python main.py --mode compare --model dual --video
```

---

## Configuration

- All file paths and constants (e.g., model checkpoints, dataset locations) are defined in `const.py`.
- You can modify `yolo_params`, dataset paths, or filenames there to customize behavior.

---



---


