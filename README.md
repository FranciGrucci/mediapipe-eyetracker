# Iris and pupil detector 

A Python tool for dataset visualization, automatic labeling, training and comparison for iris and pupil.

## Features

* **Dataset Visualization**: View individual samples from your dataset
* **Auto Labeling**: Automatically generate labels and organize dataset structure
* **Compare Mode**: Evaluate predictions against ground truth using either Dlib or YOLO-based detectors
* **Webcam Preview**: Real-time eye/iris detection using Dlib or Dual YOLO

## Prerequisites

* Python 3.x
* Required dependencies (see `requirements.txt`)

## Quick Start

### 1 - Auto Labeling (Default Mode)

Generate labels and organize your dataset automatically using MediaPipe:

```bash
python main.py --mode auto_label
```

Or use Dlib:

```bash
python main.py --mode auto_label --model dlib
```

### 2 - Train

Train a YOLOv9 model on the dataset:

```bash
python main.py
```

### 3 - Dataset Visualization

Visualize a specific image sample from your dataset labeled with MediaPipe:

```bash
python main.py --mode visualize --sample_id <SAMPLE_ID> --set <DATASET_SET>
```

### 4 - Webcam Preview

View detection results in real-time using your webcam:

#### Dlib:

```bash
python main.py --mode visualize --model dlib
```

#### Dual YOLO:

```bash
python main.py --mode visualize --model dual
```

### 5 - Compare Predictions

Compare detection results from different models:

#### Dlib:

```bash
python main.py --mode compare --model dlib
```

#### Dual YOLO:

```bash
python main.py --mode compare --model dual_yolo
```

## Configuration

Path configurations are managed in `const.py`. All paths are designed to be platform-agnostic, but you can verify and modify them there if needed.

## Output Structure

After running auto labeling, your directory structure will look like:

```
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── dataset.yaml
└── ...
```

