# Dataset Processing Tool

A Python tool for dataset visualization and automatic labeling with cross-platform path support.

## Features

- **Dataset Visualization**: View individual samples from your dataset
- **Auto Labeling**: Automatically generate labels and organize dataset structure
- **Cross-Platform**: Path-agnostic design works on Windows, macOS, and Linux

## Prerequisites

- Python 3.x
- Required dependencies (see `requirements.txt` if available)

## Quick Start

### 1 - Auto Labeling (Default Mode)

Generate labels and organize your dataset automatically:

```bash
python main.py --mode auto_label
```

This will:
- Create a `labels` folder structure
- Generate `train`, `val`, and `test` subdirectories
- Create the corresponding `.yaml` configuration file
### 2 - Train
```bash
python main.py 
```

### Dataset Visualization

View a specific sample from your dataset labelled with mediapipe:

```bash
python main.py --mode visualize --sample_id <SAMPLE_ID> --set <DATASET_SET>
```

**Parameters:**
- `<SAMPLE_ID>`: The ID of the sample you want to visualize
- `<DATASET_SET>`: The dataset subset (`train`, `val`, or `test`)

**Example:**
```bash
python main.py --mode visualize --sample_id "image_001" --set "train"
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

## Troubleshooting

- **Path Issues**: Check `const.py` for path configurations
- **Missing Dependencies**: Ensure all required packages are installed
- **Dataset Structure**: Verify your input dataset follows the expected format

## Support

For issues or questions, please check the configuration in `const.py` and ensure your dataset structure matches the expected format.