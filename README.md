# Hindi Character Classification

## Project Overview
This project implements a deep learning system to classify Hindi alphabet characters. Using transfer learning with MobileNetV2 architecture, it achieves 96% accuracy on the classification task.

## Dataset Information
- **Training Dataset**: 25 Hindi character classes organized in class folders
- **Sample Size**: 200 validation samples (8 per class)
- **Characters**: Includes vowels (ई, ऋ), consonants, and complex character combinations (खु, गो, etc.)

## Directory Structure
- `datasets/`: Contains training and validation datasets.
- `notebooks/`: Jupyter notebooks for data exploration and model training.
- `src/`: Source code for data loading, model definition, training, and evaluation.
  - `data_loader.py`: Data handling utilities
  - `model.py`: Model architecture definitions
  - `train.py`: Training script
  - `evaluate.py`: Evaluation utilities
- `saved_models/`: Directory to save trained models.
- `logs/`: Training history and logs.
- `evaluation_results/`: Evaluation metrics and visualizations.
- `requirements.txt`: List of dependencies.

## Installation
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`

## Usage

### Data Exploration
```bash
jupyter notebook notebooks/data_exploration.ipynb