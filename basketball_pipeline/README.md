# 🏀 Basketball Shot Prediction Pipeline

A computer vision and machine learning pipeline that predicts whether a basketball shot will be **Made** or **Missed** based entirely on the shooter's biomechanics — no ball tracking required.

## Project Description

This project uses **MediaPipe Pose Estimation** to extract 31 body landmarks from basketball shooting videos, engineers kinematic features (joint angles, wrist trajectories, body alignment), and feeds them into three classification models to predict shot outcomes.

It was developed as part of the **ADIP (Advanced Digital Image Processing)** course, exploring how human pose estimation can be applied to sports analytics and performance prediction.

## How It Works

The pipeline operates in three stages:

### 1. Pose Extraction (`kinematic_extraction.py`)
- Ingests `.mp4` video clips of basketball shots
- Runs **MediaPipe Pose** to extract 31 3D body landmarks per frame
- Outputs raw skeleton coordinate data as CSV

### 2. Feature Engineering (`feature_engineering.py`)
- Computes biomechanical features per frame: elbow/knee/shoulder angles, wrist height, release angle, body alignment
- Aggregates variable-length frame sequences into a **fixed 31-feature vector** per video (mean, max, min, std, velocity, percentiles)
- Solves the variable video length problem for classical ML classifiers

### 3. Classification (`classification.py`)
Three models are trained and compared:

| Model | Approach | Class Imbalance Handling |
|-------|----------|--------------------------|
| **SVM** | GridSearchCV over RBF/linear kernels | `class_weight='balanced'` |
| **PyTorch ANN** | Feed-forward network with manual HP search | `BCEWithLogitsLoss` with `pos_weight` |
| **Random Forest + SMOTE** | Ensemble with synthetic oversampling | SMOTE inside `ImbPipeline` (leak-safe) |

### Bonus: Pose Visualisation (`pose_visualization.py`)
- Computes average "Made" vs "Missed" release poses
- Generates a static 3D comparison plot and an animated GIF of the shooting motion

## Quick Start

```bash
# 1. Activate your environment with all dependencies
conda activate <your_env>

# 2. Run the full pipeline
cd "c:\Users\LOQ\Desktop\Uni Work\Semesters\Semester 7\ADIP"
python -m basketball_pipeline.main
```

## Project Structure

```
basketball_pipeline/
├── __init__.py               # Package metadata
├── config.py                 # Paths, constants, landmark definitions
├── kinematic_extraction.py   # Video → pose CSV / mesh overlay MP4
├── feature_engineering.py    # Frame → 31-feature fixed vector
├── pose_visualization.py     # Avg pose comparison & animation
├── classification.py         # SVM, ANN, RF+SMOTE classifiers
├── main.py                   # 7-step CLI orchestrator
├── README.md
└── requirements.txt
```

## Dataset

The pipeline expects video files organised as:
```
<BASE_DIR>/
├── yes_shots/    # Videos of made shots
│   ├── Y_1.mp4
│   └── ...
└── no_shots/     # Videos of missed shots
    ├── N_1.mp4
    └── ...
```

Update `BASE_DIR` in `config.py` to point to your data directory.
