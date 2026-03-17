# 🏀 Basketball Shot Detection

A computer vision and machine learning pipeline that predicts whether a basketball shot will be **Made** or **Missed** — using only the shooter's body mechanics, no ball tracking required.

Built with **MediaPipe Pose Estimation**, the system extracts 31 body landmarks from shooting videos, engineers biomechanical features (joint angles, wrist trajectories, body alignment), and classifies shot outcomes using three ML models.

> Developed as part of the **Advanced Digital Image Processing (ADIP)** course at Habib University.

---

## ✨ Key Features

- **Pose-Only Prediction** — classifies shots based purely on body kinematics, not ball trajectory
- **31 Engineered Features** — elbow/knee/shoulder angles, wrist velocity, release angle, body alignment, and more
- **3 Classification Models** — SVM, PyTorch ANN, and Random Forest + SMOTE ensemble
- **Variable-Length Handling** — aggregates frame sequences into fixed-length feature vectors using statistical summaries
- **Pose Visualisation** — generates average "Made" vs "Missed" release pose comparisons and animated GIFs

---

## 🔬 Pipeline Overview

```
  Video Input (.mp4)
        │
        ▼
┌─────────────────────┐
│  1. Pose Extraction │   MediaPipe Pose → 31 3D landmarks per frame
│  kinematic_extract  │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  2. Feature Engin.  │   Joint angles, velocities, percentiles → 31 features
│  feature_engineer   │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  3. Classification  │   SVM · ANN · RF+SMOTE → Made / Missed
│  classification     │
└─────────────────────┘
```

---

## 📁 Project Structure

```
Basketball-Shoot-Detection/
├── basketball_pipeline/
│   ├── __init__.py                # Package metadata
│   ├── config.py                  # Paths, constants, landmark definitions
│   ├── kinematic_extraction.py    # Video → pose CSV / mesh overlay MP4
│   ├── feature_engineering.py     # Frame-level → 31-feature fixed vector
│   ├── pose_visualization.py      # Average pose comparison & animation
│   ├── classification.py          # SVM, ANN, RF+SMOTE classifiers
│   ├── main.py                    # 7-step CLI orchestrator
│   ├── requirements.txt           # Python dependencies
│   └── README.md                  # Detailed module documentation
│
├── Variable_length_fix.ipynb      # Research notebook: variable-length handling
├── ann.ipynb                      # Research notebook: ANN experiments
├── avg_pose_gen.ipynb             # Research notebook: average pose generation
├── ensemble.ipynb                 # Research notebook: ensemble methods
├── svm.ipynb                      # Research notebook: SVM experiments
├── pose_landmark_video.ipynb      # Research notebook: pose landmark extraction
├── pose_landmark_video_mesh.ipynb # Research notebook: mesh overlay generation
│
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- pip or conda

### Installation

```bash
# Clone the repository
git clone https://github.com/shahmir2002/Basketball-Shoot-Detection.git
cd Basketball-Shoot-Detection

# Install dependencies
pip install -r basketball_pipeline/requirements.txt
```

### Dataset Setup

Organise your basketball shooting videos in the following structure:

```
data/
├── yes_shots/       # Videos of made shots
│   ├── Y_1.mp4
│   ├── Y_2.mp4
│   └── ...
└── no_shots/        # Videos of missed shots
    ├── N_1.mp4
    ├── N_2.mp4
    └── ...
```

Then update `BASE_DIR` in `basketball_pipeline/config.py` to point to your data directory.

### Running the Pipeline

```bash
python -m basketball_pipeline.main
```

The pipeline executes 7 steps in sequence:

| Step | Description | Flag |
|------|-------------|------|
| 1 | Extract biomechanical features from all videos | `RUN_FEATURE_EXTRACTION` |
| 2a | Extract raw skeleton coordinate data | `RUN_SKELETON_EXTRACTION` |
| 2b | Generate average pose visualisations | `RUN_AVG_POSE_VIZ` |
| 3 | Generate mesh overlay videos *(optional, slow)* | `RUN_MESH_OVERLAY` |
| 4 | Train & evaluate SVM classifier | `RUN_SVM` |
| 5 | Train & evaluate PyTorch ANN classifier | `RUN_ANN` |
| 6 | Train & evaluate Random Forest + SMOTE ensemble | `RUN_ENSEMBLE` |
| 7 | Print comparative summary of all models | *(automatic)* |

Toggle individual steps by editing the flags at the top of `basketball_pipeline/main.py`.

---

## 🤖 Models

| Model | Approach | Class Imbalance Handling |
|-------|----------|--------------------------|
| **SVM** | GridSearchCV over RBF/linear kernels | `class_weight='balanced'` |
| **PyTorch ANN** | Feed-forward neural network with manual HP search | `BCEWithLogitsLoss` with `pos_weight` |
| **Random Forest + SMOTE** | Ensemble with synthetic oversampling | SMOTE inside `ImbPipeline` (leak-safe) |

---

## 🛠 Tech Stack

| Category | Libraries |
|----------|-----------|
| **Pose Estimation** | MediaPipe, OpenCV |
| **Data Processing** | NumPy, Pandas, openpyxl |
| **Machine Learning** | scikit-learn, PyTorch, imbalanced-learn |
| **Visualisation** | Matplotlib, Seaborn, Pillow |

---

## 📝 Notebooks

The Jupyter notebooks in the root directory document the research and experimentation that informed the final pipeline:

| Notebook | Purpose |
|----------|---------|
| `svm.ipynb` | SVM classifier experiments and tuning |
| `ann.ipynb` | Neural network architecture exploration |
| `ensemble.ipynb` | Random Forest + SMOTE ensemble development |
| `avg_pose_gen.ipynb` | Average pose generation and comparison |
| `Variable_length_fix.ipynb` | Solving variable video length for ML input |
| `pose_landmark_video.ipynb` | Pose landmark extraction from video |
| `pose_landmark_video_mesh.ipynb` | Mesh overlay video generation |

---

## 📄 License

This project was developed for academic purposes as part of the ADIP course at Habib University.
