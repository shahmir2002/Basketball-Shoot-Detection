"""
Basketball Shot Prediction Pipeline
====================================
A complete CV + ML pipeline for classifying basketball shots as Made/Missed
using MediaPipe pose estimation and scikit-learn / PyTorch classifiers.

Modules
-------
- config              : Paths, constants, landmark definitions
- kinematic_extraction: Video → raw pose landmark data (CSV)
- feature_engineering : Frame-level → video-level feature aggregation
- pose_visualization  : Average pose comparison & animations
- classification      : SVM, ANN, Ensemble (RF+SMOTE) classifiers
- main                : CLI entry-point orchestrating the full pipeline
"""

__version__ = "1.0.0"
