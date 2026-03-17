"""
config.py — Central configuration for the Basketball Shot Prediction Pipeline.
===============================================================================
All user-configurable paths, constants, landmark definitions, and skeleton
connection maps live here so every other module can import them cleanly.
"""

import os

try:
    import torch
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    torch = None  # type: ignore[assignment]
    DEVICE = None

try:
    import mediapipe as mp
except ImportError:
    mp = None  # type: ignore[assignment]

# ──────────────────────────────────────────────────────────────────────────────
# PATHS — Update BASE_DIR to point at the folder that contains
#          yes_shots/  and  no_shots/  sub-directories.
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR: str = r"C:\Users\LOQ\Desktop\Uni Work\Semesters\Semester 7\ADIP\adip\Habib Data"
OUTPUT_DIR: str = r"pipeline_output"            # Created automatically
FEATURES_FILE: str = os.path.join(OUTPUT_DIR, "video_level_features.xlsx")

# ──────────────────────────────────────────────────────────────────────────────
# REPRODUCIBILITY
# ──────────────────────────────────────────────────────────────────────────────
RANDOM_STATE: int = 42

# ──────────────────────────────────────────────────────────────────────────────
# MEDIAPIPE — Full-body 31-landmark mapping (Pose model indices 0-32,
#             excluding Mouth Left/Right at indices 9 & 10)
#
# Guarded so the package can be imported even when mediapipe is not installed
# (e.g. for running only the ML classification step on a pre-built feature file).
# ──────────────────────────────────────────────────────────────────────────────
if mp is not None:
    mp_pose = mp.solutions.pose

    ALL_POSE_LANDMARKS_TO_TRACK: dict = {
        # Face (indices 0-8)
        mp_pose.PoseLandmark.NOSE:              "Nose",
        mp_pose.PoseLandmark.LEFT_EYE_INNER:    "Left Eye Inner",
        mp_pose.PoseLandmark.LEFT_EYE:          "Left Eye",
        mp_pose.PoseLandmark.LEFT_EYE_OUTER:    "Left Eye Outer",
        mp_pose.PoseLandmark.RIGHT_EYE_INNER:   "Right Eye Inner",
        mp_pose.PoseLandmark.RIGHT_EYE:         "Right Eye",
        mp_pose.PoseLandmark.RIGHT_EYE_OUTER:   "Right Eye Outer",
        mp_pose.PoseLandmark.LEFT_EAR:          "Left Ear",
        mp_pose.PoseLandmark.RIGHT_EAR:         "Right Ear",

        # Torso & Arms (indices 11-16)
        mp_pose.PoseLandmark.LEFT_SHOULDER:     "Left Shoulder",
        mp_pose.PoseLandmark.RIGHT_SHOULDER:    "Right Shoulder",
        mp_pose.PoseLandmark.LEFT_ELBOW:        "Left Elbow",
        mp_pose.PoseLandmark.RIGHT_ELBOW:       "Right Elbow",
        mp_pose.PoseLandmark.LEFT_WRIST:        "Left Wrist",
        mp_pose.PoseLandmark.RIGHT_WRIST:       "Right Wrist",

        # Fingers (indices 17-22)
        mp_pose.PoseLandmark.LEFT_PINKY:        "Left Pinky",
        mp_pose.PoseLandmark.RIGHT_PINKY:       "Right Pinky",
        mp_pose.PoseLandmark.LEFT_INDEX:        "Left Index",
        mp_pose.PoseLandmark.RIGHT_INDEX:       "Right Index",
        mp_pose.PoseLandmark.LEFT_THUMB:        "Left Thumb",
        mp_pose.PoseLandmark.RIGHT_THUMB:       "Right Thumb",

        # Legs & Feet (indices 23-32)
        mp_pose.PoseLandmark.LEFT_HIP:          "Left Hip",
        mp_pose.PoseLandmark.RIGHT_HIP:         "Right Hip",
        mp_pose.PoseLandmark.LEFT_KNEE:         "Left Knee",
        mp_pose.PoseLandmark.RIGHT_KNEE:        "Right Knee",
        mp_pose.PoseLandmark.LEFT_ANKLE:        "Left Ankle",
        mp_pose.PoseLandmark.RIGHT_ANKLE:       "Right Ankle",
        mp_pose.PoseLandmark.LEFT_HEEL:         "Left Heel",
        mp_pose.PoseLandmark.RIGHT_HEEL:        "Right Heel",
        mp_pose.PoseLandmark.LEFT_FOOT_INDEX:   "Left Foot Index",
        mp_pose.PoseLandmark.RIGHT_FOOT_INDEX:  "Right Foot Index",
    }

    # 13 biomechanically-relevant landmarks used for feature engineering
    KEY_LANDMARKS: dict = {
        "NOSE":            mp_pose.PoseLandmark.NOSE,
        "LEFT_SHOULDER":   mp_pose.PoseLandmark.LEFT_SHOULDER,
        "RIGHT_SHOULDER":  mp_pose.PoseLandmark.RIGHT_SHOULDER,
        "LEFT_ELBOW":      mp_pose.PoseLandmark.LEFT_ELBOW,
        "RIGHT_ELBOW":     mp_pose.PoseLandmark.RIGHT_ELBOW,
        "LEFT_WRIST":      mp_pose.PoseLandmark.LEFT_WRIST,
        "RIGHT_WRIST":     mp_pose.PoseLandmark.RIGHT_WRIST,
        "LEFT_HIP":        mp_pose.PoseLandmark.LEFT_HIP,
        "RIGHT_HIP":       mp_pose.PoseLandmark.RIGHT_HIP,
        "LEFT_KNEE":       mp_pose.PoseLandmark.LEFT_KNEE,
        "RIGHT_KNEE":      mp_pose.PoseLandmark.RIGHT_KNEE,
        "LEFT_ANKLE":      mp_pose.PoseLandmark.LEFT_ANKLE,
        "RIGHT_ANKLE":     mp_pose.PoseLandmark.RIGHT_ANKLE,
    }

    LANDMARKS_LIST: list[str] = list(ALL_POSE_LANDMARKS_TO_TRACK.values())
else:
    # Fallback — landmark dicts will be None so CV modules raise a clear
    # error at runtime rather than crashing at import time.
    mp_pose = None  # type: ignore[assignment]
    ALL_POSE_LANDMARKS_TO_TRACK = {}  # type: ignore[assignment]
    KEY_LANDMARKS = {}               # type: ignore[assignment]
    LANDMARKS_LIST = []              # type: ignore[assignment]

# ──────────────────────────────────────────────────────────────────────────────
# SKELETON CONNECTIONS  — used by pose_visualization.py for drawing lines
# ──────────────────────────────────────────────────────────────────────────────
SKELETON_CONNECTIONS: list[tuple[str, str]] = [
    ("Nose", "Left Eye"),   ("Left Eye", "Left Ear"),
    ("Nose", "Right Eye"),  ("Right Eye", "Right Ear"),
    ("Left Shoulder", "Right Shoulder"),
    ("Left Shoulder", "Left Elbow"),  ("Left Elbow", "Left Wrist"),
    ("Right Shoulder", "Right Elbow"), ("Right Elbow", "Right Wrist"),
    ("Left Shoulder", "Left Hip"),    ("Right Shoulder", "Right Hip"),
    ("Left Hip", "Right Hip"),
    ("Left Hip", "Left Knee"),   ("Left Knee", "Left Ankle"),   ("Left Ankle", "Left Heel"),
    ("Right Hip", "Right Knee"), ("Right Knee", "Right Ankle"), ("Right Ankle", "Right Heel"),
]



# ──────────────────────────────────────────────────────────────────────────────
# VIDEO-LEVEL FEATURE NAMES  — the 31 columns produced by feature_engineering
# ──────────────────────────────────────────────────────────────────────────────
FEATURE_COLUMNS: list[str] = [
    "num_frames",
    "elbow_angle_mean", "elbow_angle_max", "elbow_angle_min",
    "elbow_angle_std", "elbow_angle_range",
    "shoulder_angle_mean", "shoulder_angle_max",
    "wrist_height_mean", "wrist_height_max", "wrist_height_at_release",
    "knee_angle_mean", "knee_angle_min", "knee_flexion",
    "release_angle_mean", "release_angle_at_peak",
    "wrist_velocity_max", "wrist_velocity_mean", "elbow_velocity_max",
    "hip_shoulder_alignment_mean", "shoulder_width_mean",
    "frame_at_max_height", "frame_at_min_knee",
    "wrist_height_consistency", "elbow_consistency",
    "wrist_height_p25", "elbow_angle_p25",
    "wrist_height_p50", "elbow_angle_p50",
    "wrist_height_p75", "elbow_angle_p75",
]
