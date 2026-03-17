"""
feature_engineering.py — Module 2: Frame-Level → Video-Level Feature Aggregation
=================================================================================
Converts variable-length per-frame pose data into a fixed-size 31-feature vector
per video, solving the temporal-alignment problem for classical ML classifiers.

Pipeline:
  1. extract_features_from_video  — one video → frame-level DataFrame (28 cols)
  2. add_aggregate_features       — append velocity / max-wrist-height columns
  3. create_video_level_features  — group-by video → 31-feature fixed vector
  4. process_all_videos           — batch orchestration over yes_shots / no_shots

Sources: Variable_length_fix.ipynb, avg_pose_gen.ipynb (cell 1)
"""

from __future__ import annotations

import os
import time
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from .config import KEY_LANDMARKS, OUTPUT_DIR, mp_pose


# ──────────────────────────────────────────────────────────────────────────────
# GEOMETRY HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def calculate_angle(point1, point2, point3) -> float:
    """
    Calculate the angle (in degrees) at *point2* formed by the vectors
    point2→point1 and point2→point3.  Works with any object having .x, .y attrs.
    """
    a = np.array([point1.x, point1.y])
    b = np.array([point2.x, point2.y])
    c = np.array([point3.x, point3.y])

    ba = a - b
    bc = c - b

    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def calculate_distance(point1, point2) -> float:
    """Euclidean distance between two landmarks in the x-y plane."""
    return float(np.sqrt((point1.x - point2.x) ** 2 + (point1.y - point2.y) ** 2))


# ──────────────────────────────────────────────────────────────────────────────
# FRAME-LEVEL FEATURE EXTRACTION  (per video)
# ──────────────────────────────────────────────────────────────────────────────

def extract_features_from_video(
    video_path: str,
    label: str,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> Optional[pd.DataFrame]:
    """
    Extract biomechanical features for every frame of a single video.

    Parameters
    ----------
    video_path : str   – Path to the video file.
    label      : str   – Class label ("yes" for made, "no" for missed).

    Returns
    -------
    pd.DataFrame or None   – One row per frame with 22+ kinematic columns.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ⚠ Could not open video: {video_path}")
        return None

    video_name = os.path.basename(video_path)
    print(f"  Processing: {video_name}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    features_list: list[dict] = []

    with mp_pose.Pose(
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    ) as pose:
        frame_idx = 0

        while cap.isOpened():
            success, image = cap.read()
            if not success:
                break

            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            results = pose.process(image_rgb)

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark

                # ── Landmark shortcuts ──
                left_shoulder  = lm[KEY_LANDMARKS["LEFT_SHOULDER"].value]
                right_shoulder = lm[KEY_LANDMARKS["RIGHT_SHOULDER"].value]
                left_elbow     = lm[KEY_LANDMARKS["LEFT_ELBOW"].value]
                right_elbow    = lm[KEY_LANDMARKS["RIGHT_ELBOW"].value]
                left_wrist     = lm[KEY_LANDMARKS["LEFT_WRIST"].value]
                right_wrist    = lm[KEY_LANDMARKS["RIGHT_WRIST"].value]
                left_hip       = lm[KEY_LANDMARKS["LEFT_HIP"].value]
                right_hip      = lm[KEY_LANDMARKS["RIGHT_HIP"].value]
                left_knee      = lm[KEY_LANDMARKS["LEFT_KNEE"].value]
                right_knee     = lm[KEY_LANDMARKS["RIGHT_KNEE"].value]
                left_ankle     = lm[KEY_LANDMARKS["LEFT_ANKLE"].value]
                right_ankle    = lm[KEY_LANDMARKS["RIGHT_ANKLE"].value]
                nose           = lm[KEY_LANDMARKS["NOSE"].value]

                # ── Joint angles ──
                left_elbow_angle  = calculate_angle(left_shoulder,  left_elbow,  left_wrist)
                right_elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
                left_shoulder_angle  = calculate_angle(left_hip,  left_shoulder,  left_elbow)
                right_shoulder_angle = calculate_angle(right_hip, right_shoulder, right_elbow)
                left_knee_angle  = calculate_angle(left_hip,  left_knee,  left_ankle)
                right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)

                # ── Release angles (wrist relative to elbow, from horizontal) ──
                left_wrist_release_angle = np.degrees(
                    np.arctan2(left_elbow.y - left_wrist.y, left_wrist.x - left_elbow.x)
                )
                right_wrist_release_angle = np.degrees(
                    np.arctan2(right_elbow.y - right_wrist.y, right_wrist.x - right_elbow.x)
                )

                # ── Heights (relative to own shoulder) ──
                left_wrist_height  = left_shoulder.y  - left_wrist.y
                right_wrist_height = right_shoulder.y - right_wrist.y

                # ── Distances & alignment ──
                wrist_to_wrist_dist = calculate_distance(left_wrist, right_wrist)
                shoulder_width = calculate_distance(left_shoulder, right_shoulder)
                hip_shoulder_alignment = abs(
                    (left_shoulder.x + right_shoulder.x) / 2
                    - (left_hip.x + right_hip.x) / 2
                )

                # ── Shooting hand heuristic ──
                shooting_hand = "right" if right_wrist.y < left_wrist.y else "left"

                features_list.append({
                    "video_name": video_name,
                    "label": label,
                    "frame": frame_idx,
                    "time_sec": frame_idx / fps if fps > 0 else 0,

                    # Arm angles
                    "left_elbow_angle": left_elbow_angle,
                    "right_elbow_angle": right_elbow_angle,
                    "left_shoulder_angle": left_shoulder_angle,
                    "right_shoulder_angle": right_shoulder_angle,

                    # Leg angles
                    "left_knee_angle": left_knee_angle,
                    "right_knee_angle": right_knee_angle,

                    # Release angles
                    "left_wrist_release_angle": left_wrist_release_angle,
                    "right_wrist_release_angle": right_wrist_release_angle,

                    # Heights
                    "left_wrist_height": left_wrist_height,
                    "right_wrist_height": right_wrist_height,
                    "nose_height": 1.0 - nose.y,

                    # Distances & alignment
                    "wrist_to_wrist_dist": wrist_to_wrist_dist,
                    "shoulder_width": shoulder_width,
                    "hip_shoulder_alignment": hip_shoulder_alignment,

                    # Shooting hand
                    "shooting_hand": shooting_hand,

                    # Raw shooting-hand wrist coords
                    "shooting_wrist_x": (right_wrist.x if shooting_hand == "right" else left_wrist.x),
                    "shooting_wrist_y": (right_wrist.y if shooting_hand == "right" else left_wrist.y),
                    "shooting_wrist_z": (right_wrist.z if shooting_hand == "right" else left_wrist.z),

                    # Visibility
                    "left_wrist_visibility": left_wrist.visibility,
                    "right_wrist_visibility": right_wrist.visibility,
                })

            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f"    Processed {frame_idx}/{total_frames} frames")

    cap.release()

    if features_list:
        df = pd.DataFrame(features_list)
        print(f"    Extracted {len(df)} frames with pose data")
        return df
    print("    ⚠ No pose landmarks detected")
    return None


# ──────────────────────────────────────────────────────────────────────────────
# AGGREGATE FEATURES  (per-frame enrichment)
# ──────────────────────────────────────────────────────────────────────────────

def add_aggregate_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append derived columns to a frame-level DataFrame:
      - max_wrist_height       : max of left/right wrist height per frame
      - shooting_elbow_angle   : elbow angle on the detected shooting side
      - wrist_height_velocity  : Δ max_wrist_height between consecutive frames
      - elbow_angle_velocity   : Δ shooting_elbow_angle between consecutive frames
    """
    if df is None or df.empty:
        return df

    df["max_wrist_height"] = df[["left_wrist_height", "right_wrist_height"]].max(axis=1)
    df["shooting_elbow_angle"] = np.where(
        df["shooting_hand"] == "right",
        df["right_elbow_angle"],
        df["left_elbow_angle"],
    )
    df["wrist_height_velocity"] = df["max_wrist_height"].diff()
    df["elbow_angle_velocity"] = df["shooting_elbow_angle"].diff()

    return df


# ──────────────────────────────────────────────────────────────────────────────
# VIDEO-LEVEL FEATURES  (fixed-length 31-D vector per video)
# ──────────────────────────────────────────────────────────────────────────────

def create_video_level_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse frame-level time series into one fixed-length feature row per video.
    This solves the variable-length problem for classical ML classifiers.

    Returns
    -------
    pd.DataFrame  –  One row per video_name with 31 numeric features + label.
    """
    video_features: list[dict] = []

    for video_name, grp in df.groupby("video_name"):
        label = grp["label"].iloc[0]

        features: dict = {
            "video_name": video_name,
            "label": label,
            "num_frames": len(grp),

            # ── Elbow angle ──
            "elbow_angle_mean":  grp["shooting_elbow_angle"].mean(),
            "elbow_angle_max":   grp["shooting_elbow_angle"].max(),
            "elbow_angle_min":   grp["shooting_elbow_angle"].min(),
            "elbow_angle_std":   grp["shooting_elbow_angle"].std(),
            "elbow_angle_range": grp["shooting_elbow_angle"].max() - grp["shooting_elbow_angle"].min(),

            # ── Shoulder angle ──
            "shoulder_angle_mean": grp[["left_shoulder_angle", "right_shoulder_angle"]].mean().mean(),
            "shoulder_angle_max":  grp[["left_shoulder_angle", "right_shoulder_angle"]].max().max(),

            # ── Wrist height ──
            "wrist_height_mean":       grp["max_wrist_height"].mean(),
            "wrist_height_max":        grp["max_wrist_height"].max(),
            "wrist_height_at_release": grp.loc[grp["max_wrist_height"].idxmax(), "max_wrist_height"],

            # ── Knee angle ──
            "knee_angle_mean": grp[["left_knee_angle", "right_knee_angle"]].mean().mean(),
            "knee_angle_min":  grp[["left_knee_angle", "right_knee_angle"]].min().min(),
            "knee_flexion":    180 - grp[["left_knee_angle", "right_knee_angle"]].min().min(),

            # ── Release angle ──
            "release_angle_mean":    grp[["left_wrist_release_angle", "right_wrist_release_angle"]].mean().mean(),
            "release_angle_at_peak": grp.loc[
                grp["max_wrist_height"].idxmax(),
                ["left_wrist_release_angle", "right_wrist_release_angle"],
            ].mean(),

            # ── Velocity ──
            "wrist_velocity_max":  grp["wrist_height_velocity"].max(),
            "wrist_velocity_mean": grp["wrist_height_velocity"].mean(),
            "elbow_velocity_max":  grp["elbow_angle_velocity"].abs().max(),

            # ── Body alignment ──
            "hip_shoulder_alignment_mean": grp["hip_shoulder_alignment"].mean(),
            "shoulder_width_mean":         grp["shoulder_width"].mean(),

            # ── Temporal ──
            "frame_at_max_height": grp["max_wrist_height"].idxmax() - grp.index[0],
            "frame_at_min_knee":   grp[["left_knee_angle", "right_knee_angle"]].min(axis=1).idxmin() - grp.index[0],

            # ── Consistency ──
            "wrist_height_consistency": 1 / (grp["max_wrist_height"].std() + 0.001),
            "elbow_consistency":        1 / (grp["shooting_elbow_angle"].std() + 0.001),
        }

        # Percentile features (trajectory shape)
        for p in [25, 50, 75]:
            features[f"wrist_height_p{p}"] = grp["max_wrist_height"].quantile(p / 100)
            features[f"elbow_angle_p{p}"]  = grp["shooting_elbow_angle"].quantile(p / 100)

        video_features.append(features)

    return pd.DataFrame(video_features)


# ──────────────────────────────────────────────────────────────────────────────
# TEMPORAL SEQUENCES  (for LSTM / RNN models — optional)
# ──────────────────────────────────────────────────────────────────────────────

def create_temporal_sequences(df: pd.DataFrame, sequence_length: int = 30) -> list[dict]:
    """
    Resample each video's time-series to a fixed *sequence_length* by
    linearly interpolating (upsample) or evenly subsampling (downsample).

    Returns a list of dicts with keys: video_name, label, sequence (np.ndarray).
    """
    sequences: list[dict] = []

    temporal_cols = [
        "shooting_elbow_angle", "max_wrist_height",
        "left_knee_angle", "right_knee_angle",
        "shooting_wrist_y", "hip_shoulder_alignment",
    ]

    for video_name, grp in df.groupby("video_name"):
        values = grp[temporal_cols].values
        n = len(values)

        if n > sequence_length:
            idx = np.linspace(0, n - 1, sequence_length, dtype=int)
            resampled = values[idx]
        elif n < sequence_length:
            idx = np.linspace(0, n - 1, sequence_length)
            resampled = np.zeros((sequence_length, values.shape[1]))
            for col in range(values.shape[1]):
                resampled[:, col] = np.interp(idx, np.arange(n), values[:, col])
        else:
            resampled = values

        sequences.append({
            "video_name": video_name,
            "label": grp["label"].iloc[0],
            "sequence": resampled,
        })

    return sequences


# ──────────────────────────────────────────────────────────────────────────────
# BATCH ORCHESTRATION  — yes_shots / no_shots
# ──────────────────────────────────────────────────────────────────────────────

def process_all_videos(base_dir: str, output_dir: str) -> Optional[pd.DataFrame]:
    """
    Walk *base_dir*/yes_shots and *base_dir*/no_shots, extract frame-level
    features, aggregate to video-level, and save both Excel files.

    Produces
    --------
    <output_dir>/basketball_shot_features.xlsx   – frame-level features
    <output_dir>/video_level_features.xlsx       – 31 features per video
    <output_dir>/feature_summary.xlsx            – descriptive statistics

    Returns the frame-level combined DataFrame.
    """
    os.makedirs(output_dir, exist_ok=True)
    all_data: list[pd.DataFrame] = []
    start_time = time.time()

    for sub, lbl in [("yes_shots", "yes"), ("no_shots", "no")]:
        shots_dir = os.path.join(base_dir, sub)
        if not os.path.exists(shots_dir):
            print(f"  ⚠ Directory not found: {shots_dir} — skipping")
            continue

        print(f"\n{'='*70}")
        print(f"Processing {sub.upper().replace('_', ' ')}")
        print("=" * 70)

        for vf in sorted(os.listdir(shots_dir)):
            if vf.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                df = extract_features_from_video(os.path.join(shots_dir, vf), label=lbl)
                if df is not None:
                    df = add_aggregate_features(df)
                    all_data.append(df)

    if not all_data:
        print("⚠ No videos were successfully processed.")
        return None

    combined = pd.concat(all_data, ignore_index=True)

    # ── Save frame-level features ──
    frame_file = os.path.join(output_dir, "basketball_shot_features.xlsx")
    combined.to_excel(frame_file, index=False)

    # ── Save video-level features ──
    video_df = create_video_level_features(combined)
    video_file = os.path.join(output_dir, "video_level_features.xlsx")
    video_df.to_excel(video_file, index=False)

    # ── Save summary statistics ──
    summary_file = os.path.join(output_dir, "feature_summary.xlsx")
    combined["mean_knee_angle"] = combined[["left_knee_angle", "right_knee_angle"]].mean(axis=1)
    with pd.ExcelWriter(summary_file) as writer:
        combined.groupby("video_name").agg({
            "shooting_elbow_angle": ["mean", "max", "min", "std"],
            "max_wrist_height": ["mean", "max"],
            "mean_knee_angle": ["mean", "min"],
            "label": "first",
        }).to_excel(writer, sheet_name="Video_Summary")
        combined.groupby("label").describe().to_excel(writer, sheet_name="Label_Statistics")

    elapsed = time.time() - start_time
    n_yes = combined[combined["label"] == "yes"]["video_name"].nunique()
    n_no  = combined[combined["label"] == "no"]["video_name"].nunique()

    print(f"\n{'='*70}")
    print("✅ FEATURE EXTRACTION COMPLETE")
    print("=" * 70)
    print(f"  Videos processed: {combined['video_name'].nunique()}")
    print(f"  Total frames:     {len(combined)}")
    print(f"  Yes (Made):       {n_yes}")
    print(f"  No  (Missed):     {n_no}")
    print(f"  Frame-level  → {frame_file}")
    print(f"  Video-level  → {video_file}")
    print(f"  Summary      → {summary_file}")
    print(f"  Time:         {elapsed:.2f}s")
    print("=" * 70)

    return combined
