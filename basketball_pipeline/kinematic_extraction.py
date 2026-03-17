"""
kinematic_extraction.py — Module 1: Video → Raw Pose Landmark Data
====================================================================
Provides three extraction modes:
  1. extract_landmarks_single_video  — one video → wide-format CSV (124 cols)
  2. generate_mesh_overlay_video     — one video → MP4 with MediaPipe mesh drawn
  3. extract_raw_skeleton_batch      — all Y_/N_ videos → master_skeleton_data.csv

Sources: pose_landmark_video.ipynb, pose_landmark_video_mesh.ipynb,
         avg_pose_gen.ipynb (cell 2)
"""

from __future__ import annotations

import os
import time
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from .config import ALL_POSE_LANDMARKS_TO_TRACK, mp_pose

# MediaPipe drawing utility (used only by mesh overlay)
mp_drawing = mp.solutions.drawing_utils


# ──────────────────────────────────────────────────────────────────────────────
# 1.  SINGLE-VIDEO  →  Wide-Format CSV
# ──────────────────────────────────────────────────────────────────────────────

def extract_landmarks_single_video(
    video_path: str,
    output_csv: Optional[str] = None,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> pd.DataFrame:
    """
    Extract full-body 3D pose landmarks (x, y, z, visibility) for every frame
    of a single video and return a wide-format DataFrame (one row per frame,
    124 columns = 31 landmarks × 4 values).

    Parameters
    ----------
    video_path : str
        Path to the input .mp4 / .avi / .mov file.
    output_csv : str, optional
        If provided, the DataFrame is also saved to this CSV path.
    min_detection_confidence : float
        MediaPipe detection confidence threshold.
    min_tracking_confidence : float
        MediaPipe tracking confidence threshold.

    Returns
    -------
    pd.DataFrame
        Wide-format DataFrame indexed by frame number.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Starting FULL BODY analysis of video: {os.path.basename(video_path)}")
    print(f"Total frames to process: {total_frames}")

    data_rows: list[dict] = []

    with mp_pose.Pose(
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    ) as pose:
        frame_idx = 0
        start_time = time.time()

        while cap.isOpened():
            success, image = cap.read()
            if not success:
                break

            # Pre-process: BGR → RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            results = pose.process(image_rgb)

            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                for joint_enum, joint_name in ALL_POSE_LANDMARKS_TO_TRACK.items():
                    lm = landmarks[joint_enum.value]
                    data_rows.append({
                        "frame": frame_idx,
                        "joint_name": joint_name,
                        "x_norm": lm.x,
                        "y_norm": lm.y,
                        "z_depth": lm.z,
                        "visibility": lm.visibility,
                    })

            frame_idx += 1
            if frame_idx % 100 == 0:
                elapsed = time.time() - start_time
                print(f"  Processing... Frame {frame_idx}/{total_frames} | "
                      f"Rate: {frame_idx / elapsed:.2f} FPS")

    cap.release()

    if not data_rows:
        print("⚠ No pose landmarks detected in the video.")
        return pd.DataFrame()

    # ── Pivot to wide format ──
    df_long = pd.DataFrame(data_rows)
    df_wide = (
        df_long
        .set_index(["frame", "joint_name"])[["x_norm", "y_norm", "z_depth", "visibility"]]
        .unstack()
    )
    df_wide.columns = [f"{col[0]}_{col[1]}" for col in df_wide.columns]

    # Re-order columns: x, y, z, vis for each joint in landmark order
    ordered_joints = list(ALL_POSE_LANDMARKS_TO_TRACK.values())
    col_order = []
    for joint in ordered_joints:
        col_order += [
            f"x_norm_{joint}", f"y_norm_{joint}",
            f"z_depth_{joint}", f"visibility_{joint}",
        ]
    df_wide = df_wide.reindex(columns=col_order)

    if output_csv:
        df_wide.to_csv(output_csv)
        print(f"✅ Saved wide-format CSV → {output_csv}  (shape {df_wide.shape})")

    print(f"✅ Extraction complete — {df_wide.shape[0]} frames, {df_wide.shape[1]} columns")
    return df_wide


# ──────────────────────────────────────────────────────────────────────────────
# 2.  MESH OVERLAY VIDEO
# ──────────────────────────────────────────────────────────────────────────────

def generate_mesh_overlay_video(
    video_path: str,
    output_path: str = "output_mesh_overlay.mp4",
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> None:
    """
    Read *video_path*, run MediaPipe Pose on every frame, draw the skeleton
    mesh overlay, and write the result to *output_path* as an MP4.

    Parameters
    ----------
    video_path : str
        Input video file.
    output_path : str
        Destination for the annotated video.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Starting mesh overlay for: {os.path.basename(video_path)}")
    print(f"Resolution: {frame_w}×{frame_h} @ {int(fps)} FPS | Frames: {total_frames}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))

    with mp_pose.Pose(
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    ) as pose:
        frame_idx = 0
        start_time = time.time()
        prev_time = time.time()

        while cap.isOpened():
            success, image = cap.read()
            if not success:
                break

            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            results = pose.process(image_rgb)

            # Draw mesh on original BGR frame
            image.flags.writeable = True
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    image,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing.DrawingSpec(
                        color=(0, 255, 0), thickness=2, circle_radius=3
                    ),
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=(255, 0, 0), thickness=2, circle_radius=2
                    ),
                )

            # HUD
            curr_time = time.time()
            fps_current = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time
            cv2.putText(image, f"Proc FPS: {int(fps_current)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(image, f"Frame: {frame_idx}/{total_frames}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            out.write(image)
            frame_idx += 1

    cap.release()
    out.release()

    total_time = time.time() - start_time
    print(f"✅ Mesh overlay video saved → {output_path}")
    print(f"   Frames processed: {frame_idx} | Time: {total_time:.2f}s")


# ──────────────────────────────────────────────────────────────────────────────
# 3.  BATCH EXTRACTION  →  master_skeleton_data.csv
# ──────────────────────────────────────────────────────────────────────────────

def _process_single_video_raw(video_path: str, label: str) -> list[dict]:
    """
    Extract raw x/y/z/visibility for all 31 landmarks per frame, returning
    a list of flat row dicts (one dict per frame with ~127 columns).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ⚠ Error opening {video_path}")
        return []

    video_name = os.path.basename(video_path)
    print(f"  Processing: {video_name} (Label: {label})")

    rows: list[dict] = []
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        frame_idx = 0
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                break

            image.flags.writeable = False
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)

            if results.pose_landmarks:
                row: dict = {
                    "video_name": video_name,
                    "label": label,
                    "frame": frame_idx,
                }
                landmarks = results.pose_landmarks.landmark
                for joint_enum, joint_name in ALL_POSE_LANDMARKS_TO_TRACK.items():
                    lm = landmarks[joint_enum.value]
                    row[f"x_norm_{joint_name}"] = lm.x
                    row[f"y_norm_{joint_name}"] = lm.y
                    row[f"z_depth_{joint_name}"] = lm.z
                    row[f"visibility_{joint_name}"] = lm.visibility
                rows.append(row)

            frame_idx += 1

    cap.release()
    return rows


def extract_raw_skeleton_batch(
    base_dir: str,
    output_csv: str = "master_skeleton_data.csv",
) -> pd.DataFrame:
    """
    Iterate over all Y_*.mp4 and N_*.mp4 files in *base_dir*, extract raw
    skeleton coordinates, and write a combined CSV.

    Parameters
    ----------
    base_dir : str
        Directory containing video files named with Y_ or N_ prefix.
    output_csv : str
        Output CSV path.

    Returns
    -------
    pd.DataFrame
        Combined DataFrame with columns [video_name, label, frame, x_norm_Nose, …].
    """
    start_time = time.time()
    all_rows: list[dict] = []

    print(f"\nScanning directory: {base_dir}")
    video_files = [
        f for f in os.listdir(base_dir)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ]

    for vf in sorted(video_files):
        label: Optional[str] = None
        if vf.upper().startswith("Y_"):
            label = "yes"
        elif vf.upper().startswith("N_"):
            label = "no"
        if label:
            rows = _process_single_video_raw(os.path.join(base_dir, vf), label)
            all_rows.extend(rows)
        else:
            print(f"  Skipping {vf} (no Y_/N_ prefix)")

    if not all_rows:
        print("⚠ No data extracted — check directory and filenames.")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    meta_cols = ["video_name", "label", "frame"]
    other_cols = [c for c in df.columns if c not in meta_cols]
    df = df[meta_cols + other_cols]

    df.to_csv(output_csv, index=False)
    elapsed = time.time() - start_time

    print(f"\n{'='*60}")
    print("✅ RAW SKELETON EXTRACTION COMPLETE")
    print(f"   Videos: {df['video_name'].nunique()}")
    print(f"   Frames: {len(df)}")
    print(f"   Columns: {len(df.columns)}")
    print(f"   Time: {elapsed:.2f}s")
    print(f"   Saved → {output_csv}")
    print("=" * 60)

    return df
