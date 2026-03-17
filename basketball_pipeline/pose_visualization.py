"""
pose_visualization.py — Average Pose Comparison & Shot Animation
=================================================================
Loads raw skeleton data (master_skeleton_data.csv), aligns each video's
frames to the release point, centers at mid-hip, mirrors left-handers,
then computes per-label averages for static and animated comparisons.

Source: avg_pose_gen.ipynb (cell 3)
"""

from __future__ import annotations

import os
from typing import Optional

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — needed for 3-D projection

from .config import LANDMARKS_LIST, SKELETON_CONNECTIONS


# ──────────────────────────────────────────────────────────────────────────────
# COMPUTE AVERAGE POSES  (aligned to release frame)
# ──────────────────────────────────────────────────────────────────────────────

def compute_average_poses(
    skeleton_csv: str,
    release_window: tuple[int, int] = (-30, 15),
) -> pd.DataFrame:
    """
    Load *skeleton_csv*, align each video to its release frame, center at
    mid-hip, mirror left-handed shooters, and return the per-label per-frame
    average pose DataFrame.

    Parameters
    ----------
    skeleton_csv : str
        Path to ``master_skeleton_data.csv`` produced by
        :func:`kinematic_extraction.extract_raw_skeleton_batch`.
    release_window : tuple[int, int]
        (frames_before, frames_after) the detected release frame to include.

    Returns
    -------
    pd.DataFrame
        Columns: label, rel_frame, <Landmark>_x, <Landmark>_y, <Landmark>_z …
    """
    print(f"Loading skeleton data from {skeleton_csv} …")
    df = pd.read_csv(skeleton_csv)

    if "video_name" not in df.columns:
        raise KeyError(f"'video_name' column missing. Found: {list(df.columns)}")

    before, after = abs(release_window[0]), release_window[1]
    aligned_poses: list[dict] = []

    print("Aligning poses to release point …")
    for video_name in df["video_name"].unique():
        vid = df[df["video_name"] == video_name].sort_values("frame").reset_index(drop=True)
        if vid.empty:
            continue

        # Detect shooting hand & release frame (minimum y = highest point on screen)
        min_l = vid["y_norm_Left Wrist"].min()
        min_r = vid["y_norm_Right Wrist"].min()
        if min_r < min_l:
            shooting_hand, release_idx = "Right", vid["y_norm_Right Wrist"].idxmin()
        else:
            shooting_hand, release_idx = "Left", vid["y_norm_Left Wrist"].idxmin()

        start = release_idx - before
        end   = release_idx + after
        if start < 0 or end >= len(vid):
            continue  # skip clips too short for the window

        window = vid.iloc[start : end + 1].copy()
        window["rel_frame"] = np.arange(-before, after + 1)
        label = vid["label"].iloc[0]
        is_lefty = shooting_hand == "Left"

        for _, row in window.iterrows():
            l_hip = np.array([row["x_norm_Left Hip"], row["y_norm_Left Hip"], row["z_depth_Left Hip"]])
            r_hip = np.array([row["x_norm_Right Hip"], row["y_norm_Right Hip"], row["z_depth_Right Hip"]])
            mid_hip = (l_hip + r_hip) / 2.0

            frame_data: dict = {"video": video_name, "label": label, "rel_frame": row["rel_frame"]}

            for lm in LANDMARKS_LIST:
                try:
                    raw = np.array([row[f"x_norm_{lm}"], row[f"y_norm_{lm}"], row[f"z_depth_{lm}"]])
                except KeyError:
                    continue
                centered = raw - mid_hip

                if is_lefty:
                    centered[0] = -centered[0]  # mirror X
                    target = lm.replace("Left", "_TMP_").replace("Right", "Left").replace("_TMP_", "Right")
                else:
                    target = lm

                frame_data[f"{target}_x"] = centered[0]
                frame_data[f"{target}_y"] = centered[1]
                frame_data[f"{target}_z"] = centered[2]

            aligned_poses.append(frame_data)

    if not aligned_poses:
        print("⚠ No valid sequences found (clips may be too short for the window).")
        return pd.DataFrame()

    aligned_df = pd.DataFrame(aligned_poses)
    avg_poses = aligned_df.groupby(["label", "rel_frame"]).mean(numeric_only=True).reset_index()
    print("✅ Average poses computed successfully.")
    return avg_poses


# ──────────────────────────────────────────────────────────────────────────────
# INTERNAL HELPER — draw one skeleton on a 3-D axis
# ──────────────────────────────────────────────────────────────────────────────

def _plot_skeleton(ax, frame_data: pd.Series, color: str, label_prefix: str) -> None:
    """Draw a single skeleton (points + connections) on *ax*."""
    skip = {"Left Pinky", "Right Pinky", "Left Index", "Right Index",
            "Left Thumb", "Right Thumb"}
    xs, ys, zs = [], [], []
    for lm in LANDMARKS_LIST:
        if lm in skip:
            continue
        try:
            xs.append(frame_data[f"{lm}_x"])
            ys.append(-frame_data[f"{lm}_y"])  # invert for intuitive up-direction
            zs.append(frame_data[f"{lm}_z"])
        except KeyError:
            continue
    ax.scatter(xs, zs, ys, c=color, marker="o", s=20, label=label_prefix)

    for start, end in SKELETON_CONNECTIONS:
        try:
            xl = [frame_data[f"{start}_x"], frame_data[f"{end}_x"]]
            yl = [-frame_data[f"{start}_y"], -frame_data[f"{end}_y"]]
            zl = [frame_data[f"{start}_z"], frame_data[f"{end}_z"]]
            ax.plot(xl, zl, yl, color=color, linewidth=2)
        except KeyError:
            pass


# ──────────────────────────────────────────────────────────────────────────────
# STATIC PLOT  — Release-Moment Comparison
# ──────────────────────────────────────────────────────────────────────────────

def plot_release_comparison(
    avg_poses: pd.DataFrame,
    output_path: str = "average_release_pose_comparison.png",
) -> None:
    """
    Generate a side-by-side 3-D plot of the average Made (green) and Missed (red)
    skeleton at the release frame (rel_frame == 0).
    """
    print("Generating static release-comparison plot …")
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    try:
        yes_rel = avg_poses[(avg_poses["label"] == "yes") & (avg_poses["rel_frame"] == 0)].iloc[0]
        no_rel  = avg_poses[(avg_poses["label"] == "no")  & (avg_poses["rel_frame"] == 0)].iloc[0]
    except IndexError:
        print("⚠ Could not find frame 0 for both labels — skipping.")
        plt.close(fig)
        return

    _plot_skeleton(ax, yes_rel, "green", "Basket (Yes)")
    _plot_skeleton(ax, no_rel,  "red",   "Miss (No)")
    ax.set_title("Average Release Pose: Basket (Green) vs Miss (Red)")
    ax.set_xlabel("X"); ax.set_ylabel("Z"); ax.set_zlabel("Y")
    ax.set_xlim(-0.5, 0.5); ax.set_ylim(-0.5, 0.5); ax.set_zlim(-0.8, 0.8)
    ax.legend()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved → {output_path}")


# ──────────────────────────────────────────────────────────────────────────────
# ANIMATED GIF  — Made vs Missed shot simulation
# ──────────────────────────────────────────────────────────────────────────────

def generate_shot_animation(
    avg_poses: pd.DataFrame,
    output_path: str = "shot_simulation_comparison.gif",
    total_frames: int = 46,
) -> None:
    """
    Create an animated GIF showing the average Made and Missed shooting
    motion side-by-side, from 30 frames before release to 15 frames after.
    """
    print("Generating shot animation (this may take a moment) …")
    fig = plt.figure(figsize=(14, 6))
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")

    def _update(frame_num: int) -> None:
        ax1.clear(); ax2.clear()
        rel_t = frame_num - 30

        try:
            data_yes = avg_poses[(avg_poses["label"] == "yes") & (avg_poses["rel_frame"] == rel_t)].iloc[0]
            data_no  = avg_poses[(avg_poses["label"] == "no")  & (avg_poses["rel_frame"] == rel_t)].iloc[0]
        except IndexError:
            return

        _plot_skeleton(ax1, data_yes, "green", "Basket")
        ax1.set_title(f"Average BASKET (Frame {rel_t})")
        ax1.set_xlim(-0.5, 0.5); ax1.set_ylim(-0.5, 0.5); ax1.set_zlim(-0.8, 0.8)
        ax1.view_init(elev=10, azim=70)

        _plot_skeleton(ax2, data_no, "red", "Miss")
        ax2.set_title(f"Average MISS (Frame {rel_t})")
        ax2.set_xlim(-0.5, 0.5); ax2.set_ylim(-0.5, 0.5); ax2.set_zlim(-0.8, 0.8)
        ax2.view_init(elev=10, azim=70)

    ani = animation.FuncAnimation(fig, _update, frames=total_frames, interval=100)
    ani.save(output_path, writer="pillow")
    plt.close(fig)
    print(f"✅ Animation saved → {output_path}")
