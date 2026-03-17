"""
main.py — CLI Entry Point for the Basketball Shot Prediction Pipeline
======================================================================
Orchestrates all pipeline stages in order:

  Step 1  Extract biomechanical features from all videos
  Step 2  Extract raw skeleton data + generate avg-pose visualisation
  Step 3  (Optional) Generate mesh-overlay videos  ← slow, off by default
  Step 4  Train & evaluate SVM
  Step 5  Train & evaluate PyTorch ANN
  Step 6  Train & evaluate Ensemble (Random Forest + SMOTE)
  Step 7  Print comparative summary of all models

Run with:
    cd "c:\\Users\\LOQ\\Desktop\\Uni Work\\Semesters\\Semester 7\\ADIP"
    python -m basketball_pipeline.main
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import BASE_DIR, FEATURES_FILE, OUTPUT_DIR, RANDOM_STATE
from . import classification as clf
from . import feature_engineering as fe
from . import kinematic_extraction as ke
from . import pose_visualization as pv


# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION FLAGS  — toggle individual pipeline steps
# ──────────────────────────────────────────────────────────────────────────────
RUN_FEATURE_EXTRACTION   = True   # Step 1  — process videos → feature Excel
RUN_SKELETON_EXTRACTION  = True   # Step 2a — raw skeleton CSV
RUN_AVG_POSE_VIZ         = True   # Step 2b — avg pose comparison + animation
RUN_MESH_OVERLAY         = False  # Step 3  — ⚠ slow, one overlay per video
RUN_SVM                  = True   # Step 4
RUN_ANN                  = True   # Step 5
RUN_ENSEMBLE             = True   # Step 6


def main() -> None:
    """Execute the full pipeline."""
    pipeline_start = time.time()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ──────────────────────────────────────────────────────────────────────
    # STEP 1:  Feature extraction  (videos → frame-level + video-level)
    # ──────────────────────────────────────────────────────────────────────
    if RUN_FEATURE_EXTRACTION:
        print("\n" + "█" * 80)
        print("  STEP 1: FEATURE EXTRACTION FROM VIDEOS")
        print("█" * 80)

        if not os.path.exists(BASE_DIR):
            print(f"\n⚠ BASE_DIR not found: {BASE_DIR}")
            print("  Please update config.BASE_DIR and ensure the following structure:")
            print(f"  {BASE_DIR}/")
            print("    ├── yes_shots/")
            print("    │   ├── Y_1.mp4")
            print("    │   └── …")
            print("    └── no_shots/")
            print("        ├── N_1.mp4")
            print("        └── …")
        else:
            fe.process_all_videos(BASE_DIR, OUTPUT_DIR)

    # ──────────────────────────────────────────────────────────────────────
    # STEP 2:  Raw skeleton data + average pose visualisation
    # ──────────────────────────────────────────────────────────────────────
    skeleton_csv = os.path.join(OUTPUT_DIR, "master_skeleton_data.csv")

    if RUN_SKELETON_EXTRACTION:
        print("\n" + "█" * 80)
        print("  STEP 2a: RAW SKELETON EXTRACTION")
        print("█" * 80)

        if os.path.exists(BASE_DIR):
            # Determine if videos are in a flat directory or yes_shots/no_shots
            yes_dir = os.path.join(BASE_DIR, "yes_shots")
            no_dir  = os.path.join(BASE_DIR, "no_shots")
            if os.path.exists(yes_dir) or os.path.exists(no_dir):
                # If using subdirectories, we need to process both and merge
                dfs = []
                for sub, lbl_prefix in [("yes_shots", "Y"), ("no_shots", "N")]:
                    sub_dir = os.path.join(BASE_DIR, sub)
                    if os.path.exists(sub_dir):
                        df = ke.extract_raw_skeleton_batch(sub_dir, skeleton_csv + ".tmp")
                        if not df.empty:
                            dfs.append(df)
                if dfs:
                    combined = pd.concat(dfs, ignore_index=True)
                    combined.to_csv(skeleton_csv, index=False)
                    print(f"  Combined skeleton data → {skeleton_csv}")
            else:
                # Flat directory with Y_/N_ prefixed files
                ke.extract_raw_skeleton_batch(BASE_DIR, skeleton_csv)

    if RUN_AVG_POSE_VIZ:
        print("\n" + "█" * 80)
        print("  STEP 2b: AVERAGE POSE VISUALISATION")
        print("█" * 80)

        if os.path.exists(skeleton_csv):
            avg_poses = pv.compute_average_poses(skeleton_csv)
            if not avg_poses.empty:
                pv.plot_release_comparison(
                    avg_poses,
                    os.path.join(OUTPUT_DIR, "average_release_pose_comparison.png"),
                )
                pv.generate_shot_animation(
                    avg_poses,
                    os.path.join(OUTPUT_DIR, "shot_simulation_comparison.gif"),
                )
        else:
            print(f"  ⚠ Skeleton CSV not found: {skeleton_csv}")

    # ──────────────────────────────────────────────────────────────────────
    # STEP 3:  Mesh overlay videos  (optional — slow)
    # ──────────────────────────────────────────────────────────────────────
    if RUN_MESH_OVERLAY:
        print("\n" + "█" * 80)
        print("  STEP 3: MESH OVERLAY VIDEO GENERATION")
        print("█" * 80)

        mesh_dir = os.path.join(OUTPUT_DIR, "mesh_overlays")
        os.makedirs(mesh_dir, exist_ok=True)

        for sub in ["yes_shots", "no_shots"]:
            sub_dir = os.path.join(BASE_DIR, sub)
            if not os.path.exists(sub_dir):
                continue
            for vf in sorted(os.listdir(sub_dir)):
                if vf.lower().endswith((".mp4", ".avi", ".mov")):
                    ke.generate_mesh_overlay_video(
                        os.path.join(sub_dir, vf),
                        os.path.join(mesh_dir, f"mesh_{vf}"),
                    )

    # ──────────────────────────────────────────────────────────────────────
    # STEPS 4-6:  ML Classification
    # ──────────────────────────────────────────────────────────────────────
    features_file = FEATURES_FILE
    if not os.path.exists(features_file):
        print(f"\n⚠ Feature file not found: {features_file}")
        print("  Run Step 1 first, or update config.FEATURES_FILE.")
    else:
        # Load & split once (shared across all models)
        X, y, video_names, df = clf.load_and_prepare_data(features_file)

        unique = np.unique(y)
        test_size = 0.2 if len(y) >= 20 else 0.25

        X_train, X_test, y_train, y_test, names_train, names_test = train_test_split(
            X, y, video_names,
            test_size=test_size,
            random_state=RANDOM_STATE,
            stratify=y if len(unique) == 2 else None,
        )

        print(f"\n  Train set: {len(y_train)} | Test set: {len(y_test)}")
        print(f"  Train — Made: {(y_train==1).sum()}, Missed: {(y_train==0).sum()}")
        print(f"  Test  — Made: {(y_test==1).sum()}, Missed: {(y_test==0).sum()}")

        all_results: dict = {}

        # ── STEP 4: SVM ──
        if RUN_SVM:
            print("\n" + "█" * 80)
            print("  STEP 4: SVM CLASSIFICATION")
            print("█" * 80)
            all_results["SVM"] = clf.train_svm(
                X_train.values, y_train, X_test.values, y_test, names_test,
                output_dir=os.path.join(OUTPUT_DIR, "svm_results"),
            )

        # ── STEP 5: PyTorch ANN ──
        if RUN_ANN:
            print("\n" + "█" * 80)
            print("  STEP 5: PyTorch ANN CLASSIFICATION")
            print("█" * 80)
            all_results["PyTorch ANN"] = clf.train_ann(
                X_train.values.astype(np.float32),
                y_train,
                X_test.values.astype(np.float32),
                y_test,
                names_test,
                output_dir=os.path.join(OUTPUT_DIR, "ann_results"),
            )

        # ── STEP 6: Ensemble (RF + SMOTE) ──
        if RUN_ENSEMBLE:
            print("\n" + "█" * 80)
            print("  STEP 6: ENSEMBLE (RF + SMOTE) CLASSIFICATION")
            print("█" * 80)
            all_results["Ensemble (RF+SMOTE)"] = clf.train_ensemble_smote(
                X_train, y_train, X_test, y_test, names_test,
                output_dir=os.path.join(OUTPUT_DIR, "ensemble_results"),
            )

        # ──────────────────────────────────────────────────────────────────
        # STEP 7:  Comparative Summary
        # ──────────────────────────────────────────────────────────────────
        if all_results:
            print("\n" + "█" * 80)
            print("  STEP 7: COMPARATIVE SUMMARY")
            print("█" * 80)

            header = f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AUC':>10}"
            print(f"\n{header}")
            print("─" * len(header))
            for name, res in all_results.items():
                print(f"{name:<25} {res['test_accuracy']:>10.4f} {res['precision']:>10.4f} "
                      f"{res['recall']:>10.4f} {res['f1']:>10.4f} {res['auc']:>10.4f}")
            print("─" * len(header))

    # ──────────────────────────────────────────────────────────────────────
    total_time = time.time() - pipeline_start
    print(f"\n{'='*80}")
    print(f"✅ PIPELINE COMPLETE — Total time: {total_time:.2f}s")
    print(f"   All outputs saved to: {os.path.abspath(OUTPUT_DIR)}/")
    print("=" * 80)


if __name__ == "__main__":
    main()
