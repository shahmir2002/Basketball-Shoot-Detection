"""
classification.py — Module 3: SVM, PyTorch ANN, Ensemble (RF+SMOTE) Classifiers
==================================================================================
Provides modular train / evaluate / save functions for three model families:
  1. SVM  — GridSearchCV over C, gamma, kernel, class_weight
  2. ANN  — PyTorch SimpleANN with manual hyperparameter search
  3. Ensemble — ImbPipeline(SMOTE + RandomForest) with GridSearchCV

Shared utilities: load_and_prepare_data, normalize_features, evaluate_model,
                  visualize_results, perform_pca_analysis, save_results.

Sources: svm.ipynb, ann.ipynb, ensemble.ipynb
"""

from __future__ import annotations

import os
from typing import Any, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

# imbalanced-learn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from .config import DEVICE, RANDOM_STATE

import warnings
warnings.filterwarnings("ignore")

# Reproducibility
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)
if DEVICE.type == "cuda":
    torch.cuda.manual_seed(RANDOM_STATE)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  SHARED: DATA LOADING & PREPROCESSING                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def load_and_prepare_data(
    features_file: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Load video-level features and prepare for classification.

    Returns
    -------
    X            : pd.DataFrame   – Numeric feature matrix (31 columns).
    y            : np.ndarray     – Binary labels (1 = made, 0 = missed).
    video_names  : np.ndarray     – Video filenames (for result tracking).
    df           : pd.DataFrame   – Original loaded DataFrame.
    """
    print(f"\n{'='*80}")
    print("LOADING AND PREPARING DATA")
    print("=" * 80)

    if not os.path.exists(features_file):
        raise FileNotFoundError(f"Feature file not found: {features_file}")

    df = pd.read_excel(features_file)
    print(f"\n✓ Loaded {len(df)} videos from {features_file}")

    counts = df["label"].value_counts()
    print(f"\nClass Distribution:")
    print(f"  Made shots  (yes): {counts.get('yes', 0)}")
    print(f"  Missed shots (no): {counts.get('no', 0)}")

    X = df.drop(["video_name", "label"], axis=1)
    y = (df["label"] == "yes").astype(int).values
    video_names = df["video_name"].values

    # Fill NaNs with column means
    missing = X.isnull().sum().sum()
    if missing > 0:
        print(f"\n⚠ {missing} missing values detected — filling with column means.")
        X = X.fillna(X.mean())

    print(f"\nFeature Matrix Shape: {X.shape}")
    print(f"Features ({X.shape[1]} total):")
    for i, col in enumerate(X.columns, 1):
        print(f"  {i:2d}. {col}")

    return X, y, video_names, df


def normalize_features(
    X_train: np.ndarray, X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Standardise features using StandardScaler (fit on train only).
    """
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    print(f"\n✓ Features normalised (mean ≈ 0, std ≈ 1)")
    return X_train_s, X_test_s, scaler


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  SHARED: EVALUATION & VISUALISATION                                      ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def evaluate_model(
    y_train: np.ndarray,
    y_train_pred: np.ndarray,
    y_test: np.ndarray,
    y_test_pred: np.ndarray,
    y_test_proba: np.ndarray,
    video_names_test: np.ndarray,
    model_name: str = "Model",
) -> dict[str, Any]:
    """
    Compute and print classification metrics for any model.

    Returns a results dict containing all metrics, predictions DataFrame, etc.
    """
    print(f"\n{'='*80}")
    print(f"EVALUATION — {model_name}")
    print("=" * 80)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc  = accuracy_score(y_test,  y_test_pred)
    prec = precision_score(y_test, y_test_pred, zero_division=0)
    rec  = recall_score(y_test, y_test_pred, zero_division=0)
    f1   = f1_score(y_test, y_test_pred, zero_division=0)
    prec_class = precision_score(y_test, y_test_pred, average=None, zero_division=0)
    rec_class  = recall_score(y_test, y_test_pred, average=None, zero_division=0)

    try:
        auc = roc_auc_score(y_test, y_test_proba)
    except Exception:
        auc = 0.0

    cm = confusion_matrix(y_test, y_test_pred)

    print(f"\n{'─'*80}")
    print("PERFORMANCE METRICS")
    print("─" * 80)
    print(f"Training Accuracy:   {train_acc:.4f}")
    print(f"Test Accuracy:       {test_acc:.4f}")
    print(f"Test Precision:      {prec:.4f}  (Made Shot class)")
    print(f"Test Recall:         {rec:.4f}  (Made Shot class)")
    print(f"Test F1-Score:       {f1:.4f}  (Made Shot class)")
    print(f"Test AUC-ROC:        {auc:.4f}")

    print(f"\n{'─'*80}")
    print("PER-CLASS METRICS")
    print("─" * 80)
    print(f"Missed Shot — Precision: {prec_class[0]:.4f}, Recall: {rec_class[0]:.4f}")
    if len(prec_class) > 1:
        print(f"Made Shot   — Precision: {prec_class[1]:.4f}, Recall: {rec_class[1]:.4f}")

    print(f"\n{'─'*80}")
    print("CLASSIFICATION REPORT")
    print("─" * 80)
    print(classification_report(
        y_test, y_test_pred,
        target_names=["Missed Shot", "Made Shot"],
        digits=4, zero_division=0,
    ))

    print("Confusion Matrix:")
    print(f"                 Predicted")
    print(f"                 Miss  Make")
    print(f"Actual  Miss     {cm[0,0]:4d}  {cm[0,1]:4d}")
    if cm.shape[0] > 1:
        print(f"        Make     {cm[1,0]:4d}  {cm[1,1]:4d}")

    pred_df = pd.DataFrame({
        "video_name":      video_names_test,
        "true_label":      ["Made" if y == 1 else "Missed" for y in y_test],
        "predicted_label":  ["Made" if y == 1 else "Missed" for y in y_test_pred],
        "probability_made":   y_test_proba,
        "probability_missed": 1 - y_test_proba,
        "correct": y_test == y_test_pred,
    })

    misclassified = pred_df[~pred_df["correct"]]
    if not misclassified.empty:
        print(f"\nMisclassified Videos ({len(misclassified)}):")
        for _, r in misclassified.iterrows():
            print(f"  {r['video_name']}: True={r['true_label']}, "
                  f"Pred={r['predicted_label']}, P(Made)={r['probability_made']:.3f}")

    return {
        "train_accuracy": train_acc, "test_accuracy": test_acc,
        "precision": prec, "recall": rec, "f1": f1, "auc": auc,
        "y_test_pred": y_test_pred, "y_test_proba": y_test_proba,
        "confusion_matrix": cm, "predictions_df": pred_df,
    }


def visualize_results(results: dict, output_dir: str, model_name: str = "Model") -> None:
    """
    Generate confusion-matrix heatmap, ROC curve, and performance bar chart.
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_style("whitegrid")

    # 1. Confusion Matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(results["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                xticklabels=["Missed", "Made"], yticklabels=["Missed", "Made"],
                cbar_kws={"label": "Count"})
    plt.title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")
    plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 2. ROC Curve
    plt.figure(figsize=(8, 6))
    fpr, tpr, _ = roc_curve(
        results["predictions_df"]["true_label"] == "Made", results["y_test_proba"],
    )
    plt.plot(fpr, tpr, color="darkorange", lw=2,
             label=f"ROC curve (AUC = {results['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "navy", lw=2, ls="--", label="Random Classifier")
    plt.xlim([0, 1]); plt.ylim([0, 1.05])
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right"); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roc_curve.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Performance Metrics Bar Chart
    plt.figure(figsize=(10, 6))
    names  = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
    values = [results["test_accuracy"], results["precision"],
              results["recall"], results["f1"], results["auc"]]
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6"]
    bars = plt.bar(names, values, color=colors, edgecolor="black", linewidth=1.5)
    plt.ylim([0, 1.1])
    plt.axhline(0.5, color="red", ls="--", lw=1, alpha=0.5, label="Baseline")
    for b in bars:
        plt.text(b.get_x() + b.get_width() / 2, b.get_height(),
                 f"{b.get_height():.3f}", ha="center", va="bottom", fontweight="bold")
    plt.title(f"{model_name} Performance Metrics", fontsize=14, fontweight="bold")
    plt.ylabel("Score"); plt.grid(axis="y", alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "performance_metrics.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print(f"✓ Visualisations saved → {output_dir}/")


def perform_pca_analysis(
    X_train: np.ndarray, X_test: np.ndarray,
    y_train: np.ndarray, y_test: np.ndarray,
    output_dir: str,
) -> PCA:
    """Apply 2-component PCA and save a scatter plot."""
    pca = PCA(n_components=2)
    Xtr = pca.fit_transform(X_train)
    Xte = pca.transform(X_test)
    ev  = pca.explained_variance_ratio_

    print(f"\n✓ PCA: PC1={ev[0]:.2%}, PC2={ev[1]:.2%}, Total={sum(ev):.2%}")

    plt.figure(figsize=(10, 8))
    for lb, c, m, nm in [(0, "red", "x", "Missed"), (1, "green", "o", "Made")]:
        mask = y_train == lb
        plt.scatter(Xtr[mask, 0], Xtr[mask, 1], c=c, marker=m, s=100,
                    alpha=0.6, edgecolors="black", linewidth=1, label=f"{nm} (Train)")
    for lb, c, m, nm in [(0, "darkred", "s", "Missed"), (1, "darkgreen", "^", "Made")]:
        mask = y_test == lb
        plt.scatter(Xte[mask, 0], Xte[mask, 1], c=c, marker=m, s=150,
                    alpha=0.8, edgecolors="black", linewidth=1.5, label=f"{nm} (Test)")

    plt.xlabel(f"PC1 ({ev[0]:.1%} var.)")
    plt.ylabel(f"PC2 ({ev[1]:.1%} var.)")
    plt.title("PCA Visualisation of Basketball Shot Features", fontsize=14, fontweight="bold")
    plt.legend(loc="best"); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pca_visualization.png"), dpi=300, bbox_inches="tight")
    plt.close()
    return pca


def save_results(
    output_dir: str,
    results: dict,
    best_params: dict,
    model_name: str,
    model_obj: Any = None,
    scaler: Optional[StandardScaler] = None,
    history: Optional[dict] = None,
) -> None:
    """Persist model artefacts, predictions, and a summary report."""
    os.makedirs(output_dir, exist_ok=True)

    # Model / pipeline
    if model_obj is not None:
        if isinstance(model_obj, nn.Module):
            torch.save(model_obj.state_dict(), os.path.join(output_dir, "pytorch_model_state.pth"))
            print(f"✓ PyTorch model saved → {output_dir}/pytorch_model_state.pth")
        else:
            joblib.dump(model_obj, os.path.join(output_dir, "model.pkl"))
            print(f"✓ Model saved → {output_dir}/model.pkl")

    # Scaler
    if scaler:
        joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))

    # Predictions
    results["predictions_df"].to_excel(os.path.join(output_dir, "test_predictions.xlsx"), index=False)

    # Summary
    with open(os.path.join(output_dir, "summary_report.txt"), "w") as f:
        f.write("=" * 80 + "\n")
        f.write(f"BASKETBALL SHOT CLASSIFICATION — {model_name} SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        f.write("BEST HYPERPARAMETERS:\n" + "-" * 80 + "\n")
        for k, v in best_params.items():
            f.write(f"  {k}: {v}\n")
        if history:
            f.write(f"\n\nTRAINING HISTORY (Last Epoch):\n{'-'*80}\n")
            f.write(f"  Last Training Loss: {history['loss'][-1]:.4f}\n")
        f.write(f"\n\nPERFORMANCE METRICS:\n{'-'*80}\n")
        for k in ["train_accuracy", "test_accuracy", "precision", "recall", "f1", "auc"]:
            f.write(f"  {k}: {results[k]:.4f}\n")
        f.write(f"\n\nCONFUSION MATRIX:\n{'-'*80}\n")
        cm = results["confusion_matrix"]
        f.write(f"            Predicted\n            Miss  Make\n")
        f.write(f"Actual Miss    {cm[0,0]:4d}  {cm[0,1]:4d}\n")
        if cm.shape[0] > 1:
            f.write(f"       Make    {cm[1,0]:4d}  {cm[1,1]:4d}\n")

    print(f"✓ Summary report saved → {output_dir}/summary_report.txt")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  MODEL 1: SVM                                                           ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def train_svm(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray,  y_test: np.ndarray,
    video_names_test: np.ndarray,
    output_dir: str = "svm_results",
) -> dict[str, Any]:
    """
    Full SVM pipeline: GridSearchCV → train → evaluate → save.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*80}")
    print("  SVM CLASSIFICATION")
    print("=" * 80)

    # Normalise
    X_tr, X_te, scaler = normalize_features(X_train, X_test)

    # Grid Search
    param_grid = {
        "C": [0.01, 0.1, 1, 10, 100],
        "gamma": ["scale", "auto", 0.001, 0.01, 0.1],
        "kernel": ["rbf", "linear"],
        "class_weight": ["balanced", None],
    }
    unique, counts = np.unique(y_train, return_counts=True)
    n_splits = min(5, min(counts))
    if n_splits < 2:
        n_splits = 2

    svm = SVC(random_state=RANDOM_STATE, probability=True)
    gs = GridSearchCV(
        svm, param_grid,
        cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1_macro", n_jobs=-1, verbose=1,
    )
    print(f"\nPerforming Grid Search ({n_splits}-Fold Stratified CV) …")
    gs.fit(X_tr, y_train)
    print(f"Best params: {gs.best_params_}  |  Best CV F1: {gs.best_score_:.4f}")

    best_model = gs.best_estimator_

    # Evaluate
    y_tr_pred   = best_model.predict(X_tr)
    y_te_pred   = best_model.predict(X_te)
    y_te_proba  = best_model.predict_proba(X_te)[:, 1]

    results = evaluate_model(y_train, y_tr_pred, y_test, y_te_pred,
                             y_te_proba, video_names_test, model_name="SVM")

    # Visualise & Save
    visualize_results(results, output_dir, model_name="SVM")
    try:
        perform_pca_analysis(X_tr, X_te, y_train, y_test, output_dir)
    except Exception as e:
        print(f"⚠ PCA failed: {e}")
    save_results(output_dir, results, gs.best_params_, "SVM",
                 model_obj=best_model, scaler=scaler)

    return results


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  MODEL 2: PyTorch ANN                                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class SimpleANN(nn.Module):
    """
    Configurable feed-forward ANN for binary classification.
    Architecture: Input → [Linear → ReLU → Dropout] × (1 + num_layers) → Linear(1)
    """
    def __init__(self, input_dim: int, hidden_dim: int = 64,
                 num_layers: int = 1, dropout_rate: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = []
        cur = input_dim

        # First hidden layer
        layers += [nn.Linear(cur, hidden_dim), nn.ReLU(), nn.Dropout(dropout_rate)]
        cur = hidden_dim

        # Additional hidden layers (halving width each time)
        for _ in range(num_layers):
            nxt = max(cur // 2, 1)
            layers += [nn.Linear(cur, nxt), nn.ReLU(), nn.Dropout(dropout_rate / 2)]
            cur = nxt

        # Output (raw logit — sigmoid handled by loss function)
        layers.append(nn.Linear(cur, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(1)


def _get_pos_weight(y: np.ndarray) -> Optional[torch.Tensor]:
    """Compute positive-class weight for BCEWithLogitsLoss (inverse freq ratio)."""
    unique, counts = np.unique(y, return_counts=True)
    if len(unique) < 2:
        return None
    weights = len(y) / (2.0 * counts)
    return torch.tensor(weights[1] / weights[0], dtype=torch.float32).to(DEVICE)


def train_ann(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray,  y_test: np.ndarray,
    video_names_test: np.ndarray,
    output_dir: str = "pytorch_ann_results",
) -> dict[str, Any]:
    """
    Full PyTorch ANN pipeline: manual hyperparameter search → train → evaluate → save.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*80}")
    print("  PyTorch ANN CLASSIFICATION")
    print("=" * 80)

    # Normalise
    X_tr, X_te, scaler = normalize_features(X_train, X_test)
    input_dim = X_tr.shape[1]

    # ── Manual hyperparameter search ──
    param_grid = {
        "hidden_dim": [32, 64],
        "learning_rate": [0.001, 0.0001],
        "epochs": [50, 100],
    }

    X_cv, X_val, y_cv, y_val = train_test_split(
        X_tr, y_train, test_size=0.15, random_state=RANDOM_STATE, stratify=y_train,
    )
    X_cv_t  = torch.tensor(X_cv, dtype=torch.float32).to(DEVICE)
    y_cv_t  = torch.tensor(y_cv, dtype=torch.float32).to(DEVICE)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)

    pos_w = _get_pos_weight(y_train)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_score, best_params = 0.0, {}
    print("\nSearching hyperparameters …")
    for hd in param_grid["hidden_dim"]:
        for lr in param_grid["learning_rate"]:
            for ep in param_grid["epochs"]:
                m = SimpleANN(input_dim, hd, 1, 0.2).to(DEVICE)
                opt = optim.Adam(m.parameters(), lr=lr)
                ds = TensorDataset(X_cv_t, y_cv_t)
                dl = DataLoader(ds, batch_size=32, shuffle=True)

                m.train()
                for _ in range(ep):
                    for xb, yb in dl:
                        opt.zero_grad()
                        criterion(m(xb), yb).backward()
                        opt.step()

                m.eval()
                with torch.no_grad():
                    preds = (torch.sigmoid(m(X_val_t)) > 0.5).int().cpu().numpy()
                score = f1_score(y_val, preds, zero_division=0)

                if score > best_score:
                    best_score = score
                    best_params = {"hidden_dim": hd, "learning_rate": lr, "epochs": ep,
                                   "num_layers": 1, "dropout_rate": 0.2}
                print(f"  HD={hd}, LR={lr}, EP={ep} → Val F1: {score:.4f}")

    print(f"\nBest: {best_params}  |  F1: {best_score:.4f}")

    # ── Train final model ──
    hd = best_params["hidden_dim"]
    lr = best_params["learning_rate"]
    ep = best_params["epochs"]
    model = SimpleANN(input_dim, hd, 1, 0.2).to(DEVICE)
    optimiser = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32).to(DEVICE)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32).to(DEVICE)
    ds = TensorDataset(X_tr_t, y_tr_t)
    dl = DataLoader(ds, batch_size=32, shuffle=True)

    history: dict[str, list[float]] = {"loss": []}
    model.train()
    for epoch in range(ep):
        epoch_loss = 0.0
        for xb, yb in dl:
            optimiser.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward(); optimiser.step()
            epoch_loss += loss.item() * xb.size(0)
        history["loss"].append(epoch_loss / len(X_tr))
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch [{epoch+1}/{ep}], Loss: {history['loss'][-1]:.4f}")

    # ── Evaluate ──
    model.eval()
    X_te_t = torch.tensor(X_te, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        tr_proba = torch.sigmoid(model(X_tr_t)).cpu().numpy()
        te_proba = torch.sigmoid(model(X_te_t)).cpu().numpy()

    y_tr_pred = (tr_proba > 0.5).astype(int)
    y_te_pred = (te_proba > 0.5).astype(int)

    results = evaluate_model(y_train, y_tr_pred, y_test, y_te_pred,
                             te_proba, video_names_test, model_name="PyTorch ANN")

    # ── Training loss curve ──
    plt.figure(figsize=(8, 6))
    plt.plot(history["loss"], label="Training Loss", color="blue")
    plt.title("PyTorch ANN Training Loss", fontsize=14, fontweight="bold")
    plt.ylabel("Loss"); plt.xlabel("Epoch"); plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(os.path.join(output_dir, "training_loss.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Visualise & save
    if len(np.unique(y_te_pred)) > 1:
        visualize_results(results, output_dir, model_name="PyTorch ANN")
    try:
        perform_pca_analysis(X_tr, X_te, y_train, y_test, output_dir)
    except Exception as e:
        print(f"⚠ PCA failed: {e}")
    save_results(output_dir, results, best_params, "PyTorch ANN",
                 model_obj=model, scaler=scaler, history=history)

    return results


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  MODEL 3: ENSEMBLE (Random Forest + SMOTE)                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def train_ensemble_smote(
    X_train: pd.DataFrame, y_train: np.ndarray,
    X_test: pd.DataFrame,  y_test: np.ndarray,
    video_names_test: np.ndarray,
    output_dir: str = "ensemble_results",
) -> dict[str, Any]:
    """
    Full Ensemble pipeline: ImbPipeline(SMOTE + RF) with GridSearchCV → evaluate → save.
    Note: SMOTE is applied **inside** cross-validation folds to prevent data leakage.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*80}")
    print("  ENSEMBLE (RF + SMOTE) CLASSIFICATION")
    print("=" * 80)

    # Keep a scaler for PCA only (RF doesn't need scaling)
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train)
    X_te_scaled = scaler.transform(X_test)

    # ── Pipeline ──
    pipeline = ImbPipeline([
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("rf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
    ])

    param_grid = {
        "rf__n_estimators": [200, 300, 500],
        "rf__max_depth": [3, 5],
        "rf__min_samples_split": [5, 10],
        "rf__min_samples_leaf": [4, 8],
        "rf__class_weight": ["balanced"],
        "smote__sampling_strategy": ["minority"],
    }

    unique, counts = np.unique(y_train, return_counts=True)
    n_splits = min(5, min(counts))
    if n_splits < 2:
        n_splits = 2

    gs = GridSearchCV(
        pipeline, param_grid,
        cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1_macro", n_jobs=-1, verbose=1,
    )
    print(f"\nPerforming Grid Search with SMOTE Pipeline ({n_splits}-Fold) …")
    gs.fit(X_train, y_train)
    print(f"Best params: {gs.best_params_}")
    print(f"Best CV F1-macro: {gs.best_score_:.4f}")

    # Re-train with best params
    rf_params    = {k.replace("rf__", ""): v for k, v in gs.best_params_.items() if k.startswith("rf__")}
    smote_params = {k.replace("smote__", ""): v for k, v in gs.best_params_.items() if k.startswith("smote__")}

    final_pipe = ImbPipeline([
        ("smote", SMOTE(random_state=RANDOM_STATE, **smote_params)),
        ("rf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **rf_params)),
    ])
    final_pipe.fit(X_train, y_train)

    # Evaluate
    y_tr_pred  = final_pipe.predict(X_train)
    y_te_pred  = final_pipe.predict(X_test)
    y_te_proba = final_pipe.predict_proba(X_test)[:, 1]

    results = evaluate_model(y_train, y_tr_pred, y_test, y_te_pred,
                             y_te_proba, video_names_test,
                             model_name="Ensemble (RF+SMOTE)")

    # Feature importance chart
    rf_model = final_pipe.named_steps["rf"]
    if hasattr(rf_model, "feature_importances_"):
        imp_df = pd.DataFrame({
            "Feature": X_test.columns if hasattr(X_test, "columns") else [f"f{i}" for i in range(X_test.shape[1])],
            "Importance": rf_model.feature_importances_,
        }).sort_values("Importance", ascending=False)

        plt.figure(figsize=(12, 8))
        sns.barplot(x="Importance", y="Feature", data=imp_df.head(15), palette="viridis")
        plt.title("Top 15 Feature Importances (RF+SMOTE)", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "feature_importance.png"), dpi=300, bbox_inches="tight")
        plt.close()

    # Visualise & save
    if len(np.unique(y_te_pred)) > 1:
        visualize_results(results, output_dir, model_name="Ensemble (RF+SMOTE)")
    try:
        perform_pca_analysis(X_tr_scaled, X_te_scaled, y_train, y_test, output_dir)
    except Exception as e:
        print(f"⚠ PCA failed: {e}")
    save_results(output_dir, results, gs.best_params_, "Ensemble (RF+SMOTE)",
                 model_obj=final_pipe, scaler=scaler)

    # Class imbalance chart
    plt.figure(figsize=(6, 4))
    cnt = dict(zip(unique, counts))
    sns.barplot(x=["Missed (0)", "Made (1)"], y=[cnt.get(0, 0), cnt.get(1, 0)],
                palette=["skyblue", "salmon"])
    plt.title("Class Imbalance — Training Set")
    plt.ylabel("Count"); plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "class_imbalance.png"), dpi=300)
    plt.close()

    return results
