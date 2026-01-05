# train_quality_model.py
from __future__ import annotations
import os
from pathlib import Path
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import load_wav_mono
from features import extract_quality_features

def load_dataset(root: str, target_sr: int = 16000):
    root = Path(root)
    valid_dir = root / "valid"
    invalid_dir = root / "invalid"

    X, y, paths = [], [], []

    for label_dir, label in [(valid_dir, 1), (invalid_dir, 0)]:
        if not label_dir.exists():
            continue
        for p in label_dir.rglob("*.wav"):
            wav, sr = load_wav_mono(str(p), target_sr=target_sr)
            feat = extract_quality_features(wav, sr)
            X.append(feat)
            y.append(label)
            paths.append(str(p))

    if len(X) == 0:
        raise RuntimeError("No .wav files found in data/valid and data/invalid.")

    return np.vstack(X), np.array(y, dtype=np.int64), paths

def main():
    print("Loading dataset...")
    X, y, paths = load_dataset("data", target_sr=16000)
    
    unique, counts = np.unique(y, return_counts=True)
    print("\nDataset Distribution:")
    for val, count in zip(unique, counts):
        label = "VALID" if val == 1 else "INVALID"
        print(f"  {label}: {count}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))
    ])

    print("\nTraining model...")
    # model.fit(X_train, y_train) # Replaced with GridSearchCV

    from sklearn.model_selection import GridSearchCV

    # Define the pipeline (same as before)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))
    ])

    # Define hyperparameter grid for Regularization Strength 'C'
    # C is inverse of regularization strength; smaller values specify stronger regularization.
    param_grid = {
        'clf__C': [0.001, 0.01, 0.1, 1, 10, 100],
        'clf__penalty': ['l2'] # l2 is standard for standard LogisticRegression
    }

    # Grid Search with Cross-Validation
    grid_search = GridSearchCV(pipe, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)

    print(f"\nBest Params: {grid_search.best_params_}")
    print(f"Best CV Score: {grid_search.best_score_:.3f}")

    # Use the best model
    model = grid_search.best_estimator_

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)

    print("\n=== Audio Quality Model Results ===")
    print(f"Samples: {len(y)} | Train: {len(y_train)} | Test: {len(y_test)}")
    print(f"Accuracy: {acc:.3f}\n")
    print("Confusion Matrix (rows=true, cols=pred):")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["INVALID", "VALID"]))

    os.makedirs("artifacts", exist_ok=True)
    
    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Invalid", "Valid"], yticklabels=["Invalid", "Valid"])
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("artifacts/confusion_matrix.png")
    plt.close()
    print("Saved plot -> artifacts/confusion_matrix.png")

    # Plot ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("artifacts/roc_curve.png")
    plt.close()
    print("Saved plot -> artifacts/roc_curve.png")

    joblib.dump(model, "artifacts/audio_quality_lr.joblib")
    print("Saved model -> artifacts/audio_quality_lr.joblib")

if __name__ == "__main__":
    main()
