from __future__ import annotations
import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from train_quality_model import load_dataset

def analyze():
    print("Loading dataset...")
    X, y, paths = load_dataset("data", target_sr=16000)
    
    feature_names = [
        "Duration", "LogRMS", "ZCR", "ClipFrac", 
        "SNR", "SpeechRatio", "Centroid", "Bandwidth"
    ]
    
    # Load Model
    print("Loading model...")
    model_path = "artifacts/audio_quality_lr.joblib"
    if not os.path.exists(model_path):
        print("Model not found. Please run train_quality_model.py first.")
        return

    pipeline = joblib.load(model_path)
    # Pipeline steps: "scaler", "clf"
    # Access the logistic regression model
    clf = pipeline.named_steps["clf"]
    
    # 1. Feature Importance (Coefficients)
    coefs = clf.coef_[0]
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=feature_names, y=coefs, palette="viridis")
    plt.title("Logistic Regression Coefficients (Feature Importance)")
    plt.ylabel("Coefficient Value")
    plt.axhline(0, color='black', linewidth=1)
    plt.tight_layout()
    plt.savefig("artifacts/analysis_feature_importance.png")
    print("Saved -> artifacts/analysis_feature_importance.png")
    
    # 2. Feature Distributions (Box Plots)
    # Create DataFrame for easier plotting
    df = pd.DataFrame(X, columns=feature_names)
    df["Label"] = ["Valid" if label == 1 else "Invalid" for label in y]
    
    # We'll plot the top 4 most impactful features (by absolute coef value)
    top_indices = np.argsort(np.abs(coefs))[::-1][:4]
    top_features = [feature_names[i] for i in top_indices]
    
    plt.figure(figsize=(12, 8))
    for i, feat in enumerate(top_features):
        plt.subplot(2, 2, i+1)
        sns.boxplot(data=df, x="Label", y=feat, palette="Set2")
        plt.title(f"Distribution: {feat}")
    
    plt.tight_layout()
    plt.savefig("artifacts/analysis_feature_distributions.png")
    print("Saved -> artifacts/analysis_feature_distributions.png")

    print("\nanalysis complete. Check artifacts/ folder.")

if __name__ == "__main__":
    analyze()
