# predict_quality.py
from __future__ import annotations
import sys
import joblib
import numpy as np

from preprocess import load_wav_mono
from features import extract_quality_features

def main():
    if len(sys.argv) < 2:
        print("Usage: python predict_quality.py path/to/audio.wav")
        sys.exit(1)

    audio_path = sys.argv[1]
    model = joblib.load("artifacts/audio_quality_lr.joblib")

    wav, sr = load_wav_mono(audio_path, target_sr=16000)
    feat = extract_quality_features(wav, sr).reshape(1, -1)

    prob_valid = float(model.predict_proba(feat)[0, 1])
    pred = int(model.predict(feat)[0])

    label = "VALID" if pred == 1 else "INVALID"

    print("\n=== Audio Quality Prediction ===")
    print(f"File: {audio_path}")
    print(f"Prediction: {label}")
    print(f"Confidence(valid): {prob_valid:.2f}")

    # Simple feedback rules (optional but nice for app demo)
    duration = float(feat[0, 0])
    log_rms = float(feat[0, 1])
    clip = float(feat[0, 3])
    snr = float(feat[0, 4])

    print("\nSuggested feedback:")
    if duration < 0.4:
        print("- Recording too short. Try again and say the full word.")
    if log_rms < -5.5:
        print("- Too quiet. Speak closer to the microphone.")
    if clip > 0.02:
        print("- Audio is clipping. Move slightly away from the mic.")
    if snr < 6:
        print("- Too much noise. Try in a quieter place.")

if __name__ == "__main__":
    main()
