# features.py
from __future__ import annotations
import numpy as np
import torch
import torchaudio

def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x) + 1e-12))

def _zcr(x: np.ndarray) -> float:
    # Zero crossing rate
    return float(np.mean(np.abs(np.diff(np.sign(x))) > 0))

def _clip_frac(x: np.ndarray, thr: float = 0.99) -> float:
    return float(np.mean(np.abs(x) >= thr))

def _snr_proxy(x: np.ndarray) -> float:
    """
    Simple SNR-like proxy:
    - frame energies
    - assume lower 20% frames ~ noise floor
    - higher 20% frames ~ speech peaks
    Returns dB-ish value.
    """
    frame_len = 320  # 20ms at 16k
    hop = 160        # 10ms
    if x.size < frame_len:
        return 0.0

    energies = []
    for i in range(0, x.size - frame_len + 1, hop):
        fr = x[i:i+frame_len]
        energies.append(np.mean(fr * fr) + 1e-12)

    e = np.array(energies)
    lo = np.mean(np.sort(e)[: max(1, int(0.2 * len(e)))])
    hi = np.mean(np.sort(e)[-max(1, int(0.2 * len(e))):])
    return float(10.0 * np.log10((hi + 1e-12) / (lo + 1e-12)))

def _speech_ratio_vad(x: np.ndarray, sr: int) -> float:
    """
    Very simple energy VAD ratio:
    % of frames above an adaptive energy threshold.
    """
    frame_len = int(0.02 * sr)  # 20 ms
    hop = int(0.01 * sr)        # 10 ms
    if x.size < frame_len:
        return 0.0

    energies = []
    for i in range(0, x.size - frame_len + 1, hop):
        fr = x[i:i+frame_len]
        energies.append(np.mean(fr * fr) + 1e-12)

    e = np.array(energies)
    thr = np.percentile(e, 60)  # adaptive threshold
    return float(np.mean(e > thr))

def _spectral_features(wav_t: torch.Tensor, sr: int) -> tuple[float, float]:
    """
    Spectral centroid + bandwidth using torchaudio spectrogram magnitude.
    """
    n_fft = 512
    hop = 160
    spec = torchaudio.transforms.Spectrogram(
        n_fft=n_fft, hop_length=hop, power=2.0
    )(wav_t)  # [1, F, T]

    S = spec.squeeze(0).numpy() + 1e-12  # [F, T]
    freqs = np.linspace(0, sr / 2.0, S.shape[0]).reshape(-1, 1)

    mag_sum = np.sum(S, axis=0, keepdims=True) + 1e-12
    centroid = np.sum(freqs * S, axis=0, keepdims=True) / mag_sum
    bandwidth = np.sqrt(np.sum(((freqs - centroid) ** 2) * S, axis=0, keepdims=True) / mag_sum)

    return float(np.mean(centroid)), float(np.mean(bandwidth))

def extract_quality_features(wav: torch.Tensor, sr: int) -> np.ndarray:
    """
    Returns a 1D feature vector for audio quality classification.
    Features are designed to catch silence/noise/too-short/too-quiet/clipping.
    """
    x = wav.squeeze(0).detach().cpu().numpy().astype(np.float32)

    duration = x.size / float(sr)
    rms = _rms(x)
    zcr = _zcr(x)
    clip = _clip_frac(x)
    snr = _snr_proxy(x)
    speech_ratio = _speech_ratio_vad(x, sr)
    centroid, bandwidth = _spectral_features(wav, sr)

    # log scale helps stability
    feat = np.array([
        duration,
        np.log(rms + 1e-12),
        zcr,
        clip,
        snr,
        speech_ratio,
        centroid,
        bandwidth
    ], dtype=np.float32)

    return feat
