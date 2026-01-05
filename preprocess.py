import torch
import torchaudio
import soundfile as sf
import numpy as np

def load_wav_mono(path: str, target_sr: int = 16000) -> tuple[torch.Tensor, int]:
    """
    Loads an audio file, converts to mono, resamples to target_sr.
    Returns: (waveform [1, T], sr)
    """
    # Use soundfile directly to avoid torchaudio backend issues on Windows
    wav_np, sr = sf.read(path)
    
    # Ensure float32
    if wav_np.dtype != np.float32:
        wav_np = wav_np.astype(np.float32)

    # Convert to torch [C, T]
    # sf.read returns [time] for mono or [time, channels] for multi
    if wav_np.ndim == 1:
        wav = torch.from_numpy(wav_np).unsqueeze(0) # [1, T]
    else:
        wav = torch.from_numpy(wav_np).transpose(0, 1) # [C, T]

    # Mono
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr

    # clamp to safe range
    wav = torch.clamp(wav, -1.0, 1.0)
    return wav, sr
