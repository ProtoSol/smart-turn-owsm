"""Waveform preprocessing and batch collation for OWSM Smart Turn."""
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from backbone_config import MAX_SAMPLES


def prepare_owsm_waveform(audio_array: np.ndarray) -> Tuple[np.ndarray, int]:
    """Return left-padded float32 waveform and its length (always MAX_SAMPLES)."""
    audio = np.asarray(audio_array, dtype=np.float32)
    if len(audio) > MAX_SAMPLES:
        audio = audio[-MAX_SAMPLES:]
    elif len(audio) < MAX_SAMPLES:
        audio = np.pad(audio, (MAX_SAMPLES - len(audio), 0), mode="constant")
    # Padding is on the left, so the length must span the whole window: ESPnet keeps
    # speech[:, :length], and the model was trained on full 8 s windows.
    return audio, MAX_SAMPLES


def collate_waveform_batch(features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    return {
        "speech": torch.stack([f["speech"] for f in features]),
        "speech_lengths": torch.stack([f["speech_lengths"] for f in features]),
        "labels": torch.stack([f["labels"] for f in features]),
    }
