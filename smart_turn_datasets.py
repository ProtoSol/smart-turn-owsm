"""Dataset loading, background-noise augmentation and the on-demand training dataset.

Adapted from Smart Turn (https://github.com/pipecat-ai/smart-turn), BSD-2-Clause, (c) Daily.
"""
import glob
import os
import random
from typing import List

import librosa
import numpy as np
import torch
from datasets import Audio, load_dataset, load_from_disk
from torch.utils.data import Dataset

from backbone_config import SAMPLE_RATE
from owsm_logger import log
from preprocessing import prepare_owsm_waveform

_NOISE_SAMPLES_CACHE = None


def load_dataset_at(path: str):
    """Load a Smart Turn dataset from a saved HF dataset, parquet, jsonl or the Hub."""
    cache_dir = os.environ.get("HF_DATASETS_CACHE")
    try:
        ds = load_from_disk(path)
        return ds["train"] if hasattr(ds, "keys") else ds
    except Exception:
        pass

    for pattern in (os.path.join(path, "data", "*.parquet"), os.path.join(path, "*.parquet")):
        if glob.glob(pattern):
            ds = load_dataset("parquet", data_files={"train": pattern}, cache_dir=cache_dir)["train"]
            break
    else:
        jsonl = os.path.join(path, "*.jsonl")
        if glob.glob(jsonl):
            ds = load_dataset("json", data_files={"train": jsonl}, cache_dir=cache_dir)["train"]
        else:
            try:
                ds = load_dataset(path, cache_dir=cache_dir)["train"]
            except Exception as e:
                raise FileNotFoundError(f"Could not load dataset at {path}: {e}")

    if "audio" not in ds.column_names:
        for c in ("audio_filepath", "audio_path", "path", "file", "file_path"):
            if c in ds.column_names:
                ds = ds.rename_column(c, "audio")
                break
    if "audio" in ds.column_names and not isinstance(ds.features["audio"], Audio):
        ds = ds.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
    # Uniform column types so the train/test splits can be concatenated.
    for col, cast in (("endpoint_bool", bool), ("midfiller", bool), ("endfiller", bool), ("language", str), ("id", str)):
        if col in ds.column_names and ds.features[col].dtype != ("bool" if cast is bool else "string"):
            fallback = False if cast is bool else "none"
            ds = ds.map(lambda x, c=col, f=cast, d=fallback: {c: f(x[c]) if x[c] is not None else d})
    return ds


def load_noise_samples(noise_dir: str) -> List[np.ndarray]:
    """Load (and cache) every noise clip in noise_dir at 16 kHz mono."""
    global _NOISE_SAMPLES_CACHE
    if _NOISE_SAMPLES_CACHE is not None:
        return _NOISE_SAMPLES_CACHE

    files = [f for ext in ("*.mp3", "*.wav", "*.flac", "*.ogg") for f in glob.glob(os.path.join(noise_dir, ext))]
    if not files:
        log.warning(f"No noise files in {noise_dir}; noise augmentation disabled")
        return []

    samples = []
    for f in files:
        try:
            samples.append(librosa.load(f, sr=SAMPLE_RATE, mono=True)[0])
        except Exception as e:
            log.warning(f"Failed to load noise file {f}: {e}")
    log.info(f"Loaded {len(samples)} noise samples from {noise_dir}")
    _NOISE_SAMPLES_CACHE = samples
    return samples


def add_background_noise(audio: np.ndarray, noise_samples: List[np.ndarray], snr_db: float) -> np.ndarray:
    """Mix a random noise clip into audio at snr_db, peak-normalising if it clips."""
    if not noise_samples:
        return audio
    noise = random.choice(noise_samples)
    if len(noise) < len(audio):
        noise = np.tile(noise, int(np.ceil(len(audio) / len(noise))))
    start = random.randint(0, len(noise) - len(audio))
    noise = noise[start:start + len(audio)]

    noise_power = np.mean(noise ** 2)
    if noise_power > 0:
        noise = noise * np.sqrt(np.mean(audio ** 2) / (10 ** (snr_db / 10)) / noise_power)
    noisy = audio + noise
    peak = np.max(np.abs(noisy))
    if peak > 1.0:
        noisy = noisy / peak
    return noisy.astype(np.float32)


def should_skip_augmentation(dataset_path: str, skip_list: list) -> bool:
    return any(skip in dataset_path or dataset_path in skip for skip in skip_list)


def maybe_add_noise(audio: np.ndarray, noise_samples: List[np.ndarray], noise_config) -> np.ndarray:
    if noise_samples and random.random() < noise_config["augmentation_probability"]:
        return add_background_noise(audio, noise_samples, random.uniform(*noise_config["snr_db_range"]))
    return audio


class OnDemandSmartTurnDataset(Dataset):
    """Wraps an HF dataset; crops/pads to 8 s and applies noise augmentation per item."""

    def __init__(self, hf_dataset, noise_config=None):
        self.dataset = hf_dataset
        self.noise_config = noise_config
        self.noise_samples = load_noise_samples(noise_config["noise_dir"]) if noise_config else []

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        wav, length = prepare_owsm_waveform(sample["audio"]["array"])
        wav = maybe_add_noise(wav, self.noise_samples, self.noise_config)
        return {
            "speech": torch.from_numpy(wav),
            "speech_lengths": torch.tensor(length, dtype=torch.long),
            "labels": torch.tensor(1 if sample.get("endpoint_bool") else 0, dtype=torch.long),
        }
