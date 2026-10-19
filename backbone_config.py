"""Backbone registry and shared constants for Smart Turn OWSM."""
import json
import os
from typing import Any, Dict

OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

SAMPLE_RATE = 16000
AUDIO_SECONDS = 8
MAX_SAMPLES = SAMPLE_RATE * AUDIO_SECONDS  # 128000

OWSM_FEATS_MAX_LEN = 801  # log-mel frames for 8s @ 16kHz (OWSM v4 frontend)
OWSM_FEATS_DIM = 128

OWSM_MODEL_IDS = {
    "owsm_v4_small": "espnet/owsm_v4_small_370M",
    "owsm_v4_base": "espnet/owsm_v4_base_102M",
}

# Named Smart Turn OWSM product versions (same OWSM v4 base backbone, different training scope).
OWSM_MODEL_VERSIONS: Dict[str, Dict[str, Any]] = {
    "owsm_tt_ver1": {
        "model_name": "owsm_tt_ver1",
        "training_profile": "full_multilingual",
        "run_name_prefix": "owsm-tt-ver1",
        "description": "OWSM v4 base, all training languages (v3.2 + regional Indian)",
    },
    "owsm_tt_ver2": {
        "model_name": "owsm_tt_ver2",
        "training_profile": "indian_eng",
        "run_name_prefix": "owsm-tt-ver2",
        "description": "OWSM v4 base, Indian languages + English only",
    },
}

BACKBONE_HYPERPARAMS: Dict[str, Dict[str, Any]] = {
    "owsm_v4_base": {
        "owsm_repo_id": OWSM_MODEL_IDS["owsm_v4_base"],
        "train_batch_size": 96,
        "eval_batch_size": 32,
        "learning_rate": 2e-5,
        "run_name_prefix": "owsm-tt-ver1",
        "hidden_size": 384,
        "model_name": "owsm_tt_ver1",
        "training_profile": "full_multilingual",
    },
    "owsm_v4_small": {
        "owsm_repo_id": OWSM_MODEL_IDS["owsm_v4_small"],
        "train_batch_size": 32,
        "eval_batch_size": 16,
        "learning_rate": 1e-5,
        "run_name_prefix": "v3.2-owsm-small",
        "hidden_size": 768,
    },
}


def get_backbone_hyperparams(encoder_backbone: str) -> Dict[str, Any]:
    if encoder_backbone not in BACKBONE_HYPERPARAMS:
        raise ValueError(
            f"Unknown encoder_backbone '{encoder_backbone}'. "
            f"Choose from: {list(BACKBONE_HYPERPARAMS.keys())}"
        )
    return BACKBONE_HYPERPARAMS[encoder_backbone]


def get_model_version_config(model_name: str) -> Dict[str, Any]:
    if model_name not in OWSM_MODEL_VERSIONS:
        raise ValueError(
            f"Unknown model_name '{model_name}'. Choose from: {list(OWSM_MODEL_VERSIONS.keys())}"
        )
    return OWSM_MODEL_VERSIONS[model_name]


def save_backbone_config(save_dir: str, encoder_backbone: str, extra: Dict[str, Any] | None = None):
    os.makedirs(save_dir, exist_ok=True)
    hp = get_backbone_hyperparams(encoder_backbone)
    payload = {
        "encoder_backbone": encoder_backbone,
        "model_name": hp.get("model_name", encoder_backbone),
        "training_profile": hp.get("training_profile", "full_multilingual"),
        "input_type": "waveform",
        "sample_rate": SAMPLE_RATE,
        "audio_seconds": AUDIO_SECONDS,
        "max_samples": MAX_SAMPLES,
        "owsm_repo_id": hp["owsm_repo_id"],
        "onnx_input_type": "feats",
        "feats_dim": OWSM_FEATS_DIM,
        "feats_max_len": OWSM_FEATS_MAX_LEN,
    }
    if extra:
        payload.update(extra)
    path = os.path.join(save_dir, "backbone_config.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def load_backbone_config(model_dir: str) -> Dict[str, Any]:
    with open(os.path.join(model_dir, "backbone_config.json"), "r", encoding="utf-8") as f:
        return json.load(f)
