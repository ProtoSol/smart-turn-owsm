"""ONNX and PyTorch inference for OWSM Smart Turn models."""
import os
from functools import lru_cache
from typing import Any, Dict

import numpy as np
import onnxruntime as ort
import torch

from owsm_backbone import SmartTurnOWSMModel
from preprocessing import prepare_owsm_waveform


def build_session(onnx_path: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(onnx_path, sess_options=so, providers=providers)


@lru_cache(maxsize=2)
def _load_pytorch_model(model_dir: str) -> SmartTurnOWSMModel:
    return SmartTurnOWSMModel.from_pretrained(model_dir).eval()


def _result(probability: float) -> Dict[str, Any]:
    return {"prediction": int(probability > 0.5), "probability": probability}


def predict_endpoint(session: ort.InferenceSession, audio_array: np.ndarray, model_dir: str) -> Dict[str, Any]:
    """Score 16 kHz mono audio. The ONNX graph takes log-mel feats, so the ESPnet
    frontend runs in PyTorch from the checkpoint in model_dir."""
    speech, length = prepare_owsm_waveform(audio_array)
    with torch.no_grad():
        feats, feats_lengths = _load_pytorch_model(model_dir).extract_feats(
            torch.from_numpy(speech).unsqueeze(0),
            torch.tensor([length], dtype=torch.long),
        )
    outputs = session.run(None, {"feats": feats.numpy(), "feats_lengths": feats_lengths.numpy()})
    return _result(float(outputs[0][0][0]))


def predict_from_model_dir(
    model_dir: str,
    audio_array: np.ndarray,
    onnx_name: str = "model_fp32.onnx",
) -> Dict[str, Any]:
    session = build_session(os.path.join(model_dir, "exports", onnx_name))
    return predict_endpoint(session, audio_array, model_dir)


def predict_pytorch(model_dir: str, audio_array: np.ndarray) -> Dict[str, Any]:
    """Full PyTorch inference (no ONNX)."""
    speech, length = prepare_owsm_waveform(audio_array)
    with torch.no_grad():
        out = _load_pytorch_model(model_dir)(
            speech=torch.from_numpy(speech).unsqueeze(0),
            speech_lengths=torch.tensor([length], dtype=torch.long),
        )
    return _result(float(out["logits"][0, 0]))
