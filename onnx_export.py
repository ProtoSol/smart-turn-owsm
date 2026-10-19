"""ONNX export and INT8 quantization for OWSM Smart Turn models."""
import os

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)

from backbone_config import OWSM_FEATS_DIM, OWSM_FEATS_MAX_LEN
from owsm_backbone import SmartTurnOWSMModel, _pool_and_classify
from owsm_logger import log
from preprocessing import prepare_owsm_waveform
from smart_turn_datasets import load_noise_samples, maybe_add_noise


class OWSMFeatsONNXWrapper(torch.nn.Module):
    """Encoder + head only; the ESPnet STFT frontend stays in PyTorch."""

    def __init__(self, inner: SmartTurnOWSMModel):
        super().__init__()
        self.inner = inner

    def forward(self, feats, feats_lengths):
        hidden = self.inner.encode_feats(feats, feats_lengths)
        probs = torch.sigmoid(_pool_and_classify(hidden, self.inner.pool_attention, self.inner.classifier))
        return probs.reshape(probs.shape[0], 1)


class OWSMCalibrationDataReader(CalibrationDataReader):
    """Feeds frontend feats for a shuffled subset of training audio, noise-augmented like training."""

    def __init__(self, hf_dataset, max_samples, owsm_model: SmartTurnOWSMModel, noise_config=None):
        ds = hf_dataset.shuffle(seed=42)
        self.dataset = ds.select(range(min(max_samples, len(ds))))
        self.model = owsm_model.eval().cpu()
        self.noise_config = noise_config
        self.noise_samples = load_noise_samples(noise_config["noise_dir"]) if noise_config else []
        self.indices = iter(range(len(self.dataset)))
        log.info(f"Calibration set: {len(self.dataset)} samples")

    def get_next(self):
        idx = next(self.indices, None)
        if idx is None:
            return None
        wav, length = prepare_owsm_waveform(self.dataset[idx]["audio"]["array"])
        wav = maybe_add_noise(wav, self.noise_samples, self.noise_config)
        feats, feats_lengths = self.model.extract_feats(
            torch.from_numpy(wav).unsqueeze(0), torch.tensor([length], dtype=torch.long)
        )
        return {"feats": feats.numpy().astype(np.float32), "feats_lengths": feats_lengths.numpy().astype(np.int64)}


def export_to_onnx_fp32(model: SmartTurnOWSMModel, output_path, config):
    try:
        log.info("Exporting model to ONNX FP32...")
        export_model = OWSMFeatsONNXWrapper(model).eval().cpu()
        b1_feats = torch.randn(1, OWSM_FEATS_MAX_LEN, OWSM_FEATS_DIM)
        b2_feats = torch.randn(2, OWSM_FEATS_MAX_LEN, OWSM_FEATS_DIM)
        b1_lengths = torch.tensor([OWSM_FEATS_MAX_LEN], dtype=torch.long)
        b2_lengths = torch.tensor([OWSM_FEATS_MAX_LEN, OWSM_FEATS_MAX_LEN // 2], dtype=torch.long)

        with torch.no_grad():
            assert export_model(b1_feats, b1_lengths).shape == (1, 1)
            assert export_model(b2_feats, b2_lengths).shape == (2, 1)

        torch.onnx.export(
            model=export_model,
            args=(b2_feats, b2_lengths),
            f=output_path,
            export_params=True,
            opset_version=config["onnx_opset_version"],
            do_constant_folding=False,
            input_names=["feats", "feats_lengths"],
            output_names=["logits"],
            dynamic_axes={"feats": {0: "batch"}, "feats_lengths": {0: "batch"}, "logits": {0: "batch"}},
            verbose=False,
        )
        onnx.checker.check_model(onnx.load(output_path))
        outputs = ort.InferenceSession(output_path).run(
            None, {"feats": b1_feats.numpy(), "feats_lengths": b1_lengths.numpy()}
        )
        assert outputs[0].shape == (1, 1), f"Expected (1, 1), got {outputs[0].shape}"
        log.info(f"FP32 ONNX model saved to {output_path}")
        return output_path
    except Exception:
        log.exception("Failed to export to ONNX")
        return None


def quantize_onnx_model(
    onnx_fp32_path,
    training_dataset,
    exports_path,
    calibration_dataset_size,
    owsm_model: SmartTurnOWSMModel,
    noise_config=None,
):
    log.info("Invoking quant_pre_process...")
    pre_path = os.path.join(exports_path, "model_pre.onnx")
    quant_pre_process(onnx_fp32_path, pre_path, skip_optimization=False, skip_symbolic_shape=True, verbose=1)

    output_path = os.path.join(exports_path, f"model_int8_static_calib{calibration_dataset_size}.onnx")
    quantize_static(
        model_input=pre_path,
        model_output=output_path,
        calibration_data_reader=OWSMCalibrationDataReader(
            training_dataset, calibration_dataset_size, owsm_model, noise_config
        ),
        quant_format=QuantFormat.QDQ,
        calibrate_method=CalibrationMethod.MinMax,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QInt8,
    )
    log.info(f"INT8 ONNX model saved to {output_path}")
    return output_path
