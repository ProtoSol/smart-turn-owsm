#!/usr/bin/env python3
"""Export a trained OWSM Smart Turn model to ONNX (FP32 + optional INT8)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backbone_config import load_backbone_config
from onnx_export import export_to_onnx_fp32, quantize_onnx_model
from owsm_backbone import SmartTurnOWSMModel
from owsm_logger import log
from train_owsm import build_config, noise_config_from, prepare_datasets_ondemand


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True, help="Path to final_model directory")
    parser.add_argument("--skip-int8", action="store_true")
    parser.add_argument("--calibration-samples", type=int, default=1024)
    args = parser.parse_args()

    backbone_cfg = load_backbone_config(args.model_path)
    config = build_config(backbone_cfg["encoder_backbone"], model_name=backbone_cfg.get("model_name"))

    export_dir = os.path.join(args.model_path, "exports")
    os.makedirs(export_dir, exist_ok=True)
    fp32_path = os.path.join(export_dir, "model_fp32.onnx")

    log.info(f"Loading model from {args.model_path}")
    model = SmartTurnOWSMModel.from_pretrained(args.model_path).eval().cpu()
    export_to_onnx_fp32(model, fp32_path, config)

    if not args.skip_int8:
        raw = prepare_datasets_ondemand(config)["raw_datasets"]
        quantize_onnx_model(
            fp32_path,
            raw["calibration"] or raw["training"],
            export_dir,
            args.calibration_samples,
            owsm_model=model,
            noise_config=noise_config_from(config),
        )


if __name__ == "__main__":
    main()
