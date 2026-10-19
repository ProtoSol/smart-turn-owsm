#!/usr/bin/env python3
"""Evaluate the released OWSM Smart Turn model (accuracy, F1, latency)."""
import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backbone_config import load_backbone_config
from dataset_utils import maybe_filter_dataset
from inference import build_session, predict_endpoint
from smart_turn_datasets import load_dataset_at


def default_model_dir():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")


def eval_config(model_dir):
    """Test-set config (paths + language filter) matching the model in model_dir."""
    from train_owsm import build_config

    bc = load_backbone_config(model_dir)
    config = build_config(bc["encoder_backbone"], model_name=bc.get("model_name"))
    if bc.get("language_filter"):
        config["language_filter"] = bc["language_filter"]
    return config


def load_test_datasets(config):
    from datasets import concatenate_datasets

    language_filter = config.get("language_filter")
    merged = []
    for path in config["datasets_test"]:
        try:
            ds = load_dataset_at(path)
            if language_filter:
                ds = maybe_filter_dataset(ds, language_filter, path)
                if len(ds) == 0:
                    continue
            merged.append(ds)
        except Exception as e:
            print(f"Skip {path}: {e}")
    if not merged:
        raise ValueError("No test samples loaded (check language_filter)")
    dataset = concatenate_datasets(merged).shuffle(seed=42)
    print(f"Merged test set: {len(dataset):,} samples")
    return dataset


def evaluate_onnx(onnx_path, model_dir, dataset, limit=None):
    session = build_session(onnx_path)
    labels, preds, latencies = [], [], []
    n = len(dataset) if limit is None else min(limit, len(dataset))

    for i in tqdm(range(n), desc=os.path.basename(onnx_path)):
        sample = dataset[i]
        t0 = time.perf_counter()
        result = predict_endpoint(session, sample["audio"]["array"], model_dir)
        latencies.append(time.perf_counter() - t0)
        labels.append(1 if sample.get("endpoint_bool") else 0)
        preds.append(result["prediction"])

    bc = load_backbone_config(model_dir)
    return {
        "onnx_path": onnx_path,
        "encoder_backbone": bc.get("encoder_backbone"),
        "model_name": bc.get("model_name"),
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "latency_ms_mean": float(np.mean(latencies) * 1000),
        "samples": int(n),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=default_model_dir())
    parser.add_argument("--onnx", default=None, help="Defaults to <model-dir>/exports/model_int8_static_calib1024.onnx")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default="eval_results.json")
    args = parser.parse_args()

    dataset = load_test_datasets(eval_config(args.model_dir))
    onnx_path = args.onnx or os.path.join(args.model_dir, "exports", "model_int8_static_calib1024.onnx")
    results = evaluate_onnx(onnx_path, args.model_dir, dataset, limit=args.limit)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(
        f"{results['model_name']}: F1={results['f1']:.4f} acc={results['accuracy']:.4f} "
        f"latency={results['latency_ms_mean']:.2f}ms ({results['samples']} samples)"
    )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
