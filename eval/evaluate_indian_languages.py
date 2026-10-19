#!/usr/bin/env python3
"""Per-language F1 for an OWSM Smart Turn ONNX model."""
import argparse
import json
import os
import sys
from collections import defaultdict

from sklearn.metrics import f1_score
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backbone_config import load_backbone_config
from evaluate import default_model_dir, eval_config, load_test_datasets
from inference import build_session, predict_endpoint


def evaluate_by_language(onnx_path, model_dir, dataset, limit=None):
    session = build_session(onnx_path)
    by_lang = defaultdict(lambda: {"labels": [], "preds": []})
    n = len(dataset) if limit is None else min(limit, len(dataset))

    for i in tqdm(range(n), desc="Per-language eval"):
        sample = dataset[i]
        lang = str(sample.get("language", "unknown"))
        by_lang[lang]["labels"].append(1 if sample.get("endpoint_bool") else 0)
        by_lang[lang]["preds"].append(predict_endpoint(session, sample["audio"]["array"], model_dir)["prediction"])

    return {
        "onnx_path": onnx_path,
        "encoder_backbone": load_backbone_config(model_dir).get("encoder_backbone"),
        "by_language": {
            lang: {"f1": float(f1_score(d["labels"], d["preds"], zero_division=0)), "samples": len(d["labels"])}
            for lang, d in sorted(by_lang.items())
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-path", required=True)
    parser.add_argument("--model-dir", default=default_model_dir())
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default="indian_languages_eval.json")
    args = parser.parse_args()

    dataset = load_test_datasets(eval_config(args.model_dir))
    results = evaluate_by_language(args.onnx_path, args.model_dir, dataset, limit=args.limit)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["by_language"], indent=2))


if __name__ == "__main__":
    main()
