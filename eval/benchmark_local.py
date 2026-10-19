#!/usr/bin/env python3
"""Local latency/accuracy benchmark for an OWSM Smart Turn ONNX model."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import default_model_dir, eval_config, evaluate_onnx, load_test_datasets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-path", required=True)
    parser.add_argument("--model-dir", default=default_model_dir(), help="final_model dir for backbone_config.json")
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--output-md", default=None)
    args = parser.parse_args()

    dataset = load_test_datasets(eval_config(args.model_dir))
    results = evaluate_onnx(args.onnx_path, args.model_dir, dataset, limit=args.limit)
    size_mb = os.path.getsize(args.onnx_path) / (1024 * 1024)

    text = "\n".join([
        "# Smart Turn Benchmark",
        "",
        f"- Model: `{args.onnx_path}`",
        f"- Backbone: {results['encoder_backbone']}",
        f"- Accuracy: {results['accuracy']:.4f}",
        f"- F1: {results['f1']:.4f}",
        f"- Mean latency: {results['latency_ms_mean']:.2f} ms/sample",
        f"- Size: {size_mb:.2f} MB",
        f"- Samples: {results['samples']}",
    ])
    print(text)

    if args.output_md:
        os.makedirs(os.path.dirname(args.output_md) or ".", exist_ok=True)
        with open(args.output_md, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
