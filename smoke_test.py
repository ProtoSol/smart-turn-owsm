#!/usr/bin/env python3
"""Smoke tests for conda env, OWSM model load, and forward pass."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_imports():
    import torch
    import transformers
    import espnet
    print(f"torch={torch.__version__} cuda={torch.cuda.is_available()}")
    print(f"transformers={transformers.__version__}")
    print(f"espnet={espnet.__version__}")
    return True


def test_preprocessing():
    import numpy as np
    from backbone_config import MAX_SAMPLES
    from preprocessing import prepare_owsm_waveform

    wav, length = prepare_owsm_waveform(np.ones(16000))
    assert wav.shape == (MAX_SAMPLES,) and wav[-1] == 1 and wav[0] == 0
    assert length == MAX_SAMPLES, "short clips are left-padded; length must cover the padding"
    print("preprocessing ok")


def test_owsm_forward(backbone: str, device: str = "cpu", download_only: bool = False):
    from backbone_config import OWSM_MODEL_IDS
    from owsm_backbone import smoke_test_forward

    repo_id = OWSM_MODEL_IDS[backbone]

    if download_only:
        from espnet2.bin.s2t_inference import Speech2Text
        Speech2Text.from_pretrained(repo_id)
        print(f"Downloaded {repo_id}")
        return True

    result = smoke_test_forward(repo_id, backbone, device=device)
    print(f"Forward OK: {result}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="owsm_v4_base", choices=["owsm_v4_base", "owsm_v4_small"])
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    test_preprocessing()
    test_imports()
    test_owsm_forward(args.backbone, device=args.device, download_only=args.download_only)
    print("All smoke tests passed.")


if __name__ == "__main__":
    main()
