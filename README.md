# Smart Turn — OWSM

Clip-level **end-of-turn (EOT) detection** using the [Smart Turn](https://github.com/pipecat-ai/smart-turn)
classification head on top of the [OWSM v4](https://huggingface.co/espnet/owsm_v4_base_102M)
speech encoder, fine-tuned for **Indian languages + English**.

One score per ~8 s audio window (not frame-based):

```text
audio (≤8s) → OWSM v4 E-Branchformer encoder → attention pool → MLP → P(complete)
```

The Smart Turn head architecture is kept, but the encoder is OWSM v4 base (102M), a
multilingual encoder pre-trained on 320k hours. That backbone is what lets a single model
handle Telugu, Tamil, Kannada, Malayalam and Gujarati, which stock Smart Turn handles poorly.

## Results

Model: **OWSM Smart Turn ver2** (Indian + English).

| Test set         | Samples | Weighted F1 |
| ---------------- | ------: | ----------: |
| Indian + English |  18,278 |   **0.914** |
| Indian only      |  10,458 |   **0.909** |

Versus the stock (un-finetuned) **Smart Turn v3.2** on the Indian-only test set:

| Model                    | Weighted F1 |
| ------------------------ | ----------: |
| Smart Turn v3.2 (base)   |       0.712 |
| **OWSM Smart Turn ver2** |   **0.909** |

Full per-language breakdown in [`docs/RESULTS.md`](docs/RESULTS.md).

## Model weights

The trained weights are **not distributed** with this repository; only
`model/backbone_config.json` is included. The inference and evaluation commands below
expect a checkpoint laid out like this (as produced by `train_owsm.py` under
`outputs/<run>/final_model/`):

| File                                       | Purpose                         |
| ------------------------------------------ | ------------------------------- |
| `smart_turn_encoder.pt`                    | OWSM v4 encoder weights         |
| `smart_turn_head.pt`                       | attention pool + classifier     |
| `backbone_config.json`                     | backbone / preprocessing config |
| `exports/model_fp32.onnx`                  | FP32 ONNX                       |
| `exports/model_int8_static_calib1024.onnx` | INT8 static-quantised ONNX      |

## Setup

```bash
conda env create -f environment.yml
conda activate smart-turn-owsm
# or: pip install -r requirements.txt
python smoke_test.py --download-only --backbone owsm_v4_base
python smoke_test.py --backbone owsm_v4_base
```

## Inference (ONNX)

```python
from inference import build_session, predict_endpoint
import soundfile as sf

model_dir = "model"
session = build_session(f"{model_dir}/exports/model_int8_static_calib1024.onnx")
audio, sr = sf.read("utterance.wav")   # resample to 16 kHz mono if needed
print(predict_endpoint(session, audio, model_dir))
```

## Training

Point the trainer at your data root (upstream Smart Turn v3.2 datasets + the regional
datasets built in [`data_generation/`](data_generation/README.md)):

```bash
export SMART_TURN_DATA_ROOT=/path/to/data_root
export WANDB_API_KEY=...               # optional

python train_owsm.py --encoder-backbone owsm_v4_base --model-name owsm_tt_ver2 --run-number 01
```

Outputs (checkpoints, ONNX exports) are written under `outputs/`. See
`data_generation/README.md` for how the regional training data was generated.

## Evaluation

```bash
python eval/evaluate.py --model-dir model
python eval/evaluate_indian_languages.py \
    --onnx-path model/exports/model_int8_static_calib1024.onnx --model-dir model
```

## Layout

| Path                               | Purpose                                                 |
| ---------------------------------- | ------------------------------------------------------- |
| `owsm_backbone.py`                 | OWSM encoder + Smart Turn head                          |
| `smart_turn_datasets.py`           | Dataset loading + noise augmentation                    |
| `train_owsm.py`                    | Training entrypoint (ONNX export + INT8 quant included) |
| `inference.py`                     | ONNX / PyTorch inference                                |
| `owsm_logger.py`                   | Console logging + training progress                     |
| `onnx_export.py`, `export_onnx.py` | ONNX export / quantisation                              |
| `eval/`                            | Accuracy, per-language and latency evaluation           |
| `data_generation/`                 | Methodology for the regional-language data              |
| `docs/`                            | Results and raw evaluation JSON                         |
| `model/`                           | Model config (weights not distributed)                  |

## License and attribution

This project builds directly on two upstream works — **please cite both**:

- **Smart Turn** — the EOT head design, 8 s window, complete/incomplete labels and ONNX
  workflow. [pipecat-ai/smart-turn](https://github.com/pipecat-ai/smart-turn), BSD-2-Clause,
  © Daily. Portions of `smart_turn_datasets.py` and the classification head in
  `owsm_backbone.py` are adapted from it (see [`NOTICE`](NOTICE)).
- **OWSM v4** — the speech encoder. [espnet/owsm_v4_base_102M](https://huggingface.co/espnet/owsm_v4_base_102M)
  via [ESPnet](https://github.com/espnet/espnet). ESPnet code is Apache-2.0; the OWSM model
  weights are **CC-BY-4.0**, so any fine-tuned checkpoint you share needs attribution.

Citation metadata is in [`CITATION.cff`](CITATION.cff). My own code is released under
BSD-2-Clause (see [`LICENSE`](LICENSE)).
