# Results

All numbers are for the INT8 ONNX model
(`model/exports/model_int8_static_calib1024.onnx`, not distributed), evaluated on the held-out
regional-language test set with `eval/evaluate.py` / `eval/evaluate_indian_languages.py`.

## Test sets

| Scope            | Samples | Languages                             |
| ---------------- | ------: | ------------------------------------- |
| Indian + English |  18,278 | `eng` + 8 Indian languages            |
| Indian only      |  10,458 | 8 Indian languages (excludes English) |

## Overall

| Scope                     | Model                | Weighted F1 |
| ------------------------- | -------------------- | ----------: |
| Indian + English (18,278) | OWSM Smart Turn ver2 |   **0.914** |
| Indian only (10,458)      | OWSM Smart Turn ver2 |   **0.909** |

## vs base Smart Turn v3.2 (Indian-only test, 10,458 samples)

The stock, un-finetuned Smart Turn v3.2 model is the baseline. It was never trained on
these regional languages, so it sits close to chance on most of them.

| Language     |    Samples | Base Smart Turn v3.2 F1 | OWSM ver2 F1 |          Δ |
| ------------ | ---------: | ----------------------: | -----------: | ---------: |
| Telugu       |      1,800 |                   0.688 |    **0.967** |     +0.279 |
| Tamil        |      1,400 |                   0.621 |    **0.933** |     +0.312 |
| Kannada      |      1,400 |                   0.654 |    **0.926** |     +0.272 |
| Malayalam    |      1,400 |                   0.614 |    **0.903** |     +0.289 |
| Gujarati     |      1,400 |                   0.638 |    **0.955** |     +0.317 |
| Hindi        |      1,284 |               **0.915** |        0.890 |     −0.025 |
| Bengali      |      1,000 |               **0.854** |        0.809 |     −0.045 |
| Marathi      |        774 |               **0.854** |        0.796 |     −0.058 |
| **Weighted** | **10,458** |               **0.712** |    **0.909** | **+0.197** |

Base Smart Turn v3.2 overall on this set: accuracy 67.7%, precision 0.645, recall 0.796,
F1 0.712. OWSM ver2 gains **+0.197 weighted F1** overall, driven by large wins on the
South Indian languages; Hindi, Bengali and Marathi remain stronger on the base model
(they were already well covered by its English-heavy training data).

## Per-language F1 — Indian + English (18,278 samples)

| Language  | Samples | OWSM ver2 F1 |
| --------- | ------: | -----------: |
| English   |   7,820 |        0.920 |
| Telugu    |   1,800 |        0.967 |
| Tamil     |   1,400 |        0.933 |
| Kannada   |   1,400 |        0.926 |
| Malayalam |   1,400 |        0.903 |
| Gujarati  |   1,400 |        0.955 |
| Hindi     |   1,284 |        0.890 |
| Bengali   |   1,000 |        0.809 |
| Marathi   |     774 |        0.796 |

Raw per-language output: [`owsm_tt_ver2_indian_languages_eval.json`](owsm_tt_ver2_indian_languages_eval.json).

## Reproducing

```bash
export SMART_TURN_DATA_ROOT=/path/to/data_root     # v3.2 test split + regional datasets/
python eval/evaluate.py --model-dir model
python eval/evaluate_indian_languages.py \
    --onnx-path model/exports/model_int8_static_calib1024.onnx \
    --model-dir model --output indian_languages_eval.json
```
