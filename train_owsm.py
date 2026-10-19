#!/usr/bin/env python3
"""Train Smart Turn with an OWSM v4 backbone."""
import argparse
import os
import sys

# Repo root = this package (standalone).
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_HF_CACHE = os.path.join(_PROJECT_ROOT, ".cache", "huggingface")
os.environ.setdefault("HF_HOME", _HF_CACHE)
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(_HF_CACHE, "datasets"))

# Dataset root: set SMART_TURN_DATA_ROOT or defaults to sibling/parent data layout.
_DATA_ROOT = os.environ.get(
    "SMART_TURN_DATA_ROOT",
    os.environ.get("DATA_ROOT", _PROJECT_ROOT),
)

import numpy as np  # noqa: E402
import wandb  # noqa: E402
from datasets import concatenate_datasets  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score  # noqa: E402
from torch.utils.data import ConcatDataset  # noqa: E402
from transformers import Trainer, TrainerCallback, TrainingArguments  # noqa: E402
from transformers.trainer_utils import IntervalStrategy  # noqa: E402

from backbone_config import (  # noqa: E402
    OUTPUTS_DIR,
    get_backbone_hyperparams,
    get_model_version_config,
    save_backbone_config,
)
from dataset_utils import INDIAN_ENG_LANGUAGE_CODES, maybe_filter_dataset  # noqa: E402
from onnx_export import export_to_onnx_fp32, quantize_onnx_model  # noqa: E402
from owsm_backbone import load_owsm_model  # noqa: E402
from owsm_logger import ProgressLoggerCallback, log, log_environment, log_model_structure  # noqa: E402
from preprocessing import collate_waveform_batch  # noqa: E402
from smart_turn_datasets import OnDemandSmartTurnDataset, load_dataset_at, should_skip_augmentation  # noqa: E402


def build_config(encoder_backbone: str, model_name: str | None = None) -> dict:
    hp = get_backbone_hyperparams(encoder_backbone)
    if model_name:
        version_cfg = get_model_version_config(model_name)
        hp = {**hp, **version_cfg}

    training_profile = hp.get("training_profile", "full_multilingual")
    language_filter = None
    if training_profile == "indian_eng":
        language_filter = sorted(INDIAN_ENG_LANGUAGE_CODES)

    return {
        "encoder_backbone": encoder_backbone,
        "owsm_repo_id": hp["owsm_repo_id"],
        "model_name": hp.get("model_name", encoder_backbone),
        "training_profile": training_profile,
        "language_filter": language_filter,
        "run_name_prefix": hp["run_name_prefix"],
        "datasets_training": [
            os.path.join(_DATA_ROOT, "smart-turn-data-v3.2-train"),
            os.path.join(_DATA_ROOT, "datasets/telugu-cleaned-train"),
            os.path.join(_DATA_ROOT, "datasets/telugu_perfect_balanced-train"),
            os.path.join(_DATA_ROOT, "datasets/telugu_false_endpoints-train"),
            os.path.join(_DATA_ROOT, "datasets/telugu_false_endpoints-test"),
            os.path.join(_DATA_ROOT, "datasets/tamil-batch-001-train"),
            os.path.join(_DATA_ROOT, "datasets/kannada-batch-0001-train"),
            os.path.join(_DATA_ROOT, "datasets/malayalam-batch-001-train"),
            os.path.join(_DATA_ROOT, "datasets/gujarati-batch-001-train"),
        ],
        "datasets_test": [
            os.path.join(_DATA_ROOT, "smart-turn-data-v3.2-test"),
            os.path.join(_DATA_ROOT, "datasets/telugu-cleaned-test"),
            os.path.join(_DATA_ROOT, "datasets/telugu_perfect_balanced-test"),
            os.path.join(_DATA_ROOT, "datasets/tamil-batch-001-test"),
            os.path.join(_DATA_ROOT, "datasets/kannada-batch-0001-test"),
            os.path.join(_DATA_ROOT, "datasets/malayalam-batch-001-test"),
            os.path.join(_DATA_ROOT, "datasets/gujarati-batch-001-test"),
        ],
        "datasets_skip_augmentation": [
            os.path.join(_DATA_ROOT, "smart-turn-data-v3.2-train"),
            os.path.join(_DATA_ROOT, "smart-turn-data-v3.2-test"),
        ],
        "noise_augmentation": {
            "enabled": True,
            "noise_dir": os.path.join(_DATA_ROOT, "background_noise"),
            "augmentation_probability": 0.6,
            "snr_db_range": [5, 25],
        },
        "learning_rate": hp["learning_rate"],
        "num_epochs": 4,
        "train_batch_size": hp["train_batch_size"],
        "eval_batch_size": hp["eval_batch_size"],
        "warmup_ratio": 0.2,
        "weight_decay": 0.01,
        "eval_steps": 500,
        "save_steps": 500,
        "logging_steps": 100,
        "onnx_opset_version": 18,
        "calibration_dataset_size": 1024,
    }


def noise_config_from(config):
    noise = config.get("noise_augmentation", {})
    return noise if noise.get("enabled", False) else None


def compute_metrics(eval_pred):
    probs, labels = eval_pred
    probs, labels = np.asarray(probs).reshape(-1), np.asarray(labels).reshape(-1)
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite model outputs during evaluation")
    preds = (probs > 0.5).astype(int)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
    }


class TestSetEvalCallback(TrainerCallback):
    """After each eval, score every held-out test set overall and per language (console + W&B)."""

    def __init__(self, trainer, test_datasets):
        self.trainer = trainer
        self.test_datasets = test_datasets

    def on_evaluate(self, args, state, control, **kwargs):
        for name, ds in self.test_datasets.items():
            out = self.trainer.predict(ds)
            probs, labels = out.predictions.reshape(-1), out.label_ids.reshape(-1)
            groups = {"all": np.ones(len(labels), dtype=bool)}
            if "language" in ds.dataset.column_names:
                langs = np.asarray(ds.dataset["language"])
                groups.update({str(lang): langs == lang for lang in np.unique(langs)})
            for group, mask in groups.items():
                metrics = compute_metrics((probs[mask], labels[mask]))
                wandb.log({f"exttest/{name}/{group}_{k}": v for k, v in metrics.items()}
                          | {"train/global_step": state.global_step})
                log.info(f"test {name} [{group}] n={mask.sum()} "
                         + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))


class SmartTurnTrainer(Trainer):
    """Use torch.save for OWSM checkpoints (HF safetensors fails on ESPnet melmat)."""

    def save_model(self, output_dir=None, _internal_call=False):
        if self.args.should_save:
            model = self.accelerator.unwrap_model(self.model)
            model.save_pretrained(output_dir if output_dir is not None else self.args.output_dir)


def _load_filtered(dataset_path, config):
    ds = load_dataset_at(dataset_path)
    if config.get("language_filter"):
        before = len(ds)
        ds = maybe_filter_dataset(ds, config["language_filter"], dataset_path)
        log.info(f"  Language filter {config['language_filter']}: {before:,} -> {len(ds):,} samples")
    return ds


def prepare_datasets_ondemand(config):
    log.info("Preparing datasets...")
    noise_config = noise_config_from(config)
    skip_list = config.get("datasets_skip_augmentation", [])

    train_parts, eval_parts, all_train_raw, calibration_raw = [], [], [], []
    for dataset_path in config["datasets_training"]:
        try:
            log.info(f"Loading dataset '{os.path.basename(dataset_path)}'...")
            full = _load_filtered(dataset_path, config)
            if len(full) == 0:
                log.warning(f"  Skipping {dataset_path}: no samples after language filter")
                continue
            split = full.train_test_split(test_size=0.1, seed=42)
            skip = should_skip_augmentation(dataset_path, skip_list)
            train_parts.append(OnDemandSmartTurnDataset(split["train"], None if skip else noise_config))
            eval_parts.append(OnDemandSmartTurnDataset(split["test"]))
            all_train_raw.append(split["train"])
            if not skip:
                calibration_raw.append(split["train"])
        except Exception as e:
            log.warning(f"Failed to load training dataset {dataset_path}: {e}")

    if not train_parts:
        raise ValueError("No training datasets loaded successfully")

    test_sets = {}
    for dataset_path in config["datasets_test"]:
        try:
            ds = _load_filtered(dataset_path, config)
            if len(ds):
                test_sets[os.path.basename(dataset_path)] = OnDemandSmartTurnDataset(ds)
        except Exception as e:
            log.warning(f"Failed to load test dataset {dataset_path}: {e}")

    return {
        "training": ConcatDataset(train_parts),
        "eval": ConcatDataset(eval_parts),
        "test": test_sets,
        "raw_datasets": {
            "training": concatenate_datasets(all_train_raw).shuffle(seed=42),
            "calibration": concatenate_datasets(calibration_raw).shuffle(seed=42) if calibration_raw else None,
        },
    }


def do_training_run(run_name_suffix: str, encoder_backbone: str, model_name: str | None = None):
    config = build_config(encoder_backbone, model_name=model_name)
    log_environment()

    run_name = config["run_name_prefix"] + "-" + run_name_suffix
    log.info(
        f"Starting training run: {run_name} "
        f"(backbone={encoder_backbone}, model={config['model_name']}, "
        f"profile={config['training_profile']})"
    )

    if not os.environ.get("WANDB_API_KEY"):
        log.warning("WANDB_API_KEY not set; W&B logging may fail")

    wandb_run = wandb.init(project="speech-endpointing", name=run_name, config=config)
    wandb_run.define_metric(name="exttest/*", step_metric="train/global_step")

    model = load_owsm_model(encoder_backbone, config["owsm_repo_id"])
    log_model_structure(model)

    datasets = prepare_datasets_ondemand(config)
    output_dir = os.path.join(OUTPUTS_DIR, run_name)

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=config["train_batch_size"],
        per_device_eval_batch_size=config["eval_batch_size"],
        num_train_epochs=config["num_epochs"],
        eval_strategy=IntervalStrategy.STEPS,
        gradient_accumulation_steps=1,
        eval_steps=config["eval_steps"],
        save_steps=config["save_steps"],
        logging_steps=config["logging_steps"],
        load_best_model_at_end=False,
        metric_for_best_model="f1",
        greater_is_better=True,
        learning_rate=config["learning_rate"],
        warmup_ratio=config["warmup_ratio"],
        weight_decay=config["weight_decay"],
        lr_scheduler_type="cosine",
        report_to=["wandb"],
        dataloader_num_workers=4,
        dataloader_prefetch_factor=2,
        dataloader_pin_memory=True,
        tf32=False,
        disable_tqdm=True,
        remove_unused_columns=False,
    )

    trainer = SmartTurnTrainer(
        model=model,
        args=training_args,
        train_dataset=datasets["training"],
        eval_dataset=datasets["eval"],
        compute_metrics=compute_metrics,
        data_collator=collate_waveform_batch,
        callbacks=[ProgressLoggerCallback()],
    )
    trainer.add_callback(TestSetEvalCallback(trainer, datasets["test"]))

    log.info("Starting training...")
    trainer.train()

    final_save_path = os.path.join(output_dir, "final_model")
    model.save_pretrained(final_save_path)
    save_backbone_config(
        final_save_path,
        encoder_backbone,
        extra={
            "model_name": config["model_name"],
            "training_profile": config["training_profile"],
            "language_filter": config.get("language_filter"),
        },
    )

    export_path = os.path.join(final_save_path, "exports")
    os.makedirs(export_path, exist_ok=True)
    onnx_fp32_path = os.path.join(export_path, "model_fp32.onnx")

    trainer.model.eval().cpu()
    export_to_onnx_fp32(trainer.model, onnx_fp32_path, config)

    wandb.finish()
    return onnx_fp32_path, config


def do_quantization_run(fp32_model_path: str, encoder_backbone: str, model_name: str | None = None):
    config = build_config(encoder_backbone, model_name=model_name)
    raw = prepare_datasets_ondemand(config)["raw_datasets"]
    # The pretrained model is enough here: calibration only needs the frontend, which training never updates.
    return quantize_onnx_model(
        onnx_fp32_path=fp32_model_path,
        training_dataset=raw["calibration"] or raw["training"],
        exports_path=os.path.dirname(fp32_model_path),
        calibration_dataset_size=config["calibration_dataset_size"],
        owsm_model=load_owsm_model(encoder_backbone, config["owsm_repo_id"]),
        noise_config=noise_config_from(config),
    )


def main():
    parser = argparse.ArgumentParser(description="Train Smart Turn with an OWSM v4 backbone")
    parser.add_argument("--run-number", default="01", help="Run suffix, e.g. 01")
    parser.add_argument(
        "--encoder-backbone",
        default="owsm_v4_base",
        choices=["owsm_v4_base", "owsm_v4_small"],
        help="Encoder backbone to fine-tune",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        choices=["owsm_tt_ver1", "owsm_tt_ver2"],
        help="Named OWSM product version (sets training profile and run prefix)",
    )
    parser.add_argument("--skip-quant", action="store_true", help="Skip INT8 quantization after training")
    args = parser.parse_args()

    fp32_path, config = do_training_run(args.run_number, args.encoder_backbone, model_name=args.model_name)
    if fp32_path and not args.skip_quant:
        do_quantization_run(fp32_path, args.encoder_backbone, model_name=args.model_name)


if __name__ == "__main__":
    main()
