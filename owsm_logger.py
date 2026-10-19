"""Console logging for OWSM Smart Turn: logger, environment/model summaries, training progress."""
import logging
import time
from importlib import metadata

from torch import nn
from transformers import TrainerCallback

log = logging.getLogger("owsm_smart_turn")
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def log_environment():
    for pkg in ("torch", "transformers", "datasets", "espnet", "onnxruntime"):
        try:
            version = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            version = "not installed"
        log.info(f"{pkg}=={version}")


def log_model_structure(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Backbone {model.encoder_backbone} ({model.owsm_repo_id}), hidden size {model.hidden_size}")
    log.info(f"Parameters: {total:,} total, {trainable:,} trainable")
    for name in ("pool_attention", "classifier"):
        dims = [f"{m.in_features}->{m.out_features}" for m in getattr(model, name) if isinstance(m, nn.Linear)]
        log.info(f"{name}: {' | '.join(dims)}")


class ProgressLoggerCallback(TrainerCallback):
    """Logs step, ETA and every scalar the Trainer reports (loss, lr, eval metrics)."""

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = time.time()
        log.info(f"Training for {state.max_steps} steps ({args.num_train_epochs} epochs)")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or not state.global_step:
            return
        elapsed = time.time() - self.start
        eta_min = elapsed / state.global_step * (state.max_steps - state.global_step) / 60
        scalars = ", ".join(f"{k}={v:.4g}" for k, v in logs.items() if isinstance(v, (int, float)))
        log.info(f"step {state.global_step}/{state.max_steps} (ETA {eta_min:.1f} min) {scalars}")

    def on_train_end(self, args, state, control, **kwargs):
        log.info(f"Training finished in {(time.time() - self.start) / 60:.1f} min")
