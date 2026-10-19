"""OWSM v4 encoder backbone with Smart Turn classification head.

The attention-pool + MLP head and the weighted BCE loss are adapted from Smart Turn
(https://github.com/pipecat-ai/smart-turn), BSD-2-Clause, (c) Daily.
"""
import os

import torch
from torch import nn
from torch.nn.functional import softmax

from backbone_config import MAX_SAMPLES, save_backbone_config


def _build_classification_head(hidden_size: int) -> tuple:
    pool_attention = nn.Sequential(
        nn.Linear(hidden_size, 256),
        nn.Tanh(),
        nn.Linear(256, 1),
    )
    classifier = nn.Sequential(
        nn.Linear(hidden_size, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(256, 64),
        nn.GELU(),
        nn.Linear(64, 1),
    )
    for module in list(pool_attention) + list(classifier):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.1)
            if module.bias is not None:
                module.bias.data.zero_()
    return pool_attention, classifier


def _pool_and_classify(
    hidden_states: torch.Tensor,
    pool_attention: nn.Module,
    classifier: nn.Module,
) -> torch.Tensor:
    attention_weights = softmax(pool_attention(hidden_states), dim=1)
    pooled = torch.sum(hidden_states * attention_weights, dim=1)
    return classifier(pooled)


class SmartTurnOWSMModel(nn.Module):
    """Encoder-only Smart Turn model using OWSM v4 E-Branchformer via ESPnet."""

    def __init__(self, repo_id: str, encoder_backbone: str, freeze_encoder: bool = False):
        super().__init__()
        from espnet2.bin.s2t_inference import Speech2Text

        self.encoder_backbone = encoder_backbone
        self.owsm_repo_id = repo_id
        self.input_type = "waveform"

        speech2text = Speech2Text.from_pretrained(repo_id)
        self.s2t_model = speech2text.s2t_model
        hidden_size = self.s2t_model.encoder.output_size()
        self.hidden_size = hidden_size

        self.pool_attention, self.classifier = _build_classification_head(hidden_size)

        if freeze_encoder:
            for param in self.s2t_model.parameters():
                param.requires_grad = False

    def extract_feats(self, speech: torch.Tensor, speech_lengths: torch.Tensor):
        with torch.no_grad():
            feats, feats_lengths = self.s2t_model._extract_feats(speech, speech_lengths)
        return feats, feats_lengths

    def encode_feats(self, feats: torch.Tensor, feats_lengths: torch.Tensor) -> torch.Tensor:
        s2t = self.s2t_model
        if s2t.normalize is not None:
            feats, feats_lengths = s2t.normalize(feats, feats_lengths)
        if s2t.preencoder is not None:
            feats, feats_lengths = s2t.preencoder(feats, feats_lengths)
        encoder_out, encoder_out_lens, _ = s2t.encoder(feats, feats_lengths)
        return encoder_out

    def encode(self, speech: torch.Tensor, speech_lengths: torch.Tensor) -> torch.Tensor:
        encoder_out, _ = self.s2t_model.encode(speech, speech_lengths)
        return encoder_out

    def forward(
        self,
        speech=None,
        speech_lengths=None,
        labels=None,
        **kwargs,
    ):
        if speech is None:
            raise ValueError("SmartTurnOWSMModel requires 'speech' input")
        if speech_lengths is None:
            speech_lengths = torch.full(
                (speech.shape[0],),
                speech.shape[1],
                dtype=torch.long,
                device=speech.device,
            )

        hidden_states = self.encode(speech, speech_lengths)
        logits = _pool_and_classify(hidden_states, self.pool_attention, self.classifier)

        if labels is not None:
            pos_weight = ((labels == 0).sum() / (labels == 1).sum()).clamp(min=0.1, max=10.0)
            loss_fct = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            labels = labels.float()
            loss = loss_fct(logits.view(-1), labels.view(-1))
            probs = torch.sigmoid(logits.detach())
            return {"loss": loss, "logits": probs}

        probs = torch.sigmoid(logits)
        return {"logits": probs}

    def save_pretrained(self, save_directory: str, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        torch.save(
            {
                "pool_attention": self.pool_attention.state_dict(),
                "classifier": self.classifier.state_dict(),
                "encoder_backbone": self.encoder_backbone,
                "owsm_repo_id": self.owsm_repo_id,
                "hidden_size": self.hidden_size,
            },
            os.path.join(save_directory, "smart_turn_head.pt"),
        )
        # Save fine-tuned ESPnet weights via torch.save (avoids safetensors non-contiguous melmat error).
        # decoder/ctc are never in the forward pass, so they stay at their pretrained values and
        # from_pretrained (strict=False) restores them from the OWSM download.
        s2t_state = {
            k: v.contiguous() if torch.is_tensor(v) else v
            for k, v in self.s2t_model.state_dict().items()
            if k.split(".")[0] not in ("decoder", "ctc")
        }
        torch.save(
            {"s2t_model": s2t_state},
            os.path.join(save_directory, "smart_turn_encoder.pt"),
        )
        save_backbone_config(save_directory, self.encoder_backbone)

    @classmethod
    def from_pretrained(cls, save_directory: str, **kwargs):
        head_path = os.path.join(save_directory, "smart_turn_head.pt")
        if not os.path.isfile(head_path):
            raise FileNotFoundError(f"Missing head weights: {head_path}")
        checkpoint = torch.load(head_path, map_location="cpu", weights_only=True)
        model = cls(
            repo_id=checkpoint["owsm_repo_id"],
            encoder_backbone=checkpoint["encoder_backbone"],
        )
        model.pool_attention.load_state_dict(checkpoint["pool_attention"])
        model.classifier.load_state_dict(checkpoint["classifier"])
        encoder_path = os.path.join(save_directory, "smart_turn_encoder.pt")
        if os.path.isfile(encoder_path):
            encoder_ckpt = torch.load(encoder_path, map_location="cpu", weights_only=True)
            model.s2t_model.load_state_dict(encoder_ckpt["s2t_model"], strict=False)
        return model


def load_owsm_model(encoder_backbone: str, repo_id: str) -> SmartTurnOWSMModel:
    return SmartTurnOWSMModel(repo_id=repo_id, encoder_backbone=encoder_backbone)


def smoke_test_forward(repo_id: str, encoder_backbone: str, device: str = "cpu"):
    model = load_owsm_model(encoder_backbone, repo_id).to(device).eval()
    speech = torch.randn(2, MAX_SAMPLES, device=device)
    speech_lengths = torch.tensor([MAX_SAMPLES, MAX_SAMPLES // 2], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(speech=speech, speech_lengths=speech_lengths)
    logits = out["logits"]
    assert logits.shape == (2, 1), f"Expected (2, 1), got {tuple(logits.shape)}"
    return {
        "repo_id": repo_id,
        "hidden_size": model.hidden_size,
        "logits_shape": tuple(logits.shape),
    }
