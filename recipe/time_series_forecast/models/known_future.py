"""Workflow-compatible forecasting models with native future-covariate inputs."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


class KnownFutureITransformer(nn.Module):
    """iTransformer extended with tokens for the known future covariate path."""

    def __init__(self, official_model: nn.Module, future_embedding: nn.Module, target_index: int):
        super().__init__()
        self.base = official_model
        self.future_embedding = future_embedding
        self.target_index = target_index

    def forward(self, history: torch.Tensor, future_exogenous: torch.Tensor) -> torch.Tensor:
        means = history.mean(1, keepdim=True).detach()
        centered = history - means
        stdev = torch.sqrt(torch.var(centered, dim=1, keepdim=True, unbiased=False) + 1e-5)
        normalized = centered / stdev
        exogenous_count = future_exogenous.shape[-1]
        future_normalized = (
            future_exogenous - means[:, :, :exogenous_count]
        ) / stdev[:, :, :exogenous_count]
        historical_tokens = self.base.enc_embedding(normalized, None)
        future_tokens = self.future_embedding(future_normalized, None)
        encoded, _ = self.base.encoder(torch.cat([historical_tokens, future_tokens], dim=1))
        projected = self.base.projection(encoded).permute(0, 2, 1)
        target = projected[:, :, self.target_index : self.target_index + 1]
        return target * stdev[:, :, self.target_index : self.target_index + 1] + means[
            :, :, self.target_index : self.target_index + 1
        ]


class KnownFuturePatchTST(nn.Module):
    """PatchTST target backbone with a learned future-covariate correction branch."""

    def __init__(self, config: dict):
        super().__init__()
        from recipe.time_series_forecast.models.patchtst.model import (
            Encoder,
            EncoderLayer,
            create_patchtst_model,
        )

        self.target_index = int(config["target_index"])
        self.exogenous_count = int(config["future_channels"])
        self.pred_len = int(config["pred_len"])
        d_model = int(config["d_model"])
        n_heads = int(config["n_heads"])
        dropout = float(config["dropout"])
        backbone_config = {
            "seq_len": int(config["seq_len"]),
            "pred_len": self.pred_len,
            "enc_in": 1,
            "d_model": d_model,
            "n_heads": n_heads,
            "e_layers": int(config["e_layers"]),
            "d_ff": int(config["d_ff"]),
            "dropout": dropout,
            "patch_len": int(config["patch_len"]),
            "stride": int(config["patch_stride"]),
        }
        self.backbone = create_patchtst_model(backbone_config)
        self.future_projection = nn.Linear(self.exogenous_count, d_model)
        self.history_projection = nn.Linear(self.exogenous_count * 3 + 2, d_model)
        self.position = nn.Parameter(torch.zeros(1, self.pred_len, d_model))
        self.future_encoder = Encoder(
            [
                EncoderLayer(d_model, n_heads, int(config["d_ff"]), dropout)
                for _ in range(int(config.get("fusion_layers", 1)))
            ],
            norm_layer=nn.LayerNorm(d_model),
        )
        self.correction_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, history: torch.Tensor, future_exogenous: torch.Tensor) -> torch.Tensor:
        target = history[:, :, self.target_index : self.target_index + 1]
        baseline = self.backbone(target)
        historical_exogenous = history[:, :, : self.exogenous_count]
        exogenous_mean = historical_exogenous.mean(1, keepdim=True).detach()
        exogenous_std = historical_exogenous.std(1, keepdim=True, unbiased=False).clamp_min(1e-3)
        history_normalized = (historical_exogenous - exogenous_mean) / exogenous_std
        future_normalized = (future_exogenous - exogenous_mean) / exogenous_std
        target_mean = target.mean(1, keepdim=True).detach()
        target_std = target.std(1, keepdim=True, unbiased=False).clamp_min(1e-3)
        target_last = ((target[:, -1:] - target_mean) / target_std).squeeze(1)
        target_trend = ((target[:, -1:] - target[:, :1]) / target_std).squeeze(1)
        summary = torch.cat(
            [
                history_normalized[:, -1],
                history_normalized.mean(1),
                history_normalized[:, -1] - history_normalized[:, 0],
                target_last,
                target_trend,
            ],
            dim=-1,
        )
        tokens = self.future_projection(future_normalized)
        tokens = tokens + self.history_projection(summary).unsqueeze(1) + self.position
        correction = self.correction_head(self.future_encoder(tokens)) * target_std
        return baseline + correction


def _official_config(config: dict) -> SimpleNamespace:
    return SimpleNamespace(
        task_name="long_term_forecast",
        features="MS",
        seq_len=int(config["seq_len"]),
        pred_len=int(config["pred_len"]),
        use_norm=True,
        patch_len=int(config.get("patch_len", 12)),
        enc_in=int(config["history_channels"]),
        d_model=int(config["d_model"]),
        n_heads=int(config["n_heads"]),
        e_layers=int(config["e_layers"]),
        d_ff=int(config["d_ff"]),
        dropout=float(config["dropout"]),
        factor=3,
        activation="gelu",
        embed="timeF",
        freq=str(config.get("freq", "h")),
    )


def create_known_future_model(config: dict) -> nn.Module:
    """Create the exact architecture used by training and workflow inference."""
    family = str(config["model_family"]).lower()
    if family == "patchtst":
        return KnownFuturePatchTST(config)
    if family != "itransformer":
        raise ValueError(f"Unsupported known-future model family: {family}")

    configured_root = config.get("tsl_library_path") or os.environ.get("TSL_LIBRARY_PATH")
    if not configured_root:
        raise RuntimeError(
            "Set TSL_LIBRARY_PATH or tsl_library_path in the model config."
        )
    tsl_root = Path(configured_root).expanduser().resolve()
    root_text = str(tsl_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    from layers.Embed import DataEmbedding_inverted

    official_config = _official_config(config)
    official_model = importlib.import_module("models.iTransformer").Model(official_config)
    future_embedding = DataEmbedding_inverted(
        int(config["pred_len"]),
        int(config["d_model"]),
        official_config.embed,
        official_config.freq,
        float(config["dropout"]),
    )
    return KnownFutureITransformer(
        official_model,
        future_embedding,
        int(config["target_index"]),
    )
