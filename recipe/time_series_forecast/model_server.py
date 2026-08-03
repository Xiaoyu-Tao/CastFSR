#!/usr/bin/env python3
"""Unified predictor service for the CastFSR Fast stage.

The exposed pool matches the paper: ARIMA, DLinear, PatchTST, iTransformer,
and Chronos2. Supervised checkpoints are resolved from
``models/<model>/<DATASET>/{config.json,checkpoint.pth}``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from recipe.time_series_forecast.config_utils import get_default_lengths


PREDICTOR_NAMES = ("arima", "dlinear", "patchtst", "itransformer", "chronos2")
DEFAULT_LOOKBACK, DEFAULT_HORIZON = get_default_lengths()
MODELS_ROOT = Path(
    os.environ.get(
        "CASTFSR_MODELS_ROOT", Path(__file__).resolve().parent / "models"
    )
).expanduser().resolve()
_DEVICE = "cpu"
_CACHE: dict[tuple[str, str], torch.nn.Module] = {}
_CHRONOS_PIPELINE: Any = None


class PredictRequest(BaseModel):
    timestamps: list[str]
    values: list[float]
    series_id: str = "series_0"
    prediction_length: int = DEFAULT_HORIZON
    model_name: str = "patchtst"
    dataset_name: str | None = None
    historical_covariate_timestamps: list[str] = Field(default_factory=list)
    historical_covariates: dict[str, list[float]] = Field(default_factory=dict)
    future_exogenous_timestamps: list[str] = Field(default_factory=list)
    future_exogenous: dict[str, list[float]] = Field(default_factory=dict)


class PredictResponse(BaseModel):
    timestamps: list[str]
    values: list[float]
    model_used: str
    dataset_used: str | None = None
    status: str = "success"


class TSLForecastWrapper(torch.nn.Module):
    """Adapter for models from Time-Series-Library."""

    def __init__(self, model: torch.nn.Module, label_len: int, pred_len: int):
        super().__init__()
        self.model = model
        self.label_len = label_len
        self.pred_len = pred_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        x_mark = torch.zeros((batch, seq_len, 4), dtype=x.dtype, device=x.device)
        dec_len = self.label_len + self.pred_len
        x_dec = torch.zeros((batch, dec_len, channels), dtype=x.dtype, device=x.device)
        x_mark_dec = torch.zeros((batch, dec_len, 4), dtype=x.dtype, device=x.device)
        output = self.model(x, x_mark, x_dec, x_mark_dec)
        if isinstance(output, tuple):
            output = output[0]
        return output[:, -self.pred_len :, :]


def _dataset_key(dataset_name: str | None) -> str:
    return (dataset_name or "default").strip().upper()


def _artifact_dir(model_name: str, dataset_name: str | None) -> Path:
    return MODELS_ROOT / model_name / _dataset_key(dataset_name)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing model config: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _tsl_model(model_name: str, config: dict[str, Any]) -> torch.nn.Module:
    tsl_root = config.get("tsl_library_path") or os.environ.get("TSL_LIBRARY_PATH")
    if not tsl_root:
        raise RuntimeError("Set TSL_LIBRARY_PATH to the Time-Series-Library checkout.")
    root = str(Path(tsl_root).expanduser().resolve())
    if root not in sys.path:
        sys.path.insert(0, root)

    module_names = {
        "dlinear": "DLinear",
        "patchtst": "PatchTST",
        "itransformer": "iTransformer",
    }
    defaults: dict[str, Any] = {
        "task_name": "long_term_forecast",
        "seq_len": DEFAULT_LOOKBACK,
        "label_len": DEFAULT_LOOKBACK // 2,
        "pred_len": DEFAULT_HORIZON,
        "enc_in": 1,
        "dec_in": int(config.get("enc_in", 1)),
        "c_out": int(config.get("enc_in", 1)),
        "d_model": 128,
        "n_heads": 8,
        "e_layers": 2,
        "d_layers": 1,
        "d_ff": 256,
        "factor": 3,
        "dropout": 0.1,
        "activation": "gelu",
        "embed": "timeF",
        "freq": "h",
        "output_attention": False,
        "use_norm": True,
        "patch_len": 16,
        "moving_avg": 25,
        "individual": False,
    }
    defaults.update(config)
    args = SimpleNamespace(**defaults)
    base = importlib.import_module(f"models.{module_names[model_name]}").Model(args)
    return TSLForecastWrapper(base, args.label_len, args.pred_len)


def _build_model(model_name: str, config: dict[str, Any]) -> torch.nn.Module:
    return _tsl_model(model_name, config)


def _load_model(model_name: str, dataset_name: str | None) -> tuple[torch.nn.Module, dict[str, Any]]:
    key = (model_name, _dataset_key(dataset_name))
    artifact_dir = _artifact_dir(model_name, dataset_name)
    config = _load_json(artifact_dir / "config.json")
    if key not in _CACHE:
        checkpoint = artifact_dir / "checkpoint.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing model checkpoint: {checkpoint}")
        model = _build_model(model_name, config)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=True)
        model.to(_DEVICE).eval()
        _CACHE[key] = model
    return _CACHE[key], config


def _history_matrix(request: PredictRequest, seq_len: int) -> np.ndarray:
    columns = [np.asarray(request.values, dtype=np.float32)]
    for name in sorted(request.historical_covariates):
        values = np.asarray(request.historical_covariates[name], dtype=np.float32)
        if len(values) == len(columns[0]):
            columns.append(values)
    matrix = np.column_stack(columns)
    if len(matrix) < seq_len:
        raise ValueError(f"Need at least {seq_len} observations, received {len(matrix)}")
    return matrix[-seq_len:]


def _predict_arima(request: PredictRequest) -> np.ndarray:
    from statsmodels.tsa.arima.model import ARIMA

    values = np.asarray(request.values, dtype=np.float64)
    if len(values) < 8:
        raise ValueError("ARIMA requires at least eight observations")
    order = tuple(int(v) for v in os.environ.get("CASTFSR_ARIMA_ORDER", "2,1,2").split(","))
    result = ARIMA(values, order=order).fit()
    return np.asarray(result.forecast(request.prediction_length), dtype=np.float64)


def _load_chronos2() -> Any:
    global _CHRONOS_PIPELINE
    if _CHRONOS_PIPELINE is not None:
        return _CHRONOS_PIPELINE
    configured_path = os.environ.get("CHRONOS2_MODEL_PATH") or MODELS_ROOT / "chronos2"
    model_path = Path(configured_path).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Missing Chronos2 weights: {model_path}")
    try:
        from chronos import BaseChronosPipeline
    except ImportError as exc:
        raise RuntimeError("Install chronos-forecasting to use Chronos2.") from exc
    _CHRONOS_PIPELINE = BaseChronosPipeline.from_pretrained(
        str(model_path), device_map=_DEVICE
    )
    return _CHRONOS_PIPELINE


def _chronos_covariates(
    request: PredictRequest,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    columns = sorted(set(request.historical_covariates) & set(request.future_exogenous))
    if not columns:
        return [], np.empty((len(request.values), 0)), np.empty((request.prediction_length, 0))
    historical = np.column_stack(
        [np.asarray(request.historical_covariates[name], dtype=np.float64) for name in columns]
    )
    future = np.column_stack(
        [np.asarray(request.future_exogenous[name], dtype=np.float64) for name in columns]
    )
    if historical.shape != (len(request.values), len(columns)):
        raise ValueError("Chronos2 historical covariates must align with the target history")
    if future.shape != (request.prediction_length, len(columns)):
        raise ValueError("Chronos2 future covariates must cover the complete forecast horizon")
    if len(request.future_exogenous_timestamps) != request.prediction_length:
        raise ValueError("Chronos2 future covariate timestamps must cover the forecast horizon")
    if not np.isfinite(historical).all() or not np.isfinite(future).all():
        raise ValueError("Chronos2 covariates contain non-finite values")
    return columns, historical, future


def _predict_chronos2(request: PredictRequest) -> np.ndarray:
    pipeline = _load_chronos2()
    columns, historical, future = _chronos_covariates(request)
    if columns:
        if not hasattr(pipeline, "predict_df"):
            raise RuntimeError("The loaded Chronos2 pipeline lacks native covariate prediction")
        item_id = request.series_id or "series_0"
        context_data: dict[str, Any] = {
            "item_id": [item_id] * len(request.values),
            "timestamp": pd.to_datetime(request.timestamps, errors="raise"),
            "target": np.asarray(request.values, dtype=np.float64),
        }
        future_data: dict[str, Any] = {
            "item_id": [item_id] * request.prediction_length,
            "timestamp": pd.to_datetime(request.future_exogenous_timestamps, errors="raise"),
        }
        for index, name in enumerate(columns):
            context_data[name] = historical[:, index]
            future_data[name] = future[:, index]
        frame = pipeline.predict_df(
            pd.DataFrame(context_data),
            future_df=pd.DataFrame(future_data),
            id_column="item_id",
            timestamp_column="timestamp",
            target="target",
            prediction_length=request.prediction_length,
            quantile_levels=[0.5],
            batch_size=1,
            context_length=len(request.values),
            cross_learning=False,
            validate_inputs=True,
        )
        value_column = next(
            (name for name in ("0.5", "target_0.5", "predictions") if name in frame.columns),
            None,
        )
        if value_column is None:
            raise ValueError(f"Chronos2 output has no median column: {list(frame.columns)}")
        return np.asarray(frame[value_column], dtype=np.float64).reshape(-1)

    result = pipeline.predict_quantiles(
        np.asarray(request.values, dtype=np.float32)[None, :],
        prediction_length=request.prediction_length,
        quantile_levels=[0.5],
    )
    quantiles = result[0] if isinstance(result, tuple) else result
    if hasattr(quantiles, "detach"):
        quantiles = quantiles.detach().cpu().numpy()
    values = np.asarray(quantiles, dtype=np.float64)
    if values.ndim == 3:
        values = values[0, :, 0]
    return values.reshape(-1)


def _predict_neural(request: PredictRequest) -> np.ndarray:
    model, config = _load_model(request.model_name, request.dataset_name)
    seq_len = int(config.get("seq_len", DEFAULT_LOOKBACK))
    matrix = _history_matrix(request, seq_len)
    tensor = torch.from_numpy(matrix).unsqueeze(0).to(_DEVICE)
    with torch.no_grad():
        output = model(tensor).detach().cpu().numpy()[0]
    if output.ndim == 2:
        output = output[:, int(config.get("target_index", 0))]
    output = np.asarray(output, dtype=np.float64).reshape(-1)
    if len(output) < request.prediction_length:
        raise ValueError(
            f"Checkpoint produced {len(output)} values, expected {request.prediction_length}"
        )
    return output[: request.prediction_length]


def _future_timestamps(request: PredictRequest) -> list[str]:
    if request.future_exogenous_timestamps:
        future = request.future_exogenous_timestamps[: request.prediction_length]
        if len(future) == request.prediction_length:
            return future
    parsed = pd.to_datetime(request.timestamps)
    if len(parsed) < 2:
        raise ValueError("At least two timestamps are required to infer the frequency")
    delta = parsed[-1] - parsed[-2]
    return [
        (parsed[-1] + delta * step).strftime("%Y-%m-%d %H:%M:%S")
        for step in range(1, request.prediction_length + 1)
    ]


app = FastAPI(title="CastFSR Predictor Service", version="1.0")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "device": _DEVICE,
        "predictors": list(PREDICTOR_NAMES),
        "models_root": str(MODELS_ROOT),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    model_name = request.model_name.lower().strip()
    if model_name not in PREDICTOR_NAMES:
        raise HTTPException(status_code=400, detail=f"Unknown predictor: {model_name}")
    request.model_name = model_name
    try:
        if model_name == "arima":
            values = _predict_arima(request)
        elif model_name == "chronos2":
            values = _predict_chronos2(request)
        else:
            values = _predict_neural(request)
        if len(values) != request.prediction_length:
            raise ValueError(
                f"Predictor returned {len(values)} values, expected {request.prediction_length}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("Predictor returned non-finite values")
        return PredictResponse(
            timestamps=_future_timestamps(request),
            values=[float(value) for value in values],
            model_used=model_name,
            dataset_used=_dataset_key(request.dataset_name),
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def main() -> None:
    global _DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8996)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    requested = args.device.lower()
    if requested.startswith("cuda") and torch.cuda.is_available():
        _DEVICE = requested if ":" in requested else "cuda:0"
    else:
        _DEVICE = "cpu"
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
