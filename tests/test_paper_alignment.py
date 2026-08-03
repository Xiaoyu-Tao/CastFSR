from datetime import datetime, timedelta

import numpy as np

from recipe.time_series_forecast.model_server import PREDICTOR_NAMES, PredictRequest, _future_timestamps
from recipe.time_series_forecast.prompts import (
    DEFAULT_ALLOWED_PREDICT_MODELS,
    build_timeseries_system_prompt,
)
from recipe.time_series_forecast.teacher_prompts_v3 import build_teacher_system_prompt_v3


EXPECTED = ("arima", "dlinear", "patchtst", "itransformer", "chronos2")


def test_predictor_pool_matches_paper():
    assert tuple(PREDICTOR_NAMES) == EXPECTED
    assert tuple(DEFAULT_ALLOWED_PREDICT_MODELS) == EXPECTED


def test_prompts_follow_fast_slow_reflect_stage_contract():
    prompts = (build_timeseries_system_prompt(), build_teacher_system_prompt_v3())
    for prompt in prompts:
        assert "Stage 1a" in prompt
        assert "Stage 1b" in prompt
        assert "Stage 2" in prompt and "Slow" in prompt
        assert "Stage 3" in prompt and "Reflect" in prompt
        assert "chronos2" in prompt.lower()


def test_forecast_timestamp_contract():
    start = datetime(2020, 1, 1)
    timestamps = [(start + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S") for i in range(96)]
    request = PredictRequest(
        timestamps=timestamps,
        values=np.linspace(0.0, 1.0, 96).tolist(),
        prediction_length=24,
        model_name="arima",
    )
    future = _future_timestamps(request)
    assert len(future) == 24
    assert future[0] == "2020-01-05 00:00:00"
