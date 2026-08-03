"""Prompt templates for high-quality teacher trajectory generation.

This module intentionally lives beside the legacy prompt implementation. It does
not change the prompts used by existing checkpoints or evaluation jobs.
"""

from __future__ import annotations

import copy
import statistics
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

from recipe.time_series_forecast.prompts import (
    EXTRACT_BASIC_STATISTICS_SCHEMA,
    EXTRACT_DATA_QUALITY_SCHEMA,
    EXTRACT_EVENT_SUMMARY_SCHEMA,
    EXTRACT_FORECAST_RESIDUALS_SCHEMA,
    EXTRACT_WITHIN_CHANNEL_DYNAMICS_SCHEMA,
    build_predict_timeseries_tool_schema,
    normalize_predict_model_policy,
)

PROMPT_VERSION = "teacher-agent-v2.0"
PROMPT_VERSION_MARKER = f"Prompt-Version: {PROMPT_VERSION}"


@dataclass(frozen=True)
class ForecastTaskContext:
    dataset_name: str
    lookback_window: int
    forecast_horizon: int
    observed_points: int
    frequency_seconds: int | None
    daily_period: int | None
    weekly_period: int | None
    first_timestamp: str | None
    last_timestamp: str | None

    @property
    def frequency_label(self) -> str:
        if self.frequency_seconds is None:
            return "unknown"
        if self.frequency_seconds % 3600 == 0:
            return f"{self.frequency_seconds // 3600} hour(s)"
        if self.frequency_seconds % 60 == 0:
            return f"{self.frequency_seconds // 60} minute(s)"
        return f"{self.frequency_seconds} second(s)"

    def render(self) -> str:
        return "\n".join(
            [
                f"- Dataset: {self.dataset_name or 'unknown'}",
                f"- Observed points: {self.observed_points}",
                f"- Lookback window: {self.lookback_window}",
                f"- Forecast horizon: {self.forecast_horizon}",
                f"- Sampling interval: {self.frequency_label}",
                f"- Daily period: {self.daily_period if self.daily_period is not None else 'unknown'} steps",
                f"- Weekly period: {self.weekly_period if self.weekly_period is not None else 'unknown'} steps",
                f"- Observed range: {self.first_timestamp or 'unknown'} to {self.last_timestamp or 'unknown'}",
            ]
        )


def _parse_timestamps(time_series_data: str) -> list[datetime]:
    timestamps: list[datetime] = []
    for raw_line in (time_series_data or "").splitlines():
        parts = raw_line.strip().rsplit(maxsplit=1)
        if len(parts) != 2:
            continue
        try:
            timestamps.append(datetime.fromisoformat(parts[0]))
        except ValueError:
            continue
    return timestamps


def infer_task_context(
    *,
    time_series_data: str,
    dataset_name: str | None,
    lookback_window: int,
    forecast_horizon: int,
) -> ForecastTaskContext:
    timestamps = _parse_timestamps(time_series_data)
    positive_deltas = [
        int((right - left).total_seconds())
        for left, right in zip(timestamps, timestamps[1:])
        if right > left
    ]
    frequency_seconds = int(statistics.median(positive_deltas)) if positive_deltas else None
    daily_period = None
    weekly_period = None
    if frequency_seconds and frequency_seconds > 0:
        daily_period = max(1, round(86400 / frequency_seconds))
        weekly_period = 7 * daily_period

    return ForecastTaskContext(
        dataset_name=str(dataset_name or "unknown").strip().upper(),
        lookback_window=int(lookback_window),
        forecast_horizon=int(forecast_horizon),
        observed_points=len(timestamps),
        frequency_seconds=frequency_seconds,
        daily_period=daily_period,
        weekly_period=weekly_period,
        first_timestamp=timestamps[0].isoformat(sep=" ") if timestamps else None,
        last_timestamp=timestamps[-1].isoformat(sep=" ") if timestamps else None,
    )


def _model_selection_rubric(allowed: Sequence[str], preferred: str) -> str:
    descriptions = {
        "patchtst": (
            "Use for regular series with repeatable local motifs, persistent autocorrelation, "
            "or stable multi-scale seasonality."
        ),
        "itransformer": (
            "Use when it is a validated dataset-specific predictor or when genuine cross-variable "
            "structure is available; do not select it merely because of its name."
        ),
        "arima": (
            "Use for low-entropy series dominated by a stable linear trend and/or regular seasonality, "
            "without abrupt regime changes."
        ),
        "dlinear": "Use for decomposable trend and seasonal dynamics.",
        "chronos2": "Use for irregular, nonlinear, or shifting regimes.",
    }
    lines = [f"- {name}: {descriptions[name]}" for name in allowed]
    lines.append(f"- Tie-breaker: prefer {preferred}, but only after checking the observed evidence.")
    return "\n".join(lines)


def build_teacher_system_prompt(
    preferred_predict_model: str | None = None,
    allowed_predict_model_names: Sequence[str] | None = None,
) -> str:
    preferred, allowed = normalize_predict_model_policy(
        preferred_predict_model=preferred_predict_model,
        allowed_predict_model_names=allowed_predict_model_names,
    )
    allowed_text = ", ".join(allowed)
    return f"""{PROMPT_VERSION_MARKER}
You are the teacher policy for a time-series forecasting agent. Produce precise,
compact, machine-learnable demonstrations for a smaller student model.

## Objective order
1. Follow the stage protocol and emit parseable actions.
2. Base every action on information visible in the current conversation.
3. Maximize raw-scale forecast quality while preserving exact timestamps and horizon.
4. Keep decision summaries concise; never emit a long chain of thought.

## Fast--Slow--Reflect protocol
Stage 1a - Fast diagnostic profiling: call exactly one feature tool that best
reduces the current forecasting uncertainty. Output one tool call and no prose.

Stage 1b - Fast predictor routing: after feature evidence is available, call exactly one
`predict_time_series` tool. Allowed predictors: {allowed_text}.
{_model_selection_rubric(allowed, preferred)}
Output one tool call and no prose.

Stage 2 - Slow deliberative reasoning: inspect the forecast prior, task metadata,
recent history, contextual evidence, seasonal anchors, and feature evidence. Construct
a candidate using localized adjustments supported by their direction and temporal scope.

Stage 3 - Reflective evaluation: audit the candidate for temporal, contextual,
domain, timestamp, and numerical consistency. Repair only unsupported or invalid
segments, never use unavailable future values, and never copy historical timestamps.

## Final response contract
Output exactly these two blocks and nothing else:
<think>evidence=...; model=...; correction=none|offset(value)|scale(value); reason=...</think>
<answer>
YYYY-MM-DD HH:MM:SS finite_decimal
...
</answer>

The decision summary must be at most 60 words. The answer must contain exactly the
requested number of future rows, use strictly increasing timestamps at the stated
sampling interval, and contain only finite plain-decimal values.
"""


def build_teacher_user_prompt(
    *,
    stage: int,
    context: ForecastTaskContext,
    historical_data: str,
    analysis_history: str,
    model_predictions: str,
    preferred_predict_model: str | None = None,
    allowed_predict_model_names: Sequence[str] | None = None,
) -> str:
    preferred, allowed = normalize_predict_model_policy(
        preferred_predict_model=preferred_predict_model,
        allowed_predict_model_names=allowed_predict_model_names,
    )
    common = f"""{PROMPT_VERSION_MARKER}
## Task metadata
{context.render()}

## Historical observations
{historical_data}

## Available analysis evidence
{analysis_history}

## Reference model forecast
{model_predictions}
"""

    if stage == 1:
        action = """## Required action: Stage 1a / Fast diagnostic profiling
Choose exactly one feature tool whose output is most useful for this series. Do not
call a prediction tool and do not forecast yet. Return exactly one tool call with an
empty arguments object and no surrounding explanation."""
    elif stage == 2:
        action = f"""## Required action: Stage 1b / Fast predictor routing
Use the task metadata and extracted evidence to choose one predictor from:
{', '.join(allowed)}. The preferred tie-breaker is {preferred}; it is not a substitute
for evidence. Return exactly one `predict_time_series` tool call and no prose."""
    elif stage == 3:
        action = f"""## Required action: Stages 2--3 / Slow candidate and reflective finalization
Construct a context-grounded candidate and audit it for timestamp count, spacing,
finiteness, scale, boundary continuity, temporal phase, contextual support, and domain
validity. Return exactly {context.forecast_horizon} final rows and output only the
required <think> and <answer> blocks."""
    else:
        raise ValueError(f"Unsupported teacher prompt stage: {stage}")

    return f"{common}\n{action}"


def build_teacher_tool_schemas(
    preferred_predict_model: str | None = None,
    allowed_predict_model_names: Sequence[str] | None = None,
) -> list[dict]:
    feature_schemas = copy.deepcopy(
        [
            EXTRACT_BASIC_STATISTICS_SCHEMA,
            EXTRACT_WITHIN_CHANNEL_DYNAMICS_SCHEMA,
            EXTRACT_FORECAST_RESIDUALS_SCHEMA,
            EXTRACT_DATA_QUALITY_SCHEMA,
            EXTRACT_EVENT_SUMMARY_SCHEMA,
        ]
    )
    evidence_purposes = {
        "extract_basic_statistics": "Choose for level, dispersion, autocorrelation, and spectral seasonality evidence.",
        "extract_within_channel_dynamics": "Choose for changepoints, local slope, peaks, and regime-transition evidence.",
        "extract_forecast_residuals": "Choose for autoregressive predictability and residual-dependence evidence.",
        "extract_data_quality": "Choose when dropout, quantization, saturation, or flatline corruption is suspected.",
        "extract_event_summary": "Choose for repeated rise, fall, flat, and oscillatory segment evidence.",
    }
    for schema in feature_schemas:
        function = schema["function"]
        function["description"] = evidence_purposes[function["name"]]

    return feature_schemas + [
        build_predict_timeseries_tool_schema(
            preferred_predict_model=preferred_predict_model,
            allowed_predict_model_names=list(allowed_predict_model_names) if allowed_predict_model_names else None,
        )
    ]
