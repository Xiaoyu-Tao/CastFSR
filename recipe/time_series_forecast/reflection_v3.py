"""Target-blind reflection gate and strict reflection protocol for CastFSR."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Sequence

import numpy as np

from recipe.time_series_forecast.forecast_context_v3 import (
    DatasetProfile,
    ExogenousSnapshot,
    get_dataset_profile,
    infer_future_timestamps,
)


REFLECTION_ROUTES = {"restart_workflow", "retry_prediction"}


@dataclass(frozen=True)
class ReflectionViolation:
    code: str
    severity: str
    route: str
    detail: str


@dataclass(frozen=True)
class ReflectionAssessment:
    dataset_name: str
    triggered: bool
    recommended_route: str
    violations: tuple[ReflectionViolation, ...]
    diagnostics: Mapping[str, float | int | str | bool]

    @property
    def reasons(self) -> list[str]:
        return [f"{item.code}: {item.detail}" for item in self.violations]

    def render(self) -> str:
        if not self.violations:
            return "No hard reflection rule was triggered."
        return "\n".join(
            f"- [{item.severity}] {item.code}: {item.detail} (recommended route: {item.route})"
            for item in self.violations
        )


@dataclass(frozen=True)
class ReflectionDecision:
    route: str
    reason: str
    focus: str
    parsed: bool


def _parse_series(text: str) -> tuple[list[datetime], np.ndarray]:
    timestamps: list[datetime] = []
    values: list[float] = []
    for line in str(text or "").splitlines():
        parts = line.strip().rsplit(maxsplit=1)
        if len(parts) != 2:
            continue
        try:
            timestamp = datetime.fromisoformat(parts[0].replace("T", " "))
            value = float(parts[1])
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            timestamps.append(timestamp)
            values.append(value)
    return timestamps, np.asarray(values, dtype=np.float64)


def _robust_scale(values: np.ndarray, *, floor: float = 1e-6) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return max(floor, 1.0)
    median = float(np.median(finite))
    mad = 1.4826 * float(np.median(np.abs(finite - median)))
    q25, q75 = np.quantile(finite, [0.25, 0.75])
    iqr_scale = float((q75 - q25) / 1.349)
    return max(mad, iqr_scale, abs(median) * 0.01, floor)


def _safe_corr(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 3 or right.size != left.size or np.std(left) <= 1e-12 or np.std(right) <= 1e-12:
        return 0.0
    value = float(np.corrcoef(left, right)[0, 1])
    return value if math.isfinite(value) else 0.0


def _append(
    violations: list[ReflectionViolation],
    code: str,
    severity: str,
    route: str,
    detail: str,
) -> None:
    violations.append(ReflectionViolation(code, severity, route, detail))


def _signal_value(signal: Any, key: str) -> float | None:
    if signal is None:
        return None
    if isinstance(signal, Mapping):
        value = signal.get(key)
    else:
        value = getattr(signal, key, None)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _iter_signals(snapshot: ExogenousSnapshot | Mapping[str, Any] | None) -> list[tuple[str, Any]]:
    if snapshot is None:
        return []
    if isinstance(snapshot, ExogenousSnapshot):
        return [(signal.name, signal) for signal in snapshot.signals]
    signals = snapshot.get("signals", {}) if isinstance(snapshot, Mapping) else {}
    if isinstance(signals, Mapping):
        return [(str(name), value) for name, value in signals.items()]
    return []


def _covariate_contradictions(
    *,
    profile: DatasetProfile,
    history_values: np.ndarray,
    prediction_values: np.ndarray,
    snapshot: ExogenousSnapshot | Mapping[str, Any] | None,
    level_scale: float,
) -> list[ReflectionViolation]:
    violations: list[ReflectionViolation] = []
    if not profile.covariate_directions or history_values.size == 0 or prediction_values.size == 0:
        return violations
    baseline = float(np.mean(history_values[-min(24, history_values.size) :]))
    forecast_shift = float(np.mean(prediction_values) - baseline)
    for name, signal in _iter_signals(snapshot):
        direction = int(profile.covariate_directions.get(name, 0))
        if direction == 0:
            continue
        history_mean = _signal_value(signal, "history_mean")
        history_std = _signal_value(signal, "history_std")
        future_mean = _signal_value(signal, "future_mean")
        if history_mean is None or future_mean is None or history_std is None:
            continue
        covariate_z = (future_mean - history_mean) / max(abs(history_std), 1e-6)
        expected_pressure = direction * covariate_z
        normalized_shift = forecast_shift / max(level_scale, 1e-6)
        if abs(expected_pressure) >= 2.5 and expected_pressure * normalized_shift < -4.0:
            _append(
                violations,
                f"exogenous_direction_{name}",
                "severe",
                "restart_workflow",
                (
                    f"future-known {name} changes by {covariate_z:.2f} historical standard deviations, "
                    f"implying direction {math.copysign(1, expected_pressure):+.0f}, while the forecast "
                    f"level moves {normalized_shift:.2f} robust target scales in the opposite direction"
                ),
            )
    if profile.name == "WIND":
        speed = next((signal for name, signal in _iter_signals(snapshot) if name == "pred_w_speed"), None)
        history_speed = _signal_value(speed, "history_mean")
        speed_std = _signal_value(speed, "history_std")
        future_speed = _signal_value(speed, "future_mean")
        if history_speed is not None and speed_std is not None and future_speed is not None:
            speed_z = (future_speed - history_speed) / max(speed_std, 1e-6)
            historical_low, historical_high = np.quantile(history_values, [0.10, 0.90])
            forecast_median = float(np.median(prediction_values))
            if speed_z >= 2.5 and forecast_median < historical_low - 2.0 * level_scale:
                _append(
                    violations,
                    "wind_speed_power_conflict",
                    "severe",
                    "restart_workflow",
                    "strongly higher forecast wind speed is paired with power far below the historical low regime",
                )
            if speed_z <= -2.5 and forecast_median > historical_high + 2.0 * level_scale:
                _append(
                    violations,
                    "wind_speed_power_conflict",
                    "severe",
                    "restart_workflow",
                    "strongly lower forecast wind speed is paired with power above the historical high regime",
                )
    return violations


def assess_forecast_for_reflection(
    *,
    dataset_name: str,
    historical_data: str,
    prediction_text: str,
    forecast_horizon: int,
    daily_period: int | None,
    exogenous_snapshot: ExogenousSnapshot | Mapping[str, Any] | None = None,
    raw_prediction_text: str | None = None,
) -> ReflectionAssessment:
    """Apply conservative rules; a single ordinary deviation never triggers reflection."""
    profile = get_dataset_profile(dataset_name)
    history_ts, history = _parse_series(historical_data)
    prediction_ts, prediction = _parse_series(prediction_text)
    violations: list[ReflectionViolation] = []
    diagnostics: dict[str, float | int | str | bool] = {
        "history_count": int(history.size),
        "prediction_count": int(prediction.size),
        "expected_count": int(forecast_horizon),
    }

    if history.size < 2:
        _append(violations, "insufficient_history", "critical", "restart_workflow", "fewer than two finite historical observations were parsed")
    if prediction.size != int(forecast_horizon) or len(prediction_ts) != int(forecast_horizon):
        _append(
            violations,
            "forecast_structure",
            "critical",
            "retry_prediction",
            f"parsed {prediction.size} finite rows but the required horizon is {forecast_horizon}",
        )
    expected_ts = infer_future_timestamps(historical_data, forecast_horizon)
    if len(expected_ts) == int(forecast_horizon) and prediction_ts != expected_ts:
        _append(violations, "forecast_timestamps", "critical", "retry_prediction", "forecast timestamps do not exactly match the inferred future grid")
    if history.size < 2 or prediction.size == 0:
        return ReflectionAssessment(profile.name, True, "restart_workflow", tuple(violations), diagnostics)

    history_diff = np.diff(history)
    level_scale = _robust_scale(history)
    diff_scale = _robust_scale(history_diff)
    recent_window = min(history.size, max(8, int(daily_period or min(24, history.size))))
    recent = history[-recent_window:]
    recent_level = float(np.median(recent))
    history_range = max(float(np.quantile(history, 0.95) - np.quantile(history, 0.05)), level_scale)
    prediction_range = float(np.max(prediction) - np.min(prediction))
    boundary_z = abs(float(prediction[0] - history[-1])) / max(diff_scale, level_scale * 0.15, 1e-6)
    level_shift_z = abs(float(np.median(prediction) - recent_level)) / max(level_scale, 1e-6)
    range_ratio = prediction_range / max(history_range, 1e-6)
    ramp_z = float(np.max(np.abs(np.diff(prediction)))) / max(diff_scale, 1e-6) if prediction.size >= 2 else 0.0
    diagnostics.update(
        {
            "level_scale": level_scale,
            "diff_scale": diff_scale,
            "boundary_z": boundary_z,
            "level_shift_z": level_shift_z,
            "range_ratio": range_ratio,
            "ramp_z": ramp_z,
        }
    )

    lower, upper = profile.hard_bounds
    outside = (prediction < lower) | (prediction > upper)
    outside_fraction = float(np.mean(outside))
    diagnostics["hard_bound_outside_fraction"] = outside_fraction
    if outside_fraction > 0.0:
        _append(
            violations,
            "physical_bounds",
            "critical" if outside_fraction >= 0.05 else "severe",
            "retry_prediction",
            f"{outside_fraction:.1%} of forecast values lie outside the dataset-specific broad bounds [{lower:g}, {upper:g}]",
        )
    if boundary_z > profile.boundary_multiplier:
        _append(violations, "boundary_jump", "severe", "retry_prediction", f"first forecast point jumps {boundary_z:.2f} adaptive scales from the last observation")
    if level_shift_z > profile.level_shift_multiplier:
        _append(violations, "extreme_level_shift", "severe", "restart_workflow", f"forecast median shifts {level_shift_z:.2f} robust scales from the recent historical level")
    if range_ratio > profile.range_multiplier:
        _append(violations, "range_explosion", "severe", "retry_prediction", f"forecast robust range is {range_ratio:.2f} times the historical 5-95% range")
    if ramp_z > profile.ramp_multiplier:
        _append(violations, "extreme_ramp", "severe", "retry_prediction", f"largest forecast step is {ramp_z:.2f} historical robust-difference scales")

    if daily_period and history.size >= 2 * daily_period and prediction.size >= daily_period:
        previous_cycle = history[-2 * daily_period : -daily_period]
        latest_cycle = history[-daily_period:]
        repeatability = _safe_corr(previous_cycle, latest_cycle)
        seasonal_anchor = np.resize(latest_cycle, prediction.size)
        seasonal_error_z = float(np.median(np.abs(prediction - seasonal_anchor))) / max(level_scale, 1e-6)
        diagnostics["daily_repeatability"] = repeatability
        diagnostics["seasonal_error_z"] = seasonal_error_z
        if repeatability >= 0.85 and seasonal_error_z > profile.seasonal_multiplier:
            _append(
                violations,
                "seasonal_phase_break",
                "severe",
                "restart_workflow",
                f"daily repeatability is {repeatability:.3f}, yet the forecast deviates {seasonal_error_z:.2f} robust scales from the latest daily phase",
            )

    if raw_prediction_text:
        raw_ts, raw_prediction = _parse_series(raw_prediction_text)
        if raw_prediction.size == prediction.size and raw_ts == prediction_ts:
            modification_z = float(np.sqrt(np.mean((prediction - raw_prediction) ** 2))) / max(level_scale, 1e-6)
            diagnostics["calibration_modification_z"] = modification_z
            if modification_z > 5.0:
                _append(
                    violations,
                    "extreme_calibration_modification",
                    "critical",
                    "retry_prediction",
                    f"post-processing changes the auxiliary forecast by RMSE={modification_z:.2f} robust target scales",
                )

    violations.extend(
        _covariate_contradictions(
            profile=profile,
            history_values=history,
            prediction_values=prediction,
            snapshot=exogenous_snapshot,
            level_scale=level_scale,
        )
    )

    critical = [item for item in violations if item.severity == "critical"]
    severe = [item for item in violations if item.severity == "severe"]
    distinct_families = {item.code.split("_", 1)[0] for item in severe}
    triggered = bool(critical) or len(distinct_families) >= 2
    active = critical if critical else (severe if triggered else [])
    if any(item.route == "restart_workflow" for item in active):
        route = "restart_workflow"
    else:
        route = "retry_prediction"
    diagnostics["critical_rule_count"] = len(critical)
    diagnostics["severe_rule_count"] = len(severe)
    diagnostics["reflection_triggered"] = triggered
    return ReflectionAssessment(profile.name, triggered, route, tuple(violations), diagnostics)


def build_reflection_prompt(
    *,
    round_number: int,
    max_rounds: int,
    assessment: ReflectionAssessment,
    situation_information: str,
    analysis_history: str,
    prediction_summary: str,
    prior_reflections: Sequence[str] = (),
    evidence_synthesis: str = "",
) -> str:
    prior = "\n".join(f"- {item}" for item in prior_reflections) if prior_reflections else "- None."
    linked = evidence_synthesis.strip() or "No linked synthesis was available; rely only on the explicit hard-rule diagnostics."
    return f"""Prompt-Version: teacher-agent-v3.3-fine-grained-context-refinement
## Reflection gate: round {int(round_number)} of {int(max_rounds)}
This is a target-blind self-reflection step. It was invoked only because conservative,
dataset-specific hard rules found multiple severe warnings or one critical violation.
Do not output a forecast and do not call a tool in this step.

## Trigger reasons
{assessment.render()}

## Current situation information
{situation_information}

## Current feature and route evidence
{analysis_history}

## Current auxiliary forecast summary
{prediction_summary}

## Linked two-part situation and auxiliary-forecast analysis
{linked}

## Previous reflection decisions
{prior}

## Required decision
Choose `restart_workflow` when the warning suggests that feature interpretation,
regime understanding, or exogenous evidence must be reconsidered from Stage 1.
Choose `retry_prediction` when the feature evidence remains usable but the predictor,
calibration, or generated reference forecast should be replaced from Stage 2.
Base the route on the hard-rule trigger first. Then use Part I's situation conclusion
to explain whether context supports or contradicts the auxiliary behavior in Part II.

Return exactly one block and no other text:
<reflection>{{"route":"restart_workflow|retry_prediction","reason":"one concise evidence-based reason","focus":"what the next route must correct"}}</reflection>
"""


def parse_reflection_decision(
    response_text: str,
    *,
    fallback_route: str,
) -> ReflectionDecision:
    match = re.fullmatch(
        r"\s*<reflection>\s*(\{.*\})\s*</reflection>\s*",
        str(response_text or ""),
        re.IGNORECASE | re.DOTALL,
    )
    if match:
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            route = str(payload.get("route") or "").strip()
            reason = str(payload.get("reason") or "").strip()
            focus = str(payload.get("focus") or "").strip()
            if route in REFLECTION_ROUTES and reason and focus:
                return ReflectionDecision(route, reason[:600], focus[:600], True)
    route = fallback_route if fallback_route in REFLECTION_ROUTES else "retry_prediction"
    return ReflectionDecision(
        route=route,
        reason="Reflection response was malformed; used the deterministic rule recommendation.",
        focus="Resolve every listed hard-rule violation without using future targets.",
        parsed=False,
    )


def canonical_reflection_text(decision: ReflectionDecision) -> str:
    payload = {"route": decision.route, "reason": decision.reason, "focus": decision.focus}
    return f"<reflection>{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}</reflection>"
