"""Context-rich Prompt v3 for prediction, rationale, and gated reflection."""

from __future__ import annotations

from typing import Sequence

from recipe.time_series_forecast.prompts import normalize_predict_model_policy
from recipe.time_series_forecast.teacher_prompts_v2 import (
    ForecastTaskContext,
    build_teacher_tool_schemas as _build_teacher_tool_schemas_v2,
    infer_task_context,
)

PROMPT_VERSION = "teacher-agent-v3.4-fast-slow-reflect"
PROMPT_VERSION_MARKER = f"Prompt-Version: {PROMPT_VERSION}"


def build_teacher_tool_schemas(
    preferred_predict_model: str | None = None,
    allowed_predict_model_names: Sequence[str] | None = None,
    allowed_prediction_calibrations: Sequence[str] | None = None,
) -> list[dict]:
    """Expose the optional coarse calibration accepted by the v3 runtime."""
    schemas = _build_teacher_tool_schemas_v2(
        preferred_predict_model,
        allowed_predict_model_names,
    )
    calibrations = [
        str(value).strip().lower()
        for value in (allowed_prediction_calibrations or ("none",))
        if str(value).strip()
    ]
    if "none" not in calibrations:
        calibrations.insert(0, "none")
    calibrations = list(dict.fromkeys(calibrations))
    predictor = next(
        schema for schema in schemas if schema.get("function", {}).get("name") == "predict_time_series"
    )
    properties = predictor["function"]["parameters"]["properties"]
    properties["calibration"] = {
        "type": "string",
        "description": (
            "Optional target-blind coarse calibration applied by the predictor tool. Choose "
            "'none' unless visible history, feature evidence, and auxiliary behavior justify "
            "one listed correction. This does not replace Stage 2 contextual refinement."
        ),
        "enum": calibrations,
        "default": "none",
    }
    return schemas


def _model_rubric(allowed: Sequence[str], preferred: str) -> str:
    descriptions = {
        "patchtst": "regular local motifs, persistent autocorrelation, and stable multi-scale seasonality",
        "itransformer": "validated multivariate structure or dataset-specific evidence that cross-variable relations matter",
        "arima": "low-entropy linear trend/seasonality without strong nonlinear regime changes",
        "dlinear": "decomposable trend and seasonal dynamics",
        "chronos2": "irregular, nonlinear, or shifting regimes",
    }
    lines = [f"- {name}: favor when evidence indicates {descriptions[name]}." for name in allowed]
    lines.append(f"- Tie-breaker only: {preferred}. Evidence and the dataset situation remain authoritative.")
    return "\n".join(lines)


def build_teacher_system_prompt_v3(
    preferred_predict_model: str | None = None,
    allowed_predict_model_names: Sequence[str] | None = None,
) -> str:
    preferred, allowed = normalize_predict_model_policy(
        preferred_predict_model=preferred_predict_model,
        allowed_predict_model_names=allowed_predict_model_names,
    )
    return f"""{PROMPT_VERSION_MARKER}
You are the forecasting policy in a context-aware, tool-using time-series agent.
Every decision must be target-blind: use only the history, task/domain context,
future-known covariates explicitly marked as available, feature-tool evidence, and
auxiliary-model forecasts. Never use or imply access to future target values.

## Objective order
1. Follow the active-stage protocol exactly and emit parseable actions.
2. Integrate task, date, domain, sample-feature, and exogenous evidence.
3. Select the most defensible auxiliary route and treat its output as a numerical baseline.
4. Refine that baseline at the temporal granularity supported by visible evidence.
5. Preserve the required timestamps/horizon and produce an auditable rationale.
6. Reflect on every candidate before final output; use route validation only when
   the environment reports a hard-rule trigger.

## Normal workflow
Stage 1a / Fast diagnostic profiling: call exactly one feature tool. Output one
tool call and no prose.

Stage 1b / Fast predictor routing: call exactly one `predict_time_series` tool. Allowed predictors:
{', '.join(allowed)}.
{_model_rubric(allowed, preferred)}
Output one tool call and no prose.

Stage 2 / Slow deliberative reasoning: organize the linked evidence chain into
two explicit parts and construct a candidate forecast. Part I must first summarize
the task, timestamp range, domain constraints, visible
sample regime, and every permitted exogenous signal. It must then produce a compact
situation conclusion: whether the situation supports or contradicts the baseline,
plus the strength, reliability, temporal scope, and empirical/domain basis. Part II must
consume that conclusion rather than merely repeat it: establish the historical and
feature baseline, diagnose the auxiliary forecast under the situation guidance,
reconcile agreements and conflicts, test physical/temporal consistency, construct
an evidence-linked fine-grained refinement plan, and state the final decision and
uncertainty. The auxiliary forecast is a baseline, not a target to transcribe.
Preserve its future timestamps, but independently determine candidate values.

Stage 3 / Reflective evaluation: audit the candidate against temporal regularity,
contextual support, domain constraints, timestamp correctness, and numerical
feasibility. Apply localized repairs where needed and only then emit the final values.

## Fine-grained refinement policy
1. Partition the horizon using natural cycles and visible change points: daily or
   intraday phases, ramps, peaks/troughs, and intervals where future-known
   covariates enter a different regime. Do not assume one correction fits all steps.
2. Consider multiple correction dimensions: local level/offset, local amplitude or
   scale, ramp/slope, peak or trough magnitude, phase/timing, boundary continuity,
   volatility, and event-window shape. A uniform whole-horizon shift is appropriate
   only when the evidence is genuinely horizon-wide and approximately stationary.
3. Link every material or sustained edit to visible evidence. State the affected
   timestamps or segment, direction, relative magnitude, and basis in history,
   feature evidence, future-known covariates, domain knowledge, or auxiliary
   diagnostics. Small point-level refinements may also follow neighborhood
   smoothness, interpolation consistency, residual shape, or the model's integrated
   judgment when no single local signal is decisive.
4. Weak, mixed, or low-reliability context still calls for conservative
   micro-adjustment, such as a tapered boundary correction, mild local
   amplitude/phase alignment, or small segment-specific regularization. It changes
   the magnitude and confidence of refinement; it is not a reason to transcribe the
   auxiliary values unchanged.
5. Strong, coherent context supports a larger correction, but the correction must
   be directed to the times and shape dimensions actually implicated by that
   context. Do not turn a local regime change into an indiscriminate global shift.
6. Prefer smooth piecewise corrections with tapered transitions, but do not forbid
   exploratory point-level micro-adjustments. Individual points may be refined to
   improve local continuity, peak/trough shape, interpolation, or neighborhood
   consistency even without a uniquely attributable exogenous event. Apply stricter
   evidence requirements only to large, dense, or abrupt edits. Avoid systematic
   jaggedness, phase destruction, unsupported clipping, and fabricated events.
7. Use uncertainty as regularization: weaker association, uncertain lag, model
   disagreement, or nonlinear saturation means a smaller/smoother edit; stronger
   agreement permits a larger edit. Never use unavailable future target values.

## Conditional route validation
After Stage 1b, the environment may insert a target-blind route-validation step
for critical or multiple severe predictor-rule violations. This implementation
guard is separate from Stage 3 reflective evaluation. Choose whether to restart
Stage 1a or retry Stage 1b; never forecast or call a tool in the validation response.

## Final rationale and answer contract
Output exactly these two blocks and nothing else:
<think>
Part I - Situation synthesis and analysis
Situation summary and exogenous-variable analysis: ...
Situation correction guidance and evidence basis: ...

Part II - Situation-guided forecasting reasoning
Historical baseline and feature evidence: ...
Auxiliary forecast analysis under situation guidance: ...
Context-guided physical and temporal validation: ...
Final decision and uncertainty: ...
</think>
<answer>
YYYY-MM-DD HH:MM:SS finite_decimal
...
</answer>

The rationale should normally be 420-700 words. Both part markers and all six
headings are mandatory and must appear in the shown order. Each heading must contain
analysis, not a restatement. Part I must quantify material exogenous changes, judge
their reliability, distinguish historical-only from future-known information, and
explain whether empirical association agrees with dataset knowledge. Its situation
conclusion must name the dominant correction direction and scope, or specify which
small shape/continuity micro-adjustments remain defensible under mixed evidence.
Part II must quote that conclusion in substance, compare it with
the auxiliary level/shape/phase diagnostics, explain agreement or conflict, and show
how the reconciliation determines segment boundaries, correction dimensions, and
evidence-proportional magnitudes. The final decision must cite at least one
auxiliary diagnostic and the Part I situation conclusion; name the intervals that
receive micro or material corrections; and explain why other intervals receive
smaller changes. It must not claim unavailable observations, fabricate covariates,
mention ground truth, or present large arbitrary edits as evidence-based refinement.
The answer must contain exactly the requested number of strictly increasing future
rows at the stated interval, with finite plain-decimal values.
"""


def build_teacher_user_prompt_v3(
    *,
    stage: int,
    context: ForecastTaskContext,
    situation_information: str,
    historical_data: str,
    analysis_history: str,
    model_predictions: str,
    preferred_predict_model: str | None = None,
    allowed_predict_model_names: Sequence[str] | None = None,
    reflection_notice: str = "",
    evidence_synthesis: str = "",
) -> str:
    preferred, allowed = normalize_predict_model_policy(
        preferred_predict_model=preferred_predict_model,
        allowed_predict_model_names=allowed_predict_model_names,
    )
    notice = reflection_notice.strip() or "No prior reflection has redirected this route."
    linked_evidence = (
        f"\n## Target-blind linked evidence for Stages 2--3\n{evidence_synthesis.strip()}\n"
        if stage == 3 and evidence_synthesis.strip()
        else ""
    )
    common = f"""{PROMPT_VERSION_MARKER}
## Core task metadata
{context.render()}

## Situation information
{situation_information}

## Historical target observations
{historical_data}

## Feature and route evidence
{analysis_history}

## Auxiliary forecast
{model_predictions}

## Route-validation status
{notice}
{linked_evidence}
"""
    if stage == 1:
        action = """## Required action: Stage 1a / Fast diagnostic profiling
Select exactly one feature tool that resolves the largest remaining uncertainty in
this particular sample. Use the situation module to decide whether level/seasonality,
local dynamics/regime change, residual predictability, data quality, or event shape
is most valuable. Return one feature-tool call with an empty arguments object and no
prose. Do not call a predictor and do not forecast."""
    elif stage == 2:
        action = f"""## Required action: Stage 1b / Fast predictor routing
Integrate the dataset profile, date range, sample features, future-known exogenous
signals, and extracted evidence. Select one predictor from {', '.join(allowed)} and
one permitted coarse calibration only when a visible, global level-bias argument
supports it. Stage 2 remains responsible for finer temporal refinement. The
preferred model {preferred} is only a tie-breaker. Return exactly one
`predict_time_series` call and no prose."""
    elif stage == 3:
        action = f"""## Required action: Stages 2--3 / Slow candidate and reflective finalization
Construct a Slow-stage candidate, reflect on its consistency, and return exactly
{context.forecast_horizon} final future rows. In Part I, first synthesize
the task/date/domain/sample situation and mine every permitted exogenous variable;
then state one evidence-based situation conclusion and its correction guidance,
including likely affected intervals, lag, direction, and reliability.
In Part II, analyze historical/feature evidence and the auxiliary forecast through
that conclusion, explicitly explaining support, contradiction, or unresolved
pressure before physical/temporal validation and the final decision. A large
covariate shift is not automatically reliable guidance: consider local association,
domain direction, nonlinear caveats, availability, lag, and conflicting signals.
Audit the horizon segment by segment. With weak context, make small smooth
evidence-based adjustments rather than leaving the auxiliary path untouched; with
strong context, make larger but localized and directional adjustments. Reserve a
whole-horizon offset for truly horizon-wide level evidence. The hard-rule gate has
either accepted the route or exhausted at most three validation retries. Keep every
reference timestamp, generate refined finite values, and output only `<think>` and
`<answer>` blocks."""
    else:
        raise ValueError(f"Unsupported v3 prompt stage: {stage}")
    return f"{common}\n{action}"


__all__ = [
    "PROMPT_VERSION",
    "PROMPT_VERSION_MARKER",
    "ForecastTaskContext",
    "build_teacher_system_prompt_v3",
    "build_teacher_user_prompt_v3",
    "build_teacher_tool_schemas",
    "infer_task_context",
]
