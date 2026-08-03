"""Context-rich Teacher v3 AgentFlow with fine-grained target-blind refinement."""

from __future__ import annotations

from typing import Any

from arft.agent_flow.agent_flow import register
from recipe.time_series_forecast.forecast_context_v3 import (
    build_forecast_evidence_synthesis,
    build_situation_information,
)
from recipe.time_series_forecast.reflection_v3 import build_reflection_prompt
from recipe.time_series_forecast.teacher_prompts_v3 import (
    build_teacher_system_prompt_v3,
    build_teacher_tool_schemas,
    build_teacher_user_prompt_v3,
    infer_task_context,
)
from recipe.time_series_forecast.time_series_forecast_agent_flow import TimeSeriesForecastAgentFlow


@register("time_series_forecast_teacher_v3_context_reflection_agent")
class TeacherPromptV3ContextReflectionAgentFlow(TimeSeriesForecastAgentFlow):
    """Activate v3 prompts while retaining the proven tool/reward environment."""

    _class_initialized = False

    @classmethod
    def init_class(cls, config, tokenizer, processor, **kwargs):
        if cls._class_initialized:
            return
        super().init_class(config, tokenizer, processor, **kwargs)
        cls.tool_schemas = build_teacher_tool_schemas(
            preferred_predict_model=getattr(cls, "preferred_predict_model", None),
            allowed_predict_model_names=getattr(cls, "allowed_predict_model_names", None),
            allowed_prediction_calibrations=getattr(cls, "allowed_prediction_calibrations", None),
        )

    async def run(self, sampling_params: dict[str, Any], **kwargs):
        self.dataset_name = self._get_dataset_name(kwargs)
        self.teacher_extra_info = kwargs.get("extra_info", {})
        self._situation_cache = None
        self._exogenous_snapshot = None
        return await super().run(sampling_params, **kwargs)

    def _calibration_guidance(self) -> str:
        calibrations = self._allowed_prediction_calibrations()
        if calibrations == ["none"]:
            return ""
        return (
            "\n\n## Explicit calibration action\n"
            "The predictor tool accepts one optional target-blind coarse calibration from: "
            f"{', '.join(calibrations)}. It is computed only from visible history and the "
            "tool forecast. Choose `none` unless one global level correction is justified. "
            "This coarse action supplies a baseline; Stage 2 may refine different horizon "
            "segments with evidence-proportional, smooth corrections."
        )

    def _build_initial_messages(self) -> list[dict]:
        if getattr(self, "allow_direct_final_answer", False):
            return super()._build_initial_messages()
        return [
            {
                "role": "system",
                "content": build_teacher_system_prompt_v3(
                    getattr(self, "preferred_predict_model", None),
                    getattr(self, "allowed_predict_model_names", None),
                )
                + self._calibration_guidance(),
            },
            {"role": "user", "content": self._build_user_prompt()},
        ]

    def _build_current_messages(self) -> list[dict]:
        """Render a compact structured-state snapshot instead of growing raw chat history.

        Feature evidence, route state, predictions, and reflection traces are already
        materialized by ``_build_user_prompt``. Keeping old turns as well would repeat
        the context module and can exceed the strict 8320-token rollout budget.
        """
        if getattr(self, "allow_direct_final_answer", False):
            return super()._build_current_messages()
        return [
            {
                "role": "system",
                "content": build_teacher_system_prompt_v3(
                    getattr(self, "preferred_predict_model", None),
                    getattr(self, "allowed_predict_model_names", None),
                )
                + self._calibration_guidance(),
            },
            {"role": "user", "content": self._build_user_prompt()},
        ]

    def _get_situation_information(self) -> str:
        if getattr(self, "_situation_cache", None) is None:
            context = infer_task_context(
                time_series_data=self.time_series_data,
                dataset_name=getattr(self, "dataset_name", None),
                lookback_window=self.lookback_window,
                forecast_horizon=self.forecast_horizon,
            )
            block, snapshot = build_situation_information(
                dataset_name=context.dataset_name,
                time_series_data=self.time_series_data,
                lookback_window=self.lookback_window,
                forecast_horizon=self.forecast_horizon,
                daily_period=context.daily_period,
                weekly_period=context.weekly_period,
            )
            self._situation_cache = block
            self._exogenous_snapshot = snapshot
        return str(self._situation_cache)

    def _get_linked_evidence_synthesis(self) -> str:
        if self.prediction_results is None:
            return ""
        self._get_situation_information()
        context = infer_task_context(
            time_series_data=self.time_series_data,
            dataset_name=getattr(self, "dataset_name", None),
            lookback_window=self.lookback_window,
            forecast_horizon=self.forecast_horizon,
        )
        synthesis = build_forecast_evidence_synthesis(
            dataset_name=context.dataset_name,
            historical_data=self.time_series_data,
            prediction_text=str(self.prediction_results),
            exogenous_snapshot=getattr(self, "_exogenous_snapshot", None),
            daily_period=context.daily_period,
            selected_model=getattr(self, "_selected_predict_model", None),
            calibration=getattr(self, "_selected_prediction_calibration", "none"),
        )
        return synthesis.render()

    def _build_user_prompt(self) -> str:
        situation = self._get_situation_information()
        if self._is_reflection_stage():
            assessment = getattr(self, "_pending_reflection_assessment", None)
            if assessment is None:
                raise RuntimeError("Reflection stage entered without a deterministic assessment")
            return build_reflection_prompt(
                round_number=int(getattr(self, "_reflection_rounds_completed", 0)) + 1,
                max_rounds=int(getattr(self, "reflection_max_rounds", 3)),
                assessment=assessment,
                situation_information=situation,
                analysis_history=self._format_history_analysis(),
                prediction_summary=self._format_prediction_results(),
                prior_reflections=list(getattr(self, "_reflection_trace", []) or []),
                evidence_synthesis=self._get_linked_evidence_synthesis(),
            )

        stage, _ = self._get_current_turn_info()
        context = infer_task_context(
            time_series_data=self.time_series_data,
            dataset_name=getattr(self, "dataset_name", None),
            lookback_window=self.lookback_window,
            forecast_horizon=self.forecast_horizon,
        )
        use_truncated_history = self._has_any_feature_analysis() or self.prediction_results is not None
        historical_data = self._truncate_time_series_data(self.time_series_data) if use_truncated_history else self.time_series_data
        prompt = build_teacher_user_prompt_v3(
            stage=stage,
            context=context,
            situation_information=situation,
            historical_data=historical_data,
            analysis_history=self._format_history_analysis(),
            model_predictions=self._format_prediction_results(),
            preferred_predict_model=getattr(self, "preferred_predict_model", None),
            allowed_predict_model_names=getattr(self, "allowed_predict_model_names", None),
            reflection_notice=self._format_reflection_notice(),
            evidence_synthesis=self._get_linked_evidence_synthesis() if stage == 3 else "",
        )
        calibrations = self._allowed_prediction_calibrations()
        if calibrations != ["none"] and stage == 2:
            prompt += (
                "\n\n## Predictor-call contract\n"
                "Return `model_name` and optionally one `calibration` from: "
                f"{', '.join(calibrations)}. The default is `none`."
            )
        return prompt
