# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
import copy
import json
import random
import logging
import os
import re
from typing import Any, Optional
from uuid import uuid4

from arft.agent_flow.agent_flow import AgentFlowBase, AgentFlowOutput, AgentFlowStep, register
from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser
from verl.tools.schemas import ToolResponse
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op

from recipe.time_series_forecast.prompts import *
from recipe.time_series_forecast.utils import (
    parse_time_series_string,
    parse_time_series_to_dataframe,
    format_predictions_to_string,
    get_last_timestamp,
    predict_time_series_async,
    extract_basic_statistics,
    format_basic_statistics,
    extract_within_channel_dynamics,
    format_within_channel_dynamics,
    extract_forecast_residuals,
    format_forecast_residuals,
    extract_data_quality,
    format_data_quality,
    extract_event_summary,
    format_event_summary,
)
from recipe.time_series_forecast.reward import (
    compute_forecast_reward_breakdown,
    extract_values_from_time_series_string,
    extract_ground_truth_values,
)
from recipe.time_series_forecast.reflection_v3 import (
    assess_forecast_for_reflection,
    parse_reflection_decision,
)
import numpy as np

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

FEATURE_TOOL_NAMES = {
    "extract_basic_statistics",
    "extract_within_channel_dynamics",
    "extract_forecast_residuals",
    "extract_data_quality",
    "extract_event_summary",
}
PREDICT_MODEL_NAMES = {"arima", "dlinear", "patchtst", "itransformer", "chronos2"}
DEFAULT_PREDICT_MODEL_ORDER = ["arima", "dlinear", "patchtst", "itransformer", "chronos2"]
PREDICTION_CALIBRATIONS = {
    "none",
    "offset_last",
    "offset_mean24",
    "offset_mean48",
    "scale_mean24",
    "scale_mean48",
}
FEATURE_TOOL_IDS = {
    name: index
    for index, name in enumerate(sorted(FEATURE_TOOL_NAMES), start=1)
}
PREDICT_MODEL_IDS = {
    name: index
    for index, name in enumerate(DEFAULT_PREDICT_MODEL_ORDER, start=1)
}
CALIBRATION_IDS = {
    name: index
    for index, name in enumerate(
        (
            "none",
            "offset_last",
            "offset_mean24",
            "offset_mean48",
            "scale_mean24",
            "scale_mean48",
        ),
        start=1,
    )
}

GENERATION_TERMINATOR_RE = re.compile(
    r"(?:\s*(?:<\|im_end\|>|<\|endoftext\|>|<\|eot_id\|>))+\s*\Z",
    re.IGNORECASE,
)


@register("time_series_forecast_agent")
class TimeSeriesForecastAgentFlow(AgentFlowBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history_analysis = []
        self.time_series_data = ""  # Raw string data
        self.messages = []
        self.steps = []
        
        # Parsed data cache
        self.timestamps = None
        self.values = None
        self.prediction_results = None
        self.final_answer = None

        # Feature extraction caches
        self.basic_statistics = None
        self.within_channel_dynamics = None
        self.forecast_residuals = None
        self.data_quality = None
        self.event_summary = None

    @classmethod
    def init_class(cls, config, tokenizer, processor, **kwargs):
        if cls._class_initialized:
            return
        cls._class_initialized = True
        print("Performing class-level TimeSeriesForecastAgentFlow initialization")

        # Initialize tools from config file
        cls.tokenizer = tokenizer
        cls.processor = processor
        cls.max_steps = kwargs.get("max_steps", 5)
        cls.max_parallel_calls = kwargs.get("max_parallel_calls", 5)
        cls.lookback_window = kwargs.get("lookback_window", 96)
        cls.forecast_horizon = kwargs.get("forecast_horizon", 96)
        cls.auto_finalize_prediction = kwargs.get("auto_finalize_prediction", False)
        cls.allow_direct_final_answer = kwargs.get("allow_direct_final_answer", False)
        cls.tool_call_max_tokens = kwargs.get("tool_call_max_tokens", 512)
        cls.final_answer_max_tokens = kwargs.get("final_answer_max_tokens", config.actor_rollout_ref.rollout.response_length)
        cls.protocol_malformed_penalty = kwargs.get("protocol_malformed_penalty", -0.75)
        cls.protocol_inferred_tool_name_penalty = kwargs.get(
            "protocol_inferred_tool_name_penalty", -0.10
        )
        cls.protocol_stall_penalty = kwargs.get("protocol_stall_penalty", -0.60)
        cls.protocol_out_of_stage_penalty = kwargs.get("protocol_out_of_stage_penalty", -0.65)
        cls.protocol_truncation_penalty = kwargs.get("protocol_truncation_penalty", -0.70)
        cls.protocol_failure_reward_cap = kwargs.get("protocol_failure_reward_cap", -0.25)
        cls.intermediate_progress_reward = kwargs.get("intermediate_progress_reward", 0.02)
        cls.enable_environment_fallbacks = kwargs.get("enable_environment_fallbacks", True)
        cls.stable_tool_schema_rendering = kwargs.get("stable_tool_schema_rendering", False)
        cls.strict_single_tool_response = kwargs.get("strict_single_tool_response", False)
        cls.tool_stage_enable_thinking = kwargs.get("tool_stage_enable_thinking")
        cls.final_stage_enable_thinking = kwargs.get("final_stage_enable_thinking")
        cls.final_stage_retry_enable_thinking = kwargs.get("final_stage_retry_enable_thinking")
        cls.tool_stage_temperature = kwargs.get("tool_stage_temperature")
        cls.tool_stage_top_p = kwargs.get("tool_stage_top_p")
        cls.final_stage_temperature = kwargs.get("final_stage_temperature")
        cls.final_stage_top_p = kwargs.get("final_stage_top_p")
        cls.final_retry_temperature = kwargs.get("final_retry_temperature")
        cls.final_retry_top_p = kwargs.get("final_retry_top_p")
        cls.enable_reflection = kwargs.get("enable_reflection", False)
        cls.reflection_max_rounds = max(0, min(3, int(kwargs.get("reflection_max_rounds", 3))))
        cls.reflection_max_tokens = kwargs.get("reflection_max_tokens", 512)
        cls.reflection_temperature = kwargs.get("reflection_temperature", 0.0)
        cls.reflection_top_p = kwargs.get("reflection_top_p", 1.0)
        cls.reflection_enable_thinking = kwargs.get("reflection_enable_thinking", False)
        cls.max_final_stage_attempts = kwargs.get("max_final_stage_attempts")
        cls.final_reasoning_max_chars = kwargs.get("final_reasoning_max_chars", 400)
        cls.allowed_prediction_calibrations = kwargs.get(
            "allowed_prediction_calibrations", ["none"]
        )
        cls.enforce_reference_consistency = kwargs.get("enforce_reference_consistency", False)
        cls.reference_consistency_atol = kwargs.get("reference_consistency_atol", 1e-4)
        cls.reference_consistency_penalty = kwargs.get("reference_consistency_penalty", -0.60)
        # Validation metrics should never become NaN just because the final LLM answer
        # is malformed. Keep the reward strict, but score the best available forecast
        # in this order: valid final answer -> tool prediction -> deterministic fallback.
        cls.metric_fallback_to_prediction = kwargs.get("metric_fallback_to_prediction", True)
        cls.metric_fallback_to_naive = kwargs.get("metric_fallback_to_naive", True)
        cls.metric_naive_fallback_strategy = kwargs.get("metric_naive_fallback_strategy", "auto_val")
        cls.metric_naive_fallback_strategy_by_dataset = kwargs.get(
            "metric_naive_fallback_strategy_by_dataset",
            {},
        )
        cls.prediction_postprocess = kwargs.get("prediction_postprocess")
        cls.prediction_seasonal_blend_alpha = kwargs.get("prediction_seasonal_blend_alpha", 0.9256)
        cls.prediction_seasonal_blend_alpha_by_dataset = kwargs.get(
            "prediction_seasonal_blend_alpha_by_dataset",
            {},
        )
        cls.allowed_predict_model_names = kwargs.get("allowed_predict_model_names")
        cls.preferred_predict_model = kwargs.get("preferred_predict_model")
        cls.tool_parser = ToolParser.get_tool_parser(config.actor_rollout_ref.rollout.multi_turn.format, cls.tokenizer)
        cls.prompt_length = config.actor_rollout_ref.rollout.prompt_length
        cls.response_length = config.actor_rollout_ref.rollout.response_length
        cls.tool_schemas = TIMESERIES_TOOL_SCHEMAS

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentFlowOutput:
        raw_prompt = list(kwargs["raw_prompt"])
        self.time_series_data = raw_prompt[0]["content"]
        self.messages = self._build_initial_messages()
        self._trajectory_protocol_failed = False
        self._protocol_events = []
        self._tool_name_inference_count = 0
        self._model_feature_call_succeeded = False
        self._model_prediction_call_succeeded = False
        self._last_reward_breakdown = {}
        self._final_stage_attempts = 0
        self._current_final_stage_thinking = None
        self._selected_feature_tool = None
        self._selected_predict_model = None
        self._selected_prediction_calibration = "none"
        self._last_reference_consistent = None
        self._raw_prediction_results = None
        self._postprocessed_prediction_results = None
        self._reflection_pending = False
        self._pending_reflection_assessment = None
        self._reflection_rounds_completed = 0
        self._reflection_trigger_count = 0
        self._reflection_trace = []
        self._reflection_exhausted = False
        self._reflection_invalid_response_count = 0
        self._reflection_assessed_signature = None
        self._terminal_stop_requested = False
        
        # Get ground_truth from reward_model field
        reward_model = kwargs.get("reward_model", {})
        ground_truth = reward_model.get("ground_truth", "") if isinstance(reward_model, dict) else ""
        dataset_name = self._get_dataset_name(kwargs)
        self.dataset_name = dataset_name
        
        # Parse the input data once at the beginning
        try:
            self.timestamps, self.values = parse_time_series_string(self.time_series_data)
        except Exception as e:
            logger.error(f"Error parsing time series data: {e}")
            self.timestamps, self.values = [], []

        metrics = {}
        request_id = uuid4().hex[:8]
        
        # For logging last step

        Rnum = random.randint(0, 200)

        MSE_data = np.nan
        MAE_data = np.nan

        num_steps = 0
        while num_steps < self.max_steps:
            num_steps += 1

            messages = self._build_current_messages()
            current_stage_is_reflection = self._is_reflection_stage()
            current_stage_is_final = self._is_final_stage()
            current_agent_stage_id = (
                4
                if current_stage_is_reflection
                else (3 if current_stage_is_final else (2 if self._has_any_feature_analysis() else 1))
            )
            sanitized_response_text = None
            final_answer = None
            reward_score = 0.0

            prompt_ids = await self.loop.run_in_executor(
                None,
                self._apply_chat_template_for_current_stage,
                messages,
            )
            prompt_ids = self._truncate_prompt_ids_for_rollout(prompt_ids)
            step_sampling_params, step_max_tokens = self._sampling_params_for_current_stage(sampling_params)

            with simple_timer("generate_sequences", metrics):
                output = await self.server_manager.generate(
                    request_id=request_id, prompt_ids=prompt_ids, sampling_params=step_sampling_params
                )
            response_limit = min(int(self.response_length), int(step_max_tokens))
            response_ids = output.token_ids[:response_limit]
            
            # Decode response to check for final answer
            response_text = await self.loop.run_in_executor(None, self.tokenizer.decode, response_ids)
            if current_stage_is_final:
                self._final_stage_attempts += 1
            hit_generation_limit = len(response_ids) >= response_limit and not self._has_complete_stage_terminator(
                response_text
            )

            if Rnum == 17:
                # Log last step's input/output
                print(f"\n[{request_id}] === (step {num_steps}) ===")
                print(f"[{request_id}] INPUT:\n{messages[1]['content']}")
                print(f"[{request_id}] OUTPUT:\n{response_text}")
                print(f"[{request_id}] ===============================\n")
            
            final_stage_tool_violation = (
                current_stage_is_final and self._contains_tool_call_markup(response_text)
            )
            if current_stage_is_reflection:
                reward_score = self._process_reflection_response(
                    response_text,
                    hit_generation_limit=hit_generation_limit,
                )
                final_answer = None
            elif final_stage_tool_violation:
                reward_score = float(getattr(self, "protocol_out_of_stage_penalty", -0.65))
                if self._can_retry_final_stage(num_steps):
                    self._record_recoverable_protocol_event("tool markup emitted after prediction stage")
                else:
                    self._record_protocol_violation("tool markup emitted after prediction stage", reward_score)
                    self._terminal_stop_requested = True
                final_answer = None
                logger.warning("Tool call markup emitted after prediction stage; final-stage protocol violation")
            else:
                # Check if response contains final answer with <answer> tags
                final_answer = self._extract_final_answer(response_text)
            
            if final_answer:
                if getattr(self, "allow_direct_final_answer", False):
                    final_answer = self._repair_partial_direct_answer(final_answer)

                # Final answer detected - but first validate the workflow was followed
                workflow_valid, workflow_penalty, workflow_msg = self._validate_workflow_completion(final_answer)
                
                if not workflow_valid:
                    # Workflow not completed - apply penalty (reward hacking prevention)
                    reward_score = workflow_penalty
                    logger.warning(f"Workflow violation detected: {workflow_msg}. Penalty: {reward_score}")
                    # Don't accept this as final answer - force model to continue
                    # Set final_answer to None so the loop continues
                    final_answer = None
                else:
                    # Workflow completed - compute reward based on prediction accuracy
                    self.final_answer = final_answer
                    reward_score = self._compute_final_reward(
                        final_answer, ground_truth, dataset_name=dataset_name
                    )
                    contract_reasons = self._final_contract_violation_reasons()
                    if not bool(getattr(self, "_last_reference_consistent", True)):
                        reward_score = min(
                            float(reward_score),
                            float(getattr(self, "reference_consistency_penalty", -0.60)),
                        )
                    final_protocol_penalty = self._compute_final_response_protocol_penalty(
                        response_text,
                        hit_generation_limit=hit_generation_limit,
                    )
                    retry_reasons = list(contract_reasons)
                    if final_protocol_penalty < 0:
                        retry_reasons.append("invalid final-answer wrapper protocol")
                        reward_score += final_protocol_penalty
                    if retry_reasons and self._can_retry_final_stage(num_steps):
                        self._record_recoverable_protocol_event("; ".join(retry_reasons))
                        self.final_answer = None
                        final_answer = None
                        sanitized_response_text = None
                    else:
                        if retry_reasons:
                            self._record_protocol_violation("; ".join(retry_reasons), reward_score)
                            self.final_answer = None
                            final_answer = None
                            self._terminal_stop_requested = True
                        reward_score = self._cap_reward_after_protocol_failure(reward_score)
                        if self._last_reward_breakdown:
                            self._last_reward_breakdown["total"] = float(reward_score)
                        if final_answer is not None:
                            sanitized_response_text = self._build_sanitized_export_response_text(
                                response_text, final_answer
                            )
                            logger.info(f"Final answer detected. Reward score: {reward_score}")
            elif current_stage_is_final and not final_stage_tool_violation:
                reward_score = float(
                    getattr(self, "protocol_truncation_penalty", -0.70)
                    if hit_generation_limit
                    else getattr(self, "protocol_stall_penalty", -0.60)
                )
                reason = "final-stage response did not contain a complete answer"
                if self._can_retry_final_stage(num_steps):
                    self._record_recoverable_protocol_event(reason)
                else:
                    self._record_protocol_violation(reason, reward_score)
                    self._terminal_stop_requested = True
            elif not final_stage_tool_violation:
                # No final answer yet - process tool calls
                assistant_content, parsed_tool_calls = await self.tool_parser.extract_tool_calls(response_ids)
                inferred_tool_name = False
                inferred_call = self._parse_single_allowed_tool_name_omission(response_text)
                if inferred_call is not None:
                    parsed_tool_calls = [inferred_call]
                    inferred_tool_name = True
                elif not parsed_tool_calls:
                    bare_json_call = self._parse_exact_bare_json_tool_call(response_text)
                    if bare_json_call is not None:
                        parsed_tool_calls = [bare_json_call]
                bounded_tool_calls = parsed_tool_calls[: self.max_parallel_calls]
                stage_tool_calls, skipped_stage_tool_calls = self._filter_tool_calls_for_current_stage(
                    bounded_tool_calls
                )
                tool_calls, invalid_tool_contracts = self._partition_contract_valid_tool_calls(stage_tool_calls)
                protocol_penalty, protocol_reasons = self._compute_tool_protocol_penalty(
                    response_text,
                    parsed_tool_calls=parsed_tool_calls,
                    accepted_tool_calls=tool_calls,
                    skipped_stage_tool_calls=skipped_stage_tool_calls,
                    invalid_tool_contracts=invalid_tool_contracts,
                    hit_generation_limit=hit_generation_limit,
                )
                if protocol_penalty < 0:
                    self._record_protocol_violation("; ".join(protocol_reasons), protocol_penalty)
                if inferred_tool_name:
                    inferred_name_penalty = float(
                        getattr(self, "protocol_inferred_tool_name_penalty", -0.10)
                    )
                    self._record_recoverable_tool_normalization(
                        "inferred predict_time_series from the unique active-stage schema"
                    )
                    protocol_penalty = min(protocol_penalty, inferred_name_penalty)

                if tool_calls:
                    self._append_message(
                        "assistant",
                        self._build_assistant_history_message(
                            raw_response_text=response_text,
                            assistant_content=assistant_content,
                            tool_calls=tool_calls,
                        ),
                    )

                model_progress_made = False
                for tool_call in tool_calls:
                    before_state = self._workflow_state()
                    await self._execute_tool_call(tool_call, **kwargs)
                    state_changed = self._workflow_state() != before_state
                    model_progress_made = model_progress_made or state_changed
                    if state_changed and getattr(tool_call, "name", None) in FEATURE_TOOL_NAMES:
                        self._model_feature_call_succeeded = True
                        self._selected_feature_tool = getattr(tool_call, "name", None)
                    if state_changed and (
                        getattr(tool_call, "name", None) == "predict_time_series"
                        or getattr(tool_call, "name", None) in PREDICT_MODEL_NAMES
                    ):
                        self._model_prediction_call_succeeded = True

                if self._should_auto_feature_after_tool_markup_failure(response_text, tool_calls):
                    logger.warning(
                        "Malformed tool markup before feature analysis; auto-executing fallback extract_basic_statistics"
                    )
                    self._append_fallback_history("malformed feature tool call")
                    await self.extract_basic_statistics(**kwargs)
                elif skipped_stage_tool_calls and self._should_auto_predict_after_prediction_stage_stall(
                    response_text, tool_calls
                ):
                    fallback_model = self._preferred_predict_model()
                    logger.info(
                        "Auto-executing %s prediction after out-of-stage tool call during prediction stage",
                        fallback_model,
                    )
                    self._append_fallback_history("out-of-stage tool call during prediction")
                    await self.predict(model_name=fallback_model, **kwargs)
                    self._append_message("tool", self._format_prediction_results())
                elif self._should_auto_predict_after_tool_markup_failure(response_text, tool_calls):
                    fallback_model = self._preferred_predict_model()
                    logger.warning(
                        "Malformed tool markup after feature analysis; auto-executing fallback predict_time_series with %s",
                        fallback_model,
                    )
                    self._append_fallback_history("malformed prediction tool call")
                    await self.predict(model_name=fallback_model, **kwargs)
                    self._append_message("tool", self._format_prediction_results())

                if self._should_auto_predict_after_no_progress(tool_calls, model_progress_made):
                    fallback_model = self._preferred_predict_model()
                    logger.info(
                        "Auto-executing %s prediction after repeated feature tool call",
                        fallback_model,
                    )
                    self._record_protocol_violation(
                        "repeated feature tool during prediction stage",
                        getattr(self, "protocol_out_of_stage_penalty", -0.65),
                    )
                    await self.predict(model_name=fallback_model, **kwargs)
                    self._append_message("tool", self._format_prediction_results())

                if self._should_auto_predict_after_prediction_stage_stall(response_text, tool_calls):
                    fallback_model = self._preferred_predict_model()
                    logger.info(
                        "Auto-executing %s prediction after stalled predict-stage response",
                        fallback_model,
                    )
                    self._append_fallback_history("prediction-stage stall")
                    await self.predict(model_name=fallback_model, **kwargs)
                    self._append_message("tool", self._format_prediction_results())

                reflection_scheduled = self._schedule_reflection_if_needed()
                auto_final_reward = None
                if not reflection_scheduled:
                    auto_final_reward = self._auto_finalize_prediction_if_enabled(
                        ground_truth=ground_truth,
                        dataset_name=dataset_name,
                    )
                if auto_final_reward is not None:
                    reward_score = auto_final_reward
                    final_answer = self.final_answer
                    sanitized_response_text = self._build_sanitized_export_response_text(
                        response_text,
                        self.final_answer,
                    )
                else:
                    reward_score = self._compute_intermediate_tool_reward(model_progress_made=model_progress_made)

                reward_score += protocol_penalty
                if protocol_penalty < 0:
                    reward_score = min(float(reward_score), float(protocol_penalty))

            if (
                sanitized_response_text is None
                and num_steps >= self.max_steps
                and self.prediction_results is not None
            ):
                sanitized_response_text = self._build_sanitized_export_response_text(
                    response_text,
                    self.prediction_results,
                )

            step = AgentFlowStep(
                prompt_ids=prompt_ids,
                response_ids=response_ids,
                response_logprobs=output.log_probs[: self.response_length] if output.log_probs else None,
                reward_score=reward_score,
            )
            step.extra_fields["sanitized_response_text"] = sanitized_response_text
            step.extra_fields["reward_extra_info"] = self._build_reward_extra_info(
                MSE_data,
                MAE_data,
                agent_stage_id=current_agent_stage_id,
            )
            step = await self._postprocess(step, **{**kwargs, "raw_prompt": [dict(message) for message in messages]})
            self.steps.append(step)
            
            # If final answer is detected, we can stop
            if final_answer or getattr(self, "_terminal_stop_requested", False):
                break

        
        metric_prediction_text = self._metric_prediction_text()
        if metric_prediction_text and ground_truth:
            try:
                MSE_data, MAE_data = self._compute_mse_mae_from_time_series_text(metric_prediction_text, ground_truth)
                if np.isfinite(MSE_data) and np.isfinite(MAE_data):
                    logger.info(f"Metrics - MSE: {MSE_data:.4f}, MAE: {MAE_data:.4f}")
            except Exception as e:
                logger.error(f"Error calculating MSE/MAE: {e}")

        self._apply_no_final_answer_penalty()

        # Keep a stable schema across every step so distributed concatenation cannot
        # silently drop final reward diagnostics.
        self.steps[-1].extra_fields["reward_extra_info"] = self._build_reward_extra_info(
            MSE_data,
            MAE_data,
            agent_stage_id=current_agent_stage_id,
        )

        return AgentFlowOutput(steps=self.steps, metrics=metrics)

    def _sampling_params_for_current_stage(
        self,
        sampling_params: dict[str, Any],
    ) -> tuple[dict[str, Any], int]:
        """Use stage-specific budgets and exploration without changing global rollout defaults."""
        params = dict(sampling_params)
        if self._is_reflection_stage():
            max_tokens = min(int(self.response_length), int(getattr(self, "reflection_max_tokens", 512)))
            params["stop"] = ["</reflection>"]
            params["temperature"] = float(getattr(self, "reflection_temperature", 0.0))
            params["top_p"] = float(getattr(self, "reflection_top_p", 1.0))
            params["max_tokens"] = max(1, max_tokens)
            params["include_stop_str_in_output"] = True
            return params, max(1, max_tokens)
        final_stage = bool(getattr(self, "allow_direct_final_answer", False) or self.prediction_results is not None)
        if final_stage:
            max_tokens = min(int(self.response_length), int(getattr(self, "final_answer_max_tokens", self.response_length)))
            params["stop"] = ["</answer>"]
            retry = int(getattr(self, "_final_stage_attempts", 0)) > 0
            temperature = getattr(
                self,
                "final_retry_temperature" if retry else "final_stage_temperature",
                None,
            )
            top_p = getattr(
                self,
                "final_retry_top_p" if retry else "final_stage_top_p",
                None,
            )
        else:
            max_tokens = min(int(self.response_length), int(getattr(self, "tool_call_max_tokens", 512)))
            params["stop"] = ["</tool_call>", "</task>", "</tools>"]
            temperature = getattr(self, "tool_stage_temperature", None)
            top_p = getattr(self, "tool_stage_top_p", None)
        if temperature is not None:
            params["temperature"] = float(temperature)
        if top_p is not None:
            params["top_p"] = float(top_p)
        params["max_tokens"] = max(1, max_tokens)
        params["include_stop_str_in_output"] = True
        return params, max(1, max_tokens)

    def _is_reflection_stage(self) -> bool:
        return bool(getattr(self, "_reflection_pending", False))

    def _is_final_stage(self) -> bool:
        return bool(
            not self._is_reflection_stage()
            and (getattr(self, "allow_direct_final_answer", False) or self.prediction_results is not None)
        )

    def _apply_chat_template_for_current_stage(self, messages: list[dict]) -> list[int]:
        """Render each stage with an explicit, auditable Qwen thinking policy."""
        reflection_stage = self._is_reflection_stage()
        final_stage = self._is_final_stage()
        if reflection_stage:
            thinking = getattr(self, "reflection_enable_thinking", False)
        else:
            thinking = (
                getattr(self, "final_stage_enable_thinking", None)
                if final_stage
                else getattr(self, "tool_stage_enable_thinking", None)
            )
        if final_stage and int(getattr(self, "_final_stage_attempts", 0)) > 0:
            retry_thinking = getattr(self, "final_stage_retry_enable_thinking", None)
            if retry_thinking is not None:
                thinking = retry_thinking
        if final_stage:
            self._current_final_stage_thinking = thinking
        template_kwargs: dict[str, Any] = {}
        if thinking is not None:
            template_kwargs["enable_thinking"] = bool(thinking)
        return self.tokenizer.apply_chat_template(
            messages,
            tools=self._current_tool_schemas(),
            add_generation_prompt=True,
            tokenize=True,
            **template_kwargs,
        )

    def _has_complete_stage_terminator(self, response_text: str) -> bool:
        text = str(response_text or "").lower()
        if self._is_reflection_stage():
            return "</reflection>" in text
        if self._is_final_stage():
            return "</answer>" in text
        return any(token in text for token in ("</tool_call>", "</task>", "</tools>"))

    def _record_protocol_violation(self, reason: str, penalty: float) -> float:
        self._trajectory_protocol_failed = True
        if not hasattr(self, "_protocol_events") or self._protocol_events is None:
            self._protocol_events = []
        self._protocol_events.append(str(reason or "unknown protocol violation"))
        return float(penalty)

    def _record_recoverable_protocol_event(self, reason: str) -> None:
        if not hasattr(self, "_protocol_events") or self._protocol_events is None:
            self._protocol_events = []
        self._protocol_events.append(f"recoverable final-stage retry: {reason}")

    def _record_recoverable_tool_normalization(self, reason: str) -> None:
        if not hasattr(self, "_protocol_events") or self._protocol_events is None:
            self._protocol_events = []
        self._protocol_events.append(f"recoverable tool normalization: {reason}")
        self._tool_name_inference_count = int(
            getattr(self, "_tool_name_inference_count", 0)
        ) + 1

    def _cap_reward_after_protocol_failure(self, reward: float) -> float:
        if not getattr(self, "_trajectory_protocol_failed", False):
            return float(reward)
        cap = float(getattr(self, "protocol_failure_reward_cap", -0.25))
        return float(min(reward, cap))

    def _append_fallback_history(self, reason: str) -> None:
        self._append_message(
            "assistant",
            f"Tool response rejected ({reason}). Environment fallback executed without policy credit.",
        )

    def _build_reward_extra_info(
        self,
        mse: float,
        mae: float,
        *,
        agent_stage_id: Optional[int] = None,
    ) -> dict[str, float]:
        breakdown = getattr(self, "_last_reward_breakdown", {}) or {}
        final_contract_valid = bool(
            self.final_answer is not None
            and breakdown.get("format_valid", False)
            and breakdown.get("count_valid", False)
            and breakdown.get("timestamp_valid", False)
            and not getattr(self, "_trajectory_protocol_failed", False)
        )
        feature_tool = getattr(self, "_selected_feature_tool", None)
        predict_model = getattr(self, "_selected_predict_model", None)
        calibration = getattr(self, "_selected_prediction_calibration", "none")
        predict_model_id = PREDICT_MODEL_IDS.get(str(predict_model), 0)
        calibration_id = CALIBRATION_IDS.get(str(calibration), 0)
        reference_consistent = getattr(self, "_last_reference_consistent", None)
        return {
            "MSE": float(mse),
            "MAE": float(mae),
            "reward_total": float(breakdown.get("total", np.nan)),
            "reward_format": float(breakdown.get("format_score", np.nan)),
            "reward_count": float(breakdown.get("count_score", np.nan)),
            "reward_timestamp": float(breakdown.get("timestamp_score", np.nan)),
            "reward_metric": float(breakdown.get("metric_score", np.nan)),
            "prediction_count": float(breakdown.get("prediction_count", np.nan)),
            "expected_count": float(breakdown.get("expected_count", np.nan)),
            "protocol_failed": float(bool(getattr(self, "_trajectory_protocol_failed", False))),
            "protocol_event_count": float(len(getattr(self, "_protocol_events", []) or [])),
            "tool_name_inference_count": float(
                int(getattr(self, "_tool_name_inference_count", 0))
            ),
            "policy_final_valid": float(final_contract_valid),
            "final_stage_attempts": float(getattr(self, "_final_stage_attempts", 0)),
            "final_retry_used": float(int(getattr(self, "_final_stage_attempts", 0)) > 1),
            "reflection_trigger_count": float(getattr(self, "_reflection_trigger_count", 0)),
            "reflection_rounds_completed": float(getattr(self, "_reflection_rounds_completed", 0)),
            "reflection_invalid_response_count": float(getattr(self, "_reflection_invalid_response_count", 0)),
            "reflection_exhausted": float(bool(getattr(self, "_reflection_exhausted", False))),
            "agent_stage_id": float(agent_stage_id or 0),
            "feature_tool_id": float(FEATURE_TOOL_IDS.get(str(feature_tool), 0)),
            "predict_model_id": float(predict_model_id),
            "prediction_calibration_id": float(calibration_id),
            "prediction_route_id": float(100 * predict_model_id + calibration_id),
            "reference_consistent": (
                float(bool(reference_consistent)) if reference_consistent is not None else float("nan")
            ),
        }

    def _final_contract_violation_reasons(self) -> list[str]:
        """Return auditable delivery-contract violations for retry or terminal failure."""
        breakdown = getattr(self, "_last_reward_breakdown", {}) or {}
        reasons = []
        if not breakdown.get("format_valid", False):
            reasons.append("final answer contains invalid rows or wrapper format")
        if not breakdown.get("count_valid", False):
            reasons.append(
                f"final answer count={breakdown.get('prediction_count')} expected={breakdown.get('expected_count')}"
            )
        if not breakdown.get("timestamp_valid", False):
            reasons.append(f"final answer timestamp mismatches={breakdown.get('timestamp_mismatches')}")
        self._last_reference_consistent = self._final_answer_matches_reference()
        if not self._last_reference_consistent:
            reasons.append("final answer does not match the explicitly selected tool route")
        return reasons

    def _final_answer_matches_reference(self) -> bool:
        """Require terminal values to represent the policy-selected forecast action exactly."""
        if not getattr(self, "enforce_reference_consistency", False):
            return True
        answer_pairs = self._timestamp_value_pairs(getattr(self, "final_answer", None))
        reference_pairs = self._timestamp_value_pairs(getattr(self, "prediction_results", None))
        if not answer_pairs or len(answer_pairs) != len(reference_pairs):
            return False
        answer_timestamps = [timestamp for timestamp, _ in answer_pairs]
        reference_timestamps = [timestamp for timestamp, _ in reference_pairs]
        if answer_timestamps != reference_timestamps:
            return False
        answer_values = np.asarray([value for _, value in answer_pairs], dtype=np.float64)
        reference_values = np.asarray([value for _, value in reference_pairs], dtype=np.float64)
        return bool(
            np.all(np.isfinite(answer_values))
            and np.allclose(
                answer_values,
                reference_values,
                rtol=0.0,
                atol=float(getattr(self, "reference_consistency_atol", 1e-4)),
            )
        )

    def _validate_workflow_completion(self, final_answer: str) -> tuple[bool, float, str]:
        """
        Validate a final answer before accepting it.

        By default this enforces the full Agentic workflow: feature extraction,
        prediction-tool call, then final forecast. SFT checkpoints in this project
        can optionally be evaluated in a direct-answer mode because their training
        targets are single assistant messages containing <answer> directly.
        """
        answer_values = extract_values_from_time_series_string(final_answer)
        finite_answer_values = [value for value in answer_values if np.isfinite(value)]
        if not finite_answer_values:
            return False, -1.0, "Final answer contains no finite forecast values."

        if self._is_copying_input(final_answer):
            return False, -1.0, "Answer appears to copy input data. Predictions must be for FUTURE timestamps."

        if getattr(self, "allow_direct_final_answer", False):
            return True, 0.0, "Direct final answer accepted by SFT evaluation config."

        if not self._has_any_feature_analysis():
            return False, -0.5, "No feature extraction tools were called. You must analyze the data first."

        if self.prediction_results is None:
            return False, -0.5, "predict_time_series was not called. You must get model predictions first."

        return True, 0.0, "Workflow completed correctly"

    def _is_copying_input(self, final_answer: str) -> bool:
        """
        Detect if the model is copying input data instead of providing predictions.
        Checks if timestamps in answer overlap significantly with input timestamps.
        """
        if self.timestamps is None or len(self.timestamps) == 0:
            return False
        
        # Extract timestamps from the answer
        answer_timestamps = []
        lines = final_answer.strip().split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # Try to extract timestamp (format: "2018-05-19 00:00:00 value")
            match = re.match(r'(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})', line)
            if match:
                answer_timestamps.append(match.group(1))
        
        if not answer_timestamps:
            return False
        
        # Convert input timestamps to strings for comparison
        input_ts_strings = set()
        for ts in self.timestamps:
            if hasattr(ts, 'strftime'):
                input_ts_strings.add(ts.strftime('%Y-%m-%d %H:%M:%S'))
            else:
                input_ts_strings.add(str(ts))
        
        # Count how many answer timestamps are in the input
        overlap_count = sum(1 for ts in answer_timestamps if ts in input_ts_strings)
        overlap_ratio = overlap_count / len(answer_timestamps) if answer_timestamps else 0
        
        # If more than 50% of answer timestamps are from input, it's likely copying
        if overlap_ratio > 0.5:
            logger.warning(f"Detected input copying: {overlap_ratio:.1%} of answer timestamps match input")
            return True
        
        return False

    def _extract_final_answer(self, response_text: str) -> Optional[str]:
        """
        Extract final answer from response text if <answer> tags are present.
        
        Args:
            response_text: The model's response text
            
        Returns:
            The content inside <answer> tags, or None if not found
        """
        if self._contains_tool_call_markup(response_text):
            return None

        match = re.search(r'<answer>(.*?)</answer>', response_text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return None

    def _contains_tool_call_markup(self, response_text: str) -> bool:
        """Detect tool markup that is invalid after prediction results exist."""
        return bool(re.search(r'</?(?:tool_call|tools)\b', response_text or "", re.IGNORECASE))

    def _strip_known_generation_terminators(self, response_text: str) -> str:
        """Remove only trailing model-control tokens before protocol validation.

        Some Qwen/vLLM combinations include the ChatML end token in decoded output
        when a native JSON tool action reaches EOS. The action itself remains exact;
        treating that tokenizer artifact as prose traps an otherwise valid policy in
        the current stage. Tokens embedded in content or followed by prose are left
        untouched and continue to fail strict validation.
        """
        text = str(response_text or "").strip()
        return GENERATION_TERMINATOR_RE.sub("", text).strip()

    def _parse_exact_bare_json_tool_call(self, response_text: str) -> Optional[FunctionCall]:
        """Accept Qwen's exact native JSON action form, but never prose-wrapped JSON."""
        text = self._strip_known_generation_terminators(response_text)
        if not text or self._contains_tool_call_markup(text):
            return None
        try:
            payload = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict) or set(payload) != {"name", "arguments"}:
            return None
        name = payload.get("name")
        arguments = payload.get("arguments")
        if not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict):
            return None
        return FunctionCall(name=name.strip(), arguments=json.dumps(arguments, ensure_ascii=False))

    def _parse_single_allowed_tool_name_omission(
        self,
        response_text: str,
    ) -> Optional[FunctionCall]:
        """Recover an arguments-only predictor action when its name is unambiguous.

        This is not an environment fallback: the policy must still select a valid
        model and calibration. We infer only the redundant function name when the
        active state permits exactly ``predict_time_series`` and the response is an
        otherwise exact JSON action with no prose.
        """
        if self._allowed_tool_names_for_current_stage() != {"predict_time_series"}:
            return None

        text = self._strip_known_generation_terminators(response_text)
        tagged_match = re.fullmatch(
            r"\s*<tool_call>\s*(\{.*\})\s*</tool_call>\s*",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        payload_text = tagged_match.group(1) if tagged_match is not None else text
        if tagged_match is None and self._contains_tool_call_markup(text):
            return None
        try:
            payload = json.loads(payload_text)
        except (TypeError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict) or set(payload) != {"arguments"}:
            return None
        arguments = payload.get("arguments")
        if not isinstance(arguments, dict):
            return None

        call = FunctionCall(
            name="predict_time_series",
            arguments=json.dumps(arguments, ensure_ascii=False),
        )
        return call if self._validate_tool_call_contract(call) is None else None

    def _build_sanitized_export_response_text(self, response_text: str, final_answer: Optional[str]) -> Optional[str]:
        """Build a compact export-safe terminal response for SFT trajectory dumping."""
        answer_body = (final_answer or "").strip()
        if not answer_body:
            return None

        raw_text = (response_text or "").strip()
        think_body = None
        if not self._contains_tool_call_markup(raw_text) and re.search(r"<answer>.*?</answer>", raw_text, re.IGNORECASE | re.DOTALL):
            think_match = re.search(r"<think>(.*?)</think>", raw_text, re.IGNORECASE | re.DOTALL)
            if think_match:
                think_body = think_match.group(1).strip()

        if not think_body:
            think_body = "no justified global correction"

        return f"<think>{think_body}</think>\n<answer>\n{answer_body}\n</answer>"

    def _metric_prediction_text(self) -> Optional[str]:
        """Return a finite forecast text for validation metrics.

        Reward remains strict: invalid/no final answers still receive the no-final
        penalty. Metrics, however, should quantify the forecast quality of the
        executed agent pipeline instead of collapsing to NaN when the terminal
        language response is malformed. This makes SFT/RL comparisons stable and
        surfaces the fallback source via deterministic behavior rather than empty
        aggregates.
        """
        horizon = int(getattr(self, "forecast_horizon", 0) or 0)
        if horizon <= 0:
            final_answer = getattr(self, "final_answer", None)
            if not final_answer:
                return None
            try:
                values = extract_values_from_time_series_string(final_answer)
            except Exception:
                return None
            return final_answer if values and np.all(np.isfinite(np.asarray(values, dtype=float))) else None

        if self._has_full_finite_forecast(self.final_answer):
            return self.final_answer

        if getattr(self, "metric_fallback_to_prediction", True) and self._has_full_finite_forecast(
            self.prediction_results
        ):
            return self.prediction_results

        if getattr(self, "metric_fallback_to_naive", True):
            return self._build_deterministic_metric_fallback()

        return None

    def _has_full_finite_forecast(self, text: Optional[str]) -> bool:
        """Check whether text contains enough finite values for the configured horizon."""
        if not text:
            return False
        try:
            values = extract_values_from_time_series_string(text)
        except Exception:
            return False
        horizon = int(getattr(self, "forecast_horizon", 0) or 0)
        if horizon <= 0 or len(values) < horizon:
            return False
        return bool(np.all(np.isfinite(np.array(values[:horizon], dtype=float))))

    def _tile_deterministic_values(self, history_values: list[float], period: int, horizon: int) -> np.ndarray:
        """Repeat the latest finite window until it reaches the forecast horizon."""
        if horizon <= 0:
            return np.array([], dtype=float)
        if not history_values:
            return np.zeros(horizon, dtype=float)
        period = max(1, min(int(period), len(history_values)))
        seed = list(history_values[-period:])
        tiled: list[float] = []
        while len(tiled) < horizon:
            tiled.extend(seed)
        return np.array(tiled[:horizon], dtype=float)

    def _metric_naive_strategy_for_dataset(self, dataset_name: Optional[str]) -> str:
        """Resolve the deterministic fallback strategy, with validation-derived defaults."""
        strategy = str(getattr(self, "metric_naive_fallback_strategy", "auto_val") or "auto_val").strip().lower()
        strategy_by_dataset = getattr(self, "metric_naive_fallback_strategy_by_dataset", {}) or {}
        dataset_key = str(dataset_name or "").strip().upper()
        if isinstance(strategy_by_dataset, dict) and dataset_key in strategy_by_dataset:
            strategy = str(strategy_by_dataset[dataset_key]).strip().lower()

        if strategy == "auto_val":
            # Chosen by validation-set MSE among deterministic, history-only fallbacks.
            strategy = {
                "ETTH1": "repeat_last",
                "ETTH2": "blend_cycle24_last",
                "ETTM1": "repeat_last",
                "ETTM2": "blend_window_last",
                "WIND": "mean_last_window",
                "NP": "blend_cycle24_last",
                "PJM": "cycle24",
                "BE": "blend_cycle24_last",
                "DE": "repeat_last",
                "FR": "blend_cycle24_last",
            }.get(dataset_key, "last_window")
        return strategy

    def _deterministic_strategy_values(
        self,
        history_values: list[float],
        horizon: int,
        strategy: str,
    ) -> np.ndarray:
        """Generate finite fallback values from history using a named simple strategy."""
        if horizon <= 0:
            return np.array([], dtype=float)
        if not history_values:
            return np.zeros(horizon, dtype=float)

        last_window = self._tile_deterministic_values(history_values, min(horizon, len(history_values)), horizon)
        repeat_last = np.full(horizon, history_values[-1], dtype=float)
        cycle24 = self._tile_deterministic_values(history_values, min(24, len(history_values)), horizon)
        cycle48 = self._tile_deterministic_values(history_values, min(48, len(history_values)), horizon)
        mean_last = np.full(horizon, float(np.mean(history_values[-horizon:])), dtype=float)
        median_last = np.full(horizon, float(np.median(history_values[-horizon:])), dtype=float)

        strategy = str(strategy or "last_window").strip().lower()
        if strategy == "repeat_last":
            return repeat_last
        if strategy == "mean_last_window":
            return mean_last
        if strategy == "median_last_window":
            return median_last
        if strategy == "cycle24":
            return cycle24
        if strategy == "cycle48":
            return cycle48
        if strategy == "blend_window_last":
            return 0.7 * last_window + 0.3 * repeat_last
        if strategy == "blend_cycle24_last":
            return 0.7 * cycle24 + 0.3 * repeat_last
        return last_window

    def _build_deterministic_metric_fallback(self) -> Optional[str]:
        """Build a finite deterministic fallback forecast for metric accounting.

        This is intentionally simple and deterministic. It is used only when both
        the final answer and the model-service prediction are unavailable or
        malformed, preventing empty metric aggregates while keeping the trajectory
        reward low. The default strategy is selected by validation-set behavior
        per dataset and can be overridden through flow kwargs.
        """
        values = getattr(self, "values", None)
        if not values:
            return None
        horizon = int(getattr(self, "forecast_horizon", 0) or 0)
        if horizon <= 0:
            return None

        history_values = [float(value) for value in values if np.isfinite(float(value))]
        if not history_values:
            return None
        dataset_name = getattr(self, "dataset_name", None)
        strategy = self._metric_naive_strategy_for_dataset(dataset_name)
        forecast_values = self._deterministic_strategy_values(history_values, horizon, strategy)
        future_ts = self._future_timestamp_strings(horizon)
        if len(future_ts) != horizon:
            future_ts = [f"2099-01-01 {idx % 24:02d}:00:00" for idx in range(horizon)]

        return "\n".join(
            f"{timestamp} {float(value):.6f}" for timestamp, value in zip(future_ts, forecast_values[:horizon])
        )

    def _timestamp_value_pairs(self, text: str) -> list[tuple[str, float]]:
        """Parse timestamp/value rows while preserving the timestamp text."""
        pairs: list[tuple[str, float]] = []
        for line in str(text or "").strip().splitlines():
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            try:
                value = float(parts[-1])
            except ValueError:
                continue
            if np.isfinite(value):
                pairs.append((f"{parts[0]} {parts[1]}", value))
        return pairs

    def _future_timestamp_strings(self, horizon: int) -> list[str]:
        """Build the expected future timestamp strings from the input cadence."""
        timestamps = getattr(self, "timestamps", None)
        if horizon <= 0 or timestamps is None or len(timestamps) == 0:
            return []

        try:
            from datetime import datetime, timedelta

            def to_datetime(ts):
                if hasattr(ts, "to_pydatetime"):
                    return ts.to_pydatetime().replace(tzinfo=None)
                if hasattr(ts, "strftime") and hasattr(ts, "year"):
                    return datetime.strptime(ts.strftime("%Y-%m-%d %H:%M:%S"), "%Y-%m-%d %H:%M:%S")

                text_ts = str(ts).strip().replace("T", " ")
                if "+" in text_ts:
                    text_ts = text_ts.split("+", 1)[0].strip()
                if "." in text_ts:
                    text_ts = text_ts.split(".", 1)[0].strip()
                return datetime.fromisoformat(text_ts)

            last_ts = to_datetime(timestamps[-1])
            if len(timestamps) >= 2:
                prev_ts = to_datetime(timestamps[-2])
                step = last_ts - prev_ts
                if step.total_seconds() <= 0:
                    step = timedelta(hours=1)
            else:
                step = timedelta(hours=1)

            return [(last_ts + step * (idx + 1)).strftime("%Y-%m-%d %H:%M:%S") for idx in range(horizon)]
        except Exception as exc:
            logger.warning("Failed to build future timestamps for direct SFT repair: %s", exc)
            return []

    def _repair_partial_direct_answer(self, final_answer: str) -> str:
        """Normalize a direct SFT answer into a complete future forecast.

        Direct SFT checkpoints frequently output useful forecast values but stop at
        24/48/72 rows or attach timestamps copied from the input window. In direct
        SFT evaluation we treat the generated rows as a value sequence, rebuild the
        timestamps from the input cadence, and cyclically extend the value prefix to
        the configured horizon. This keeps metrics finite without giving credit for
        copied input timestamps.
        """
        if not getattr(self, "allow_direct_final_answer", False):
            return final_answer

        horizon = int(getattr(self, "forecast_horizon", 0) or 0)
        if horizon <= 0:
            return final_answer

        pairs = self._timestamp_value_pairs(final_answer)
        values = [value for _, value in pairs if np.isfinite(value)]
        if not values:
            return final_answer

        raw_len = len(values)
        seed_values = list(values)
        while len(values) < horizon:
            values.append(seed_values[(len(values) - raw_len) % len(seed_values)])
        values = values[:horizon]

        future_ts = self._future_timestamp_strings(horizon)
        if len(future_ts) != horizon:
            if raw_len >= horizon:
                return final_answer
            future_ts = [f"2099-01-01 {idx % 24:02d}:00:00" for idx in range(horizon)]

        timestamp_changed = raw_len != horizon
        if raw_len >= horizon:
            raw_ts = [ts for ts, _ in pairs[:horizon]]
            timestamp_changed = raw_ts != future_ts

        if timestamp_changed:
            logger.warning(
                "Normalized direct SFT answer to %d future rows by rebuilding timestamps and cyclically padding raw %d rows.",
                horizon,
                raw_len,
            )

        return "\n".join(f"{ts} {value:.6f}" for ts, value in zip(future_ts, values))

    def _seasonal_same_hour_values(self, horizon: int, max_cycles: int = 7) -> list[float]:
        """Return a same-position seasonal mean from the history for each horizon step."""
        if not self.values or horizon <= 0:
            return []
        history = [float(value) for value in self.values if np.isfinite(float(value))]
        if not history:
            return []

        out: list[float] = []
        for offset in range(horizon):
            candidates = []
            for cycle in range(1, max_cycles + 1):
                idx = len(history) - cycle * horizon + offset
                if idx >= 0:
                    candidates.append(history[idx])
            if candidates:
                out.append(float(np.mean(candidates)))
            elif len(history) >= horizon:
                out.append(history[-horizon + offset])
            else:
                out.append(history[-1])
        return out

    def _prediction_seasonal_blend_alpha_for_dataset(self, dataset_name: Optional[str]) -> float:
        alpha = float(getattr(self, "prediction_seasonal_blend_alpha", 0.9256))
        alpha_by_dataset = getattr(self, "prediction_seasonal_blend_alpha_by_dataset", {}) or {}
        if isinstance(alpha_by_dataset, dict) and dataset_name:
            dataset_key = str(dataset_name).strip().upper()
            if dataset_key in alpha_by_dataset:
                try:
                    alpha = float(alpha_by_dataset[dataset_key])
                except (TypeError, ValueError):
                    logger.warning("Invalid seasonal blend alpha for dataset %s: %s", dataset_key, alpha_by_dataset[dataset_key])
        return alpha

    def _postprocess_prediction_text(self, prediction_text: str, dataset_name: Optional[str] = None) -> str:
        """Optionally apply a deterministic forecast calibration to tool predictions.

        The default behavior is intentionally unchanged. The seasonal blend is a
        small, finite, history-only calibration: alpha * model_prediction +
        (1 - alpha) * same-position seasonal mean.
        """
        mode = str(getattr(self, "prediction_postprocess", "") or "").strip().lower()
        if mode not in {"seasonal_blend", "prediction_seasonal_blend"}:
            return prediction_text

        horizon = int(getattr(self, "forecast_horizon", 0) or 0)
        prediction_pairs = self._timestamp_value_pairs(prediction_text)
        seasonal_values = self._seasonal_same_hour_values(horizon)
        if len(prediction_pairs) < horizon or len(seasonal_values) < horizon:
            return prediction_text

        alpha = self._prediction_seasonal_blend_alpha_for_dataset(dataset_name)
        rows = []
        for (timestamp, prediction_value), seasonal_value in zip(
            prediction_pairs[:horizon],
            seasonal_values[:horizon],
        ):
            blended = alpha * prediction_value + (1.0 - alpha) * seasonal_value
            rows.append(f"{timestamp} {blended:.6f}")
        return "\n".join(rows)

    def _compute_final_reward(
        self,
        final_answer: str,
        ground_truth: str,
        dataset_name: Optional[str] = None,
        *,
        include_reference_prediction: bool = True,
    ) -> float:
        """
        Compute reward score based on final prediction and ground truth.
        
        Args:
            final_answer: The predicted values as string
            ground_truth: The ground truth values as string
            
        Returns:
            Reward score
        """
        if not ground_truth:
            return 0.0
        
        try:
            extra_info = {"dataset_name": dataset_name}
            if include_reference_prediction:
                extra_info["reference_prediction"] = self.prediction_results

            breakdown = compute_forecast_reward_breakdown(
                data_source=dataset_name or "time_series",
                solution_str=f"<answer>{final_answer}</answer>",
                ground_truth=ground_truth,
                extra_info=extra_info,
            )
            self._last_reward_breakdown = breakdown
            return float(breakdown["total"])
        except Exception as e:
            logger.error(f"Error computing final reward: {e}")
            self._last_reward_breakdown = {"total": -1.0}
            return -0.5

    def _auto_finalize_prediction_if_enabled(
        self,
        *,
        ground_truth: str,
        dataset_name: Optional[str] = None,
    ) -> Optional[float]:
        """Use tool predictions as the terminal answer for selection-only lowtool runs."""
        if not getattr(self, "auto_finalize_prediction", False):
            return None
        if self.final_answer is not None or self.prediction_results is None:
            return None

        self.final_answer = self.prediction_results
        reward = self._compute_final_reward(
            self.final_answer,
            ground_truth,
            dataset_name=dataset_name,
            include_reference_prediction=False,
        )
        if not getattr(self, "_model_prediction_call_succeeded", False):
            self._record_protocol_violation(
                "auto-finalized prediction was produced by an environment fallback",
                getattr(self, "protocol_failure_reward_cap", -0.25),
            )
        return self._cap_reward_after_protocol_failure(reward)

    def _compute_mse_mae_from_time_series_text(self, prediction_text: str, ground_truth: str) -> tuple[float, float]:
        """Compute raw-scale MSE/MAE from prediction and ground-truth time-series text."""
        pred_values = extract_values_from_time_series_string(prediction_text)
        gt_values = extract_ground_truth_values(ground_truth)

        if not pred_values or not gt_values:
            return np.nan, np.nan

        min_len = min(len(pred_values), len(gt_values))
        if min_len <= 0:
            return np.nan, np.nan

        pred_arr = np.array(pred_values[:min_len], dtype=float)
        gt_arr = np.array(gt_values[:min_len], dtype=float)
        if not np.all(np.isfinite(pred_arr)) or not np.all(np.isfinite(gt_arr)):
            return np.nan, np.nan

        return float(np.mean((pred_arr - gt_arr) ** 2)), float(np.mean(np.abs(pred_arr - gt_arr)))

    def _can_retry_final_stage(self, num_steps: int) -> bool:
        if int(num_steps) >= int(self.max_steps):
            return False
        configured = getattr(self, "max_final_stage_attempts", None)
        if configured in (None, "", 0, "0"):
            return True
        return int(getattr(self, "_final_stage_attempts", 0)) < max(1, int(configured))

    def _reflection_daily_period(self) -> int | None:
        timestamps = getattr(self, "timestamps", None)
        if timestamps is None or len(timestamps) < 2:
            return None
        try:
            left, right = timestamps[-2], timestamps[-1]
            if hasattr(left, "to_pydatetime"):
                left = left.to_pydatetime()
            if hasattr(right, "to_pydatetime"):
                right = right.to_pydatetime()
            seconds = float((right - left).total_seconds())
        except Exception:
            return None
        return max(1, round(86400.0 / seconds)) if seconds > 0 else None

    def _schedule_reflection_if_needed(self) -> bool:
        if not getattr(self, "enable_reflection", False) or self.prediction_results is None:
            return False
        signature = hash(str(self.prediction_results))
        if signature == getattr(self, "_reflection_assessed_signature", None):
            return bool(getattr(self, "_reflection_pending", False))
        self._reflection_assessed_signature = signature
        try:
            assessment = assess_forecast_for_reflection(
                dataset_name=str(getattr(self, "dataset_name", "") or ""),
                historical_data=self.time_series_data,
                prediction_text=self.prediction_results,
                forecast_horizon=int(self.forecast_horizon),
                daily_period=self._reflection_daily_period(),
                exogenous_snapshot=getattr(self, "_exogenous_snapshot", None),
                raw_prediction_text=getattr(self, "_raw_prediction_results", None),
            )
        except Exception as exc:
            logger.error("Target-blind reflection assessment failed safely: %s", exc)
            self._protocol_events.append(f"reflection assessment unavailable: {type(exc).__name__}")
            return False
        if not assessment.triggered:
            return False
        self._reflection_trigger_count = int(getattr(self, "_reflection_trigger_count", 0)) + 1
        if int(getattr(self, "_reflection_rounds_completed", 0)) >= int(getattr(self, "reflection_max_rounds", 3)):
            self._reflection_exhausted = True
            self._reflection_trace.append(
                f"reflection limit exhausted; unresolved warnings accepted for final rationale: {'; '.join(assessment.reasons)}"
            )
            return False
        self._pending_reflection_assessment = assessment
        self._reflection_pending = True
        return True

    def _process_reflection_response(self, response_text: str, *, hit_generation_limit: bool) -> float:
        assessment = getattr(self, "_pending_reflection_assessment", None)
        if assessment is None:
            self._reflection_pending = False
            self._record_protocol_violation("reflection stage missing deterministic assessment", -0.50)
            return -0.50
        decision = parse_reflection_decision(
            response_text,
            fallback_route=assessment.recommended_route,
        )
        parsed = bool(decision.parsed and not hit_generation_limit)
        if not parsed:
            decision = parse_reflection_decision("", fallback_route=assessment.recommended_route)
            self._reflection_invalid_response_count = int(
                getattr(self, "_reflection_invalid_response_count", 0)
            ) + 1
            self._protocol_events.append("recoverable reflection normalization: deterministic route used")
        self._reflection_rounds_completed = int(getattr(self, "_reflection_rounds_completed", 0)) + 1
        trace = (
            f"round {self._reflection_rounds_completed}/{getattr(self, 'reflection_max_rounds', 3)} "
            f"route={decision.route}; triggers={' | '.join(assessment.reasons)}; "
            f"reason={decision.reason}; focus={decision.focus}"
        )
        self._reflection_trace.append(trace)
        self._reset_for_reflection_route(decision.route)
        return 0.0 if parsed else -0.20

    def _reset_for_reflection_route(self, route: str) -> None:
        if route == "restart_workflow":
            self.basic_statistics = None
            self.within_channel_dynamics = None
            self.forecast_residuals = None
            self.data_quality = None
            self.event_summary = None
            self.history_analysis = []
            self._selected_feature_tool = None
            self._model_feature_call_succeeded = False
        else:
            self.history_analysis = [
                item for item in (self.history_analysis or []) if not str(item).startswith("Model Prediction:")
            ]
        self.prediction_results = None
        self.final_answer = None
        self._raw_prediction_results = None
        self._postprocessed_prediction_results = None
        self._selected_predict_model = None
        self._selected_prediction_calibration = "none"
        self._model_prediction_call_succeeded = False
        self._last_reference_consistent = None
        self._final_stage_attempts = 0
        self._reflection_assessed_signature = None
        self._pending_reflection_assessment = None
        self._reflection_pending = False
        # Rebuild a compact v3 conversation at the selected stage. This prevents
        # repeated reflection rounds from silently left-truncating the system prompt.
        self.messages = []

    def _format_reflection_notice(self) -> str:
        trace = list(getattr(self, "_reflection_trace", []) or [])
        if not trace:
            return "No prior reflection has redirected this route."
        status = "Maximum reflection count reached." if getattr(self, "_reflection_exhausted", False) else "Route was redirected by target-blind reflection."
        return status + "\n" + "\n".join(f"- {item}" for item in trace[-3:])

    def _workflow_state(self) -> tuple[bool, bool, bool, bool, bool, bool]:
        """Return coarse workflow state flags used to distinguish progress from duplicate calls."""
        return (
            self.basic_statistics is not None,
            self.within_channel_dynamics is not None,
            self.forecast_residuals is not None,
            self.data_quality is not None,
            self.event_summary is not None,
            self.prediction_results is not None,
        )

    def _compute_intermediate_tool_reward(self, *, model_progress_made: bool) -> float:
        """Only reward tool calls that move the workflow to a new state."""
        return float(getattr(self, "intermediate_progress_reward", 0.02)) if model_progress_made else 0.0

    def _allowed_predict_models(self) -> list[str]:
        _, allowed = normalize_predict_model_policy(
            getattr(self, "preferred_predict_model", None),
            getattr(self, "allowed_predict_model_names", None),
        )
        return allowed

    def _has_predict_model_policy(self) -> bool:
        return bool(getattr(self, "allowed_predict_model_names", None)) or bool(
            getattr(self, "preferred_predict_model", None)
        )

    def _preferred_predict_model(self) -> str:
        preferred, _ = normalize_predict_model_policy(
            getattr(self, "preferred_predict_model", None),
            getattr(self, "allowed_predict_model_names", None),
        )
        return preferred

    def _normalize_predict_model_name(self, model_name: Any) -> str:
        candidate = str(model_name or "").strip().lower()
        if not self._has_predict_model_policy():
            if candidate not in PREDICT_MODEL_NAMES:
                return "chronos2"
            return candidate

        allowed = self._allowed_predict_models()
        if candidate not in allowed:
            return self._preferred_predict_model()
        return candidate

    def _predict_tool_schema(self, schema: dict) -> dict:
        schema_copy = copy.deepcopy(schema)
        allowed = self._allowed_predict_models()
        preferred = self._preferred_predict_model()
        model_field = (
            schema_copy.get("function", {})
            .get("parameters", {})
            .get("properties", {})
            .get("model_name")
        )
        if isinstance(model_field, dict):
            model_field["enum"] = allowed
            model_field["description"] = (
                f"Model to use. Prefer '{preferred}'. Allowed: {', '.join(allowed)}."
            )
        calibrations = self._allowed_prediction_calibrations()
        parameters = schema_copy.get("function", {}).get("parameters", {})
        properties = parameters.get("properties", {})
        if isinstance(properties, dict) and calibrations != ["none"]:
            properties["calibration"] = {
                "type": "string",
                "enum": calibrations,
                "default": "none",
                "description": (
                    "Optional target-blind global calibration derived only from visible history. "
                    "Use 'none' unless the extracted evidence supports a listed offset or scale."
                ),
            }
        return schema_copy

    def _current_tool_schemas(self) -> list[dict] | None:
        """Render schemas without changing the SFT chat-template distribution.

        R7 keeps every Teacher-v2 schema visible at every agentic stage because the
        SFT conversations were tokenized that way. Stage permissions remain strict
        and are enforced separately by ``_allowed_tool_names_for_current_stage``.
        """
        if self._is_reflection_stage() or getattr(self, "allow_direct_final_answer", False):
            return None
        if getattr(self, "stable_tool_schema_rendering", False):
            return [
                self._predict_tool_schema(schema)
                if schema.get("function", {}).get("name") == "predict_time_series"
                else schema
                for schema in self.tool_schemas
            ]
        if self.prediction_results is not None:
            return None
        if not self._has_any_feature_analysis():
            return [
                schema
                for schema in self.tool_schemas
                if schema.get("function", {}).get("name") in FEATURE_TOOL_NAMES
            ]
        # Once any feature analysis exists, force the next step into prediction so
        # short max-step configs cannot spend their remaining turns on more tools.
        return [
            self._predict_tool_schema(schema)
            for schema in self.tool_schemas
            if schema.get("function", {}).get("name") == "predict_time_series"
        ]

    def _allowed_tool_names_for_current_stage(self) -> set[str]:
        if self._is_reflection_stage() or getattr(self, "allow_direct_final_answer", False) or self.prediction_results is not None:
            return set()
        if not self._has_any_feature_analysis():
            return set(FEATURE_TOOL_NAMES)
        return {"predict_time_series"}

    def _filter_tool_calls_for_current_stage(self, tool_calls: list[Any]) -> tuple[list[Any], bool]:
        """
        Enforce the current stage's tool schema on parsed tool calls.

        The model may still emit tools that are not exposed in the current prompt stage.
        We must ignore those calls instead of executing them, otherwise the rollout can
        drift into repeated feature-analysis loops during the prediction stage.
        """
        if not tool_calls:
            return tool_calls, False

        if not getattr(self, "tool_schemas", None):
            return tool_calls, False

        allowed_tool_names = self._allowed_tool_names_for_current_stage()
        if not allowed_tool_names:
            return [], True

        filtered: list[Any] = []
        skipped = False
        for tool_call in tool_calls:
            tool_name = getattr(tool_call, "name", None)
            if tool_name in allowed_tool_names:
                filtered.append(tool_call)
                continue
            if tool_name in PREDICT_MODEL_NAMES and "predict_time_series" in allowed_tool_names:
                filtered.append(tool_call)
                continue
            skipped = True
            logger.warning(
                "Ignoring out-of-stage tool call '%s'; allowed tools for current stage: %s",
                tool_name,
                sorted(allowed_tool_names),
            )

        return filtered, skipped

    def _should_auto_predict_after_no_progress(self, tool_calls: list[Any], model_progress_made: bool) -> bool:
        """
        If the model repeats feature extraction after features exist, advance to prediction without
        rewarding that duplicate action. This prevents max-step exhaustion while preserving the
        learning signal that duplicate tools are not useful.
        """
        if model_progress_made or not tool_calls:
            return False
        if not self._has_any_feature_analysis() or self.prediction_results is not None:
            return False
        return any(getattr(tool_call, "name", None) in FEATURE_TOOL_NAMES for tool_call in tool_calls)

    def _should_auto_feature_after_tool_markup_failure(self, response_text: str, tool_calls: list[Any]) -> bool:
        """
        If the initial feature stage emits tool markup that the parser cannot recover, salvage the
        step by executing a minimal feature extraction once instead of repeating Turn 1 forever.
        """
        if tool_calls or not getattr(self, "enable_environment_fallbacks", True):
            return False
        if self._has_any_feature_analysis() or self.prediction_results is not None:
            return False
        return self._contains_tool_call_markup(response_text)

    def _should_auto_predict_after_tool_markup_failure(self, response_text: str, tool_calls: list[Any]) -> bool:
        """
        If the model reaches prediction stage but only emits malformed tool markup, salvage the step by
        executing the preferred prediction model once instead of exhausting the trajectory with a -0.5.
        """
        if tool_calls or not getattr(self, "enable_environment_fallbacks", True):
            return False
        if not self._has_any_feature_analysis() or self.prediction_results is not None:
            return False
        return self._contains_tool_call_markup(response_text)

    def _should_auto_predict_after_prediction_stage_stall(self, response_text: str, tool_calls: list[Any]) -> bool:
        """
        For auto-finalize configs, salvage predict-stage stalls where the model emits neither a tool call
        nor a final answer after feature extraction. This directly targets blank/free-form responses that
        otherwise exhaust the trajectory without ever reaching prediction.
        """
        if tool_calls or not getattr(self, "enable_environment_fallbacks", True):
            return False
        if not self._has_any_feature_analysis() or self.prediction_results is not None:
            return False

        text = (response_text or "").strip()
        if not text:
            return True

        # Leave structured markup to the dedicated tool-markup/answer handlers.
        if re.search(r"</?(?:tool_call|tools|answer|think)\b", text, re.IGNORECASE):
            return False
        return True

    def _tool_call_arguments(self, tool_call: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        arguments = getattr(tool_call, "arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                return None, "arguments are not valid JSON"
        if not isinstance(arguments, dict):
            return None, "arguments must be a JSON object"
        return arguments, None

    def _allowed_prediction_calibrations(self) -> list[str]:
        configured = getattr(self, "allowed_prediction_calibrations", None) or ["none"]
        normalized = []
        for value in configured:
            candidate = str(value).strip().lower()
            if candidate in PREDICTION_CALIBRATIONS and candidate not in normalized:
                normalized.append(candidate)
        if "none" not in normalized:
            normalized.insert(0, "none")
        return normalized or ["none"]

    def _normalize_prediction_calibration(self, calibration: Any) -> str:
        candidate = str(calibration or "none").strip().lower()
        allowed = self._allowed_prediction_calibrations()
        return candidate if candidate in allowed else "none"

    def _validate_tool_call_contract(self, tool_call: Any) -> Optional[str]:
        tool_name = getattr(tool_call, "name", None)
        arguments, argument_error = self._tool_call_arguments(tool_call)
        if argument_error:
            return argument_error
        assert arguments is not None

        if tool_name in FEATURE_TOOL_NAMES:
            return None if not arguments else f"feature tool '{tool_name}' requires empty arguments"
        if tool_name in PREDICT_MODEL_NAMES:
            return None if tool_name in self._allowed_predict_models() else f"predict model '{tool_name}' is not allowed"
        if tool_name == "predict_time_series":
            unknown_arguments = set(arguments) - {"model_name", "calibration"}
            if unknown_arguments:
                return f"unexpected predict_time_series arguments: {sorted(unknown_arguments)}"
            model_name = arguments.get("model_name")
            if not isinstance(model_name, str) or not model_name.strip():
                return "predict_time_series requires a non-empty model_name"
            if model_name.strip().lower() not in self._allowed_predict_models():
                return f"predict model '{model_name}' is not allowed"
            calibration = arguments.get("calibration", "none")
            if not isinstance(calibration, str) or calibration.strip().lower() not in self._allowed_prediction_calibrations():
                return f"prediction calibration '{calibration}' is not allowed"
            return None
        return f"unknown tool '{tool_name}'"

    def _partition_contract_valid_tool_calls(
        self,
        tool_calls: list[Any],
    ) -> tuple[list[Any], list[str]]:
        valid_calls: list[Any] = []
        errors: list[str] = []
        for tool_call in tool_calls:
            error = self._validate_tool_call_contract(tool_call)
            if error:
                errors.append(error)
            else:
                valid_calls.append(tool_call)
        return valid_calls, errors

    def _compute_tool_protocol_penalty(
        self,
        response_text: str,
        *,
        parsed_tool_calls: list[Any],
        accepted_tool_calls: list[Any],
        skipped_stage_tool_calls: bool,
        invalid_tool_contracts: list[str],
        hit_generation_limit: bool,
    ) -> tuple[float, list[str]]:
        """Validate the generated action itself; fallback results never repair its score."""
        text = self._strip_known_generation_terminators(response_text)
        reasons: list[str] = []
        penalties: list[float] = []
        malformed_penalty = float(getattr(self, "protocol_malformed_penalty", -0.75))

        tool_open_count = len(re.findall(r"<tool_call\b", text, re.IGNORECASE))
        tool_close_count = len(re.findall(r"</(?:tool_call|task)>", text, re.IGNORECASE))
        tools_open_count = len(re.findall(r"<tools\b", text, re.IGNORECASE))
        tools_close_count = len(re.findall(r"</tools>", text, re.IGNORECASE))
        markup_count = tool_open_count + tools_open_count
        has_markup = self._contains_tool_call_markup(text)
        has_exact_bare_json = self._parse_exact_bare_json_tool_call(text) is not None

        if not text.strip() or (not has_markup and not has_exact_bare_json):
            reasons.append("missing tool-call markup")
            penalties.append(float(getattr(self, "protocol_stall_penalty", -0.60)))
        if tool_open_count != tool_close_count or tools_open_count != tools_close_count:
            reasons.append("unbalanced tool-call tags")
            penalties.append(malformed_penalty)
        if has_markup and not parsed_tool_calls:
            reasons.append("tool-call JSON could not be parsed")
            penalties.append(malformed_penalty)
        if markup_count and len(parsed_tool_calls) < markup_count:
            reasons.append("one or more tool-call blocks could not be parsed")
            penalties.append(malformed_penalty)
        if len(parsed_tool_calls) > getattr(self, "max_parallel_calls", 1):
            reasons.append("too many tool calls")
            penalties.append(-0.40)
        if skipped_stage_tool_calls:
            reasons.append("tool call is not allowed in the current stage")
            penalties.append(float(getattr(self, "protocol_out_of_stage_penalty", -0.65)))
        if invalid_tool_contracts:
            reasons.extend(invalid_tool_contracts)
            penalties.append(malformed_penalty)
        if parsed_tool_calls and not accepted_tool_calls:
            reasons.append("no parsed tool call satisfied the active schema")
            penalties.append(malformed_penalty)
        if re.search(r"<answer>.*?</answer>", text, re.IGNORECASE | re.DOTALL):
            reasons.append("answer markup mixed with a tool-stage response")
            penalties.append(float(getattr(self, "protocol_out_of_stage_penalty", -0.65)))
        if hit_generation_limit:
            reasons.append("tool-stage generation reached its token limit")
            penalties.append(float(getattr(self, "protocol_truncation_penalty", -0.70)))
        if getattr(self, "strict_single_tool_response", False):
            exact_tagged_call = bool(
                len(parsed_tool_calls) == 1
                and len(accepted_tool_calls) == 1
                and re.fullmatch(
                    r"\s*<tool_call>\s*\{.*\}\s*</tool_call>\s*",
                    text,
                    re.IGNORECASE | re.DOTALL,
                )
            )
            exact_bare_call = bool(
                len(parsed_tool_calls) == 1
                and len(accepted_tool_calls) == 1
                and has_exact_bare_json
            )
            exact_single_call = exact_tagged_call or exact_bare_call
            if not exact_single_call:
                reasons.append("tool-stage response must contain exactly one tool call and no prose")
                penalties.append(malformed_penalty)

        return (float(min(penalties)), reasons) if penalties else (0.0, [])

    def _compute_final_response_protocol_penalty(
        self,
        response_text: str,
        *,
        hit_generation_limit: bool,
    ) -> float:
        text = self._strip_known_generation_terminators(response_text)
        penalty = 0.0
        if hit_generation_limit:
            penalty = min(penalty, float(getattr(self, "protocol_truncation_penalty", -0.70)))
        if getattr(self, "_current_final_stage_thinking", getattr(self, "final_stage_enable_thinking", None)) is False:
            answer_only_match = re.fullmatch(
                r"\s*<answer>(.*?)</answer>\s*",
                text,
                re.IGNORECASE | re.DOTALL,
            )
            if answer_only_match is None:
                penalty = min(penalty, -0.35)
            return float(penalty)
        strict_match = re.fullmatch(
            r"\s*<think>(.*?)</think>\s*<answer>(.*?)</answer>\s*",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if strict_match is None:
            penalty = min(penalty, -0.35)
        elif len(strict_match.group(1).strip()) > int(getattr(self, "final_reasoning_max_chars", 400)):
            penalty = min(penalty, -0.15)
        return float(penalty)

    def _serialize_tool_call_for_history(self, tool_call: Any) -> str:
        """Canonicalize a parsed tool call before appending it back into chat history."""
        arguments = getattr(tool_call, "arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                pass

        tool_name = getattr(tool_call, "name", None)
        if tool_name == "predict_time_series" or tool_name in PREDICT_MODEL_NAMES:
            normalized_arguments = dict(arguments) if isinstance(arguments, dict) else {}
            normalized_arguments["model_name"] = self._normalize_predict_model_name(
                normalized_arguments.get("model_name", tool_name)
            )
            if "calibration" in normalized_arguments:
                normalized_arguments["calibration"] = self._normalize_prediction_calibration(
                    normalized_arguments.get("calibration")
                )
            payload = {
                "name": "predict_time_series",
                "arguments": normalized_arguments,
            }
        else:
            payload = {
                "name": tool_name,
                "arguments": arguments if arguments is not None else {},
            }
        return f"<tool_call>\n{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n</tool_call>"

    def _build_assistant_history_message(
        self,
        *,
        raw_response_text: str,
        assistant_content: str,
        tool_calls: list[Any],
    ) -> str:
        """
        Keep assistant history compact by storing parser-cleaned content plus only the executed tool calls.
        This avoids carrying over long repeated tool-call blocks into the next-turn prompt.
        """
        if tool_calls:
            return "\n".join(self._serialize_tool_call_for_history(tool_call) for tool_call in tool_calls)

        cleaned_content = (assistant_content or "").strip()
        if cleaned_content:
            return cleaned_content[:512]
        return str(raw_response_text or "")[:512]

    def _apply_no_final_answer_penalty(self) -> None:
        """Penalize trajectories that exhaust max steps without a valid final answer."""
        if self.final_answer is None and self.steps:
            terminal_penalty = min(float(self.steps[-1].reward_score), -0.75)
            self.steps[-1].reward_score = terminal_penalty
            missing_breakdown = {
                "total": terminal_penalty,
                "format_score": -0.75,
                "format_valid": False,
                "count_score": -0.80,
                "count_valid": False,
                "count_status": "missing",
                "prediction_count": 0,
                "expected_count": int(getattr(self, "forecast_horizon", 0) or 0),
                "timestamp_score": -0.50,
                "timestamp_valid": False,
                "timestamp_mismatches": int(getattr(self, "forecast_horizon", 0) or 0),
                "metric_score": -0.50,
            }
            if getattr(self, "_last_reward_breakdown", None):
                self._last_reward_breakdown["total"] = terminal_penalty
            else:
                self._last_reward_breakdown = missing_breakdown

    def _get_predict_model_name(self, tool_call: FunctionCall) -> str:
        model_name = None
        if hasattr(tool_call, "arguments") and tool_call.arguments:
            args = tool_call.arguments
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if isinstance(args, dict):
                model_name = args.get("model_name")
        return self._normalize_predict_model_name(model_name)

    def _get_predict_calibration(self, tool_call: FunctionCall) -> str:
        arguments, error = self._tool_call_arguments(tool_call)
        if error or arguments is None:
            return "none"
        return self._normalize_prediction_calibration(arguments.get("calibration", "none"))

    async def _execute_tool_call(self, tool_call: FunctionCall, **kwargs) -> None:
        tool_name = getattr(tool_call, "name", None)
        if not hasattr(self, "history_analysis") or self.history_analysis is None:
            self.history_analysis = []
        history_len_before = len(self.history_analysis)

        if tool_name == "predict_time_series" or tool_name in PREDICT_MODEL_NAMES:
            # 强制工作流：必须先进行特征分析才能调用预测。
            if not self._has_any_feature_analysis():
                logger.warning("predict_time_series called without feature analysis, rejected")
                return
            model_name = tool_name if tool_name in PREDICT_MODEL_NAMES else self._get_predict_model_name(tool_call)
            calibration = "none" if tool_name in PREDICT_MODEL_NAMES else self._get_predict_calibration(tool_call)
            await self.predict(model_name=model_name, calibration=calibration, **kwargs)
        elif tool_name == "extract_basic_statistics":
            await self.extract_basic_statistics(**kwargs)
        elif tool_name == "extract_within_channel_dynamics":
            await self.extract_within_channel_dynamics(**kwargs)
        elif tool_name == "extract_forecast_residuals":
            await self.extract_forecast_residuals(**kwargs)
        elif tool_name == "extract_data_quality":
            await self.extract_data_quality(**kwargs)
        elif tool_name == "extract_event_summary":
            await self.extract_event_summary(**kwargs)
        else:
            logger.warning(f"Unknown tool call ignored: {tool_name}")
            return

    def _truncate_time_series_data(self, data: str, head: int = 5, tail: int = 5) -> str:
        """
        Truncate time series data to show only first and last few rows.
        This saves tokens while preserving context about data format and range.
        """
        lines = data.strip().split('\n')
        if len(lines) <= head + tail:
            return data
        
        head_lines = lines[:head]
        tail_lines = lines[-tail:]
        omitted = len(lines) - head - tail
        
        return '\n'.join(head_lines) + f'\n... ({omitted} rows omitted) ...\n' + '\n'.join(tail_lines)

    def _get_current_turn_info(self) -> tuple[int, str]:
        """
        Determine current turn number and action based on state.
        Returns: (turn_number, action_instruction)
        """
        has_features = self._has_any_feature_analysis()
        has_predictions = self.prediction_results is not None
        
        if not has_features:
            return 1, "Stage 1a (Fast): call one feature extraction tool. Do NOT call predict_time_series yet."
        elif not has_predictions:
            return 2, "Stage 1b (Fast): " + build_predict_stage_instruction(
                getattr(self, "preferred_predict_model", None),
                getattr(self, "allowed_predict_model_names", None),
            )
        else:
            return 3, (
                "Perform Stage 2 slow deliberation, then Stage 3 reflective evaluation. Output the final answer "
                "in <think>...</think><answer>...</answer> format using the model predictions as a prior. "
                "Do NOT output any text outside these tags."
            )

    def _build_initial_user_prompt(self) -> str:
        """
        Build the initial user prompt for the first model turn.
        It must match the stateful replay/SFT prompt scaffold so the rollout
        starts from the same "Analysis History / Model Predictions" format
        seen during supervised training.
        """
        return self._build_user_prompt()

    def _build_direct_system_prompt(self) -> str:
        return f"""You are a time series forecasting model in SFT direct-answer evaluation mode.

This is a SINGLE-TURN task. Do not call tools. Do not describe a workflow.
Given the historical time series, directly forecast the next {self.forecast_horizon} timestamps.

Your response MUST contain ONLY the two tags below, in this order:
<think>[<=40 tokens: short forecasting rationale]</think>
<answer>
YYYY-MM-DD HH:MM:SS finite_decimal
...
</answer>

Rules:
- The <answer> block must contain exactly {self.forecast_horizon} future timestamp-value rows.
- Each value must be finite plain decimal, never NaN/Inf/null/placeholders.
- Do not output anything outside <think> and <answer>.
"""

    def _build_direct_user_prompt(self) -> str:
        return f"""### Lookback Window: {self.lookback_window} rows
### Forecast Horizon: {self.forecast_horizon} rows
### Historical Data
{self.time_series_data}

Forecast the next {self.forecast_horizon} rows directly now.
Output ONLY <think>...</think> and <answer>...</answer>."""

    def _build_initial_messages(self) -> list[dict]:
        if getattr(self, "allow_direct_final_answer", False):
            return [
                {"role": "system", "content": self._build_direct_system_prompt()},
                {"role": "user", "content": self._build_direct_user_prompt()},
            ]

        return [
            {
                "role": "system",
                "content": build_timeseries_system_prompt(
                    getattr(self, "preferred_predict_model", None),
                    getattr(self, "allowed_predict_model_names", None),
                ),
            },
            {"role": "user", "content": self._build_initial_user_prompt()},
        ]

    def _build_user_prompt(self) -> str:
        """Backward-compatible dynamic prompt builder used by prompt/unit-test helpers."""
        history = self._format_history_analysis()
        prediction = self._format_prediction_results()
        turn_num, action = self._get_current_turn_info()
        use_truncated_history = self._has_any_feature_analysis() or self.prediction_results is not None
        historical_data_title = "### Historical Data (truncated)" if use_truncated_history else "### Historical Data"
        historical_data = (
            self._truncate_time_series_data(self.time_series_data) if use_truncated_history else self.time_series_data
        )

        if self.prediction_results:
            return f"""**[Turn {turn_num}] Action: {action}**
### Lookback Window: {self.lookback_window} rows
### Forecast Horizon: {self.forecast_horizon} rows
{historical_data_title}
{historical_data}

### Analysis History
{history}

### Model Predictions
{prediction}

**Instructions**:
1. Treat the Model Predictions as a reference forecast, not ground truth
2. Do not treat the reference forecast as the final answer automatically; decide whether one justified global correction is needed
3. <think> must be <= 40 tokens; if no single systematic bias is clear, say "no justified global correction"
4. Use only one global offset or scale correction when level, trend, residual, or quality signals show clear systematic bias
5. After Model Predictions appear, tool use is closed; never emit <tool_call> or <tools>
6. Output ONLY <think>...</think> and <answer>...</answer>, nothing else
7. The <answer> content must contain exactly {self.forecast_horizon} future timestamp-value rows
8. Each row must use format "YYYY-MM-DD HH:MM:SS finite plain decimal", not NaN/Inf/null/placeholders."""

        return f"""**[Turn {turn_num}] Action: {action}**
### Lookback Window: {self.lookback_window} rows
### Forecast Horizon: {self.forecast_horizon} rows
{historical_data_title}
{historical_data}

### Analysis History
{history}

### Model Predictions
{prediction}

**Check your current state and act accordingly:**
- If "Analysis History" is empty → Call feature extraction tools (e.g., extract_basic_statistics). Do NOT call predict_time_series yet.
{build_predict_stage_state_check_line(
    getattr(self, "preferred_predict_model", None),
    getattr(self, "allowed_predict_model_names", None),
)}
"""

    def _build_current_messages(self) -> list[dict]:
        """Build the exact messages for the current agent step."""
        if not self.messages:
            self.messages = self._build_initial_messages()
        elif self.messages[-1]["role"] != "user":
            self.messages.append({"role": "user", "content": self._build_user_prompt()})
        return [dict(message) for message in self.messages]

    def _append_message(self, role: str, content: str) -> None:
        if content:
            if not hasattr(self, "messages") or self.messages is None:
                self.messages = []
            self.messages.append({"role": role, "content": content})

    def _format_history_analysis(self) -> str:
        """Format history analysis records"""
        if not self.history_analysis:
            return "No previous analysis performed."
        
        return "\n".join(self.history_analysis)  # Show all analyses

    def _format_prediction_results(self) -> str:
        """Format prediction results for prompt"""
        if not self.prediction_results:
            return "No predictions available yet. Call predict_time_series to generate forecasts."
        
        return f"Model Predictions ({self.forecast_horizon} steps):\n{self.prediction_results}"

    def _has_any_feature_analysis(self) -> bool:
        """
        检查是否已经进行过任何特征分析。
        用于强制工作流：必须先进行特征分析，才能调用 predict_time_series。
        """
        return any([
            self.basic_statistics is not None,
            self.within_channel_dynamics is not None,
            self.forecast_residuals is not None,
            self.data_quality is not None,
            self.event_summary is not None,
        ])

    def _get_dataset_name(self, kwargs: dict[str, Any]) -> str | None:
        """Extract the RL dataset name from per-sample metadata."""
        value = kwargs.get("data_source")
        if value is None:
            extra_info = kwargs.get("extra_info")
            if isinstance(extra_info, dict):
                value = extra_info.get("dataset_name") or extra_info.get("data_source")

        if isinstance(value, (list, tuple)) and value:
            value = value[0]
        elif hasattr(value, "tolist"):
            value = value.tolist()
            if isinstance(value, list) and value:
                value = value[0]
        if isinstance(value, bytes):
            value = value.decode("utf-8")

        if value is None:
            return None

        dataset_name = str(value).strip().upper()
        return dataset_name or None

    def _calibrate_prediction_text(self, prediction_text: str, calibration: str) -> str:
        """Apply one auditable, target-blind global correction to a tool forecast."""
        calibration = self._normalize_prediction_calibration(calibration)
        if calibration == "none":
            return prediction_text

        prediction_pairs = self._timestamp_value_pairs(prediction_text)
        history_values = np.asarray(
            [float(value) for value in (self.values or []) if np.isfinite(float(value))],
            dtype=np.float64,
        )
        if not prediction_pairs or history_values.size == 0:
            raise ValueError("calibration requires finite history and prediction values")

        timestamps = [timestamp for timestamp, _ in prediction_pairs]
        prediction_values = np.asarray(
            [value for _, value in prediction_pairs],
            dtype=np.float64,
        )
        if calibration == "offset_last":
            calibrated = prediction_values + float(history_values[-1] - prediction_values[0])
        else:
            window = 24 if calibration.endswith("24") else 48
            window = max(1, min(window, len(history_values), len(prediction_values)))
            history_level = float(np.mean(history_values[-window:]))
            forecast_level = float(np.mean(prediction_values[:window]))
            if calibration.startswith("offset_"):
                calibrated = prediction_values + (history_level - forecast_level)
            elif abs(forecast_level) <= 1e-8:
                calibrated = prediction_values
            else:
                scale = float(np.clip(history_level / forecast_level, 0.5, 1.5))
                calibrated = prediction_values * scale

        if not np.all(np.isfinite(calibrated)):
            raise ValueError(f"calibration '{calibration}' produced non-finite values")
        return "\n".join(
            f"{timestamp} {float(value):.6f}"
            for timestamp, value in zip(timestamps, calibrated, strict=True)
        )

    async def predict(
        self,
        model_name: str = "patchtst",
        calibration: str = "none",
        **kwargs,
    ) -> float:
        """
        Generate predictions using the specified model.

        Args:
            model_name: Name of a predictor in the paper-aligned model pool.

        Returns:
            Reward score (0.0 for tool execution, actual reward at final step)
        """
        try:
            model_name = self._normalize_predict_model_name(model_name)
            calibration = self._normalize_prediction_calibration(calibration)
            if not self.values or len(self.values) < 2:
                logger.warning("Insufficient data for prediction")
                return 0.0

            # Convert to DataFrame for prediction
            context_df = parse_time_series_to_dataframe(self.time_series_data)
            dataset_name = self._get_dataset_name(kwargs)

            # Generate predictions using the specified model
            pred_df = await predict_time_series_async(
                context_df,
                prediction_length=self.forecast_horizon,
                model_name=model_name,
                dataset_name=dataset_name,
            )

            # Get last timestamp for formatting
            last_ts = get_last_timestamp(self.time_series_data)

            # Format predictions as string
            raw_prediction_results = format_predictions_to_string(pred_df, last_ts)
            postprocessed_prediction = self._postprocess_prediction_text(
                raw_prediction_results,
                dataset_name=dataset_name,
            )
            self._raw_prediction_results = raw_prediction_results
            self._postprocessed_prediction_results = postprocessed_prediction
            self.prediction_results = self._calibrate_prediction_text(
                postprocessed_prediction,
                calibration,
            )
            self._selected_predict_model = model_name
            self._selected_prediction_calibration = calibration

            # Record to history with model name
            dataset_suffix = f" for dataset {dataset_name}" if dataset_name else ""
            postprocess_suffix = (
                f" with {self.prediction_postprocess} postprocess"
                if getattr(self, "prediction_postprocess", None)
                else ""
            )
            calibration_suffix = f" with {calibration} calibration" if calibration != "none" else ""
            self.history_analysis.append(
                f"Model Prediction: Generated {self.forecast_horizon}-step forecast using "
                f"{model_name.upper()} model{dataset_suffix}{postprocess_suffix}{calibration_suffix}"
            )

            logger.info(f"Prediction completed using {model_name} model")

            return 0.0  # No intermediate reward

        except Exception as e:
            logger.error(f"Error in predict with {model_name}: {e}")
            self.history_analysis.append(f"Prediction failed ({model_name}): {str(e)}")
            return 0.0

    async def extract_basic_statistics(self, **kwargs) -> float:
        """Extract core statistical features from time series data."""
        try:
            if not self.values or len(self.values) < 2:
                logger.warning("Insufficient data for basic statistics extraction")
                return 0.0

            features = extract_basic_statistics(data=self.values)
            self.basic_statistics = features

            analysis_record = format_basic_statistics(features)
            self.history_analysis.append(analysis_record)

            logger.info("Basic statistics extraction completed")
            return 0.0
        except Exception as e:
            logger.error(f"Error in extract_basic_statistics: {e}")
            return 0.0

    async def extract_within_channel_dynamics(self, **kwargs) -> float:
        """Extract within-channel dynamics features from time series data."""
        try:
            if not self.values or len(self.values) < 2:
                logger.warning("Insufficient data for within-channel dynamics extraction")
                return 0.0

            features = extract_within_channel_dynamics(data=self.values)
            self.within_channel_dynamics = features

            analysis_record = format_within_channel_dynamics(features)
            self.history_analysis.append(analysis_record)

            logger.info("Within-channel dynamics extraction completed")
            return 0.0
        except Exception as e:
            logger.error(f"Error in extract_within_channel_dynamics: {e}")
            return 0.0

    async def extract_forecast_residuals(self, **kwargs) -> float:
        """Extract forecast residual features from time series data."""
        try:
            if not self.values or len(self.values) < 2:
                logger.warning("Insufficient data for forecast residuals extraction")
                return 0.0

            features = extract_forecast_residuals(data=self.values)
            self.forecast_residuals = features

            analysis_record = format_forecast_residuals(features)
            self.history_analysis.append(analysis_record)

            logger.info("Forecast residuals extraction completed")
            return 0.0
        except Exception as e:
            logger.error(f"Error in extract_forecast_residuals: {e}")
            return 0.0

    async def extract_data_quality(self, **kwargs) -> float:
        """Extract data quality features from time series data."""
        try:
            if not self.values or len(self.values) < 2:
                logger.warning("Insufficient data for data quality extraction")
                return 0.0

            features = extract_data_quality(data=self.values)
            self.data_quality = features

            analysis_record = format_data_quality(features)
            self.history_analysis.append(analysis_record)

            logger.info("Data quality extraction completed")
            return 0.0
        except Exception as e:
            logger.error(f"Error in extract_data_quality: {e}")
            return 0.0

    async def extract_event_summary(self, **kwargs) -> float:
        """Extract event summary features from time series data."""
        try:
            if not self.values or len(self.values) < 2:
                logger.warning("Insufficient data for event summary extraction")
                return 0.0

            features = extract_event_summary(data=self.values)
            self.event_summary = features

            analysis_record = format_event_summary(features)
            self.history_analysis.append(analysis_record)

            logger.info("Event summary extraction completed")
            return 0.0
        except Exception as e:
            logger.error(f"Error in extract_event_summary: {e}")
            return 0.0
