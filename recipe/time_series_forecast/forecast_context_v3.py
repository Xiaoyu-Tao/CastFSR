"""Dataset-aware, target-blind context for CastFSR forecasting prompts.

The experiment contract exposes every non-target covariate over the complete
forecast horizon. Future target values are excluded before a future frame is
constructed and are never rendered or sent to an auxiliary predictor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class DatasetProfile:
    name: str
    task: str
    target: str
    domain_knowledge: tuple[str, ...]
    historical_covariates: tuple[str, ...]
    future_known_covariates: tuple[str, ...] = ()
    future_forbidden_covariates: tuple[str, ...] = ()
    hard_bounds: tuple[float, float] = (-math.inf, math.inf)
    boundary_multiplier: float = 12.0
    level_shift_multiplier: float = 7.0
    range_multiplier: float = 6.0
    ramp_multiplier: float = 14.0
    seasonal_multiplier: float = 6.0
    covariate_directions: Mapping[str, int] = field(default_factory=dict)
    covariate_weights: Mapping[str, float] = field(default_factory=dict)
    covariate_roles: Mapping[str, str] = field(default_factory=dict)
    correction_guidance: tuple[str, ...] = ()
    situation_analysis_guidance: tuple[str, ...] = ()
    context_guided_reasoning: tuple[str, ...] = ()


DATASET_PROFILES: dict[str, DatasetProfile] = {
    "ETTH1": DatasetProfile(
        name="ETTH1",
        task="Forecast the oil temperature (OT) of electricity transformer 1 for the next 96 hourly steps from 96 observed hours.",
        target="OT, the transformer oil-temperature measurement.",
        domain_knowledge=(
            "Transformer temperature has thermal inertia: adjacent values are normally smooth, while load-driven changes are delayed rather than instantaneous.",
            "A 24-step daily cycle and a 168-step weekly cycle are plausible at hourly frequency; the 96-step lookback contains four daily cycles but less than one full week.",
            "HUFL/HULL, MUFL/MULL, and LUFL/LULL are load channels that can explain delayed transformer heating and operating-regime changes.",
            "Because four complete daily cycles are visible, a steep slope or unusually low/high mean in only the final day may be a phase-local transient; call it a regime shift only when same-hour levels across multiple days and the future-load regime corroborate it.",
            "The auxiliary forecast may already encode load-related dynamics. Reusing the same evidence for a second large correction risks double counting unless a clear residual contradiction remains.",
        ),
        historical_covariates=("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"),
        future_known_covariates=("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"),
        hard_bounds=(-15.0, 65.0),
        boundary_multiplier=10.0,
        level_shift_multiplier=6.0,
        range_multiplier=5.0,
        ramp_multiplier=12.0,
        seasonal_multiplier=5.0,
        covariate_directions={name: 1 for name in ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL")},
        covariate_weights={"HUFL": 1.0, "HULL": 0.6, "MUFL": 0.9, "MULL": 0.6, "LUFL": 0.8, "LULL": 0.5},
        covariate_roles={
            "HUFL": "historical high-useful load channel",
            "HULL": "historical high-useless load channel",
            "MUFL": "historical middle-useful load channel",
            "MULL": "historical middle-useless load channel",
            "LUFL": "historical low-useful load channel",
            "LULL": "historical low-useless load channel",
        },
        correction_guidance=(
            "Use the future load channels together with their historical target association to assess delayed heating or cooling pressure.",
            "Give thermal continuity and the visible 24-hour phase priority; treat load-temperature correlation as associative and potentially lagged rather than instantaneous pointwise causality.",
            "Default to local continuity or phase refinements when the native reference is plausible. Do not re-anchor all four forecast days to the last-day mean, extrapolate the last-day slope through the horizon, or compress every daily cycle from a single recent cooling/heating episode.",
            "A material multi-day level or amplitude edit requires agreement among repeated same-hour historical anchors, a persistent future-load regime shift, and a plausible thermal lag. If one of these is absent, preserve the reference daily means and restrict edits to isolated shape defects.",
        ),
        situation_analysis_guidance=(
            "Part I must identify the four observed hourly daily cycles, the current oil-temperature level/ramp, and how the complete future load path differs from the historical load regime.",
            "The ETTH1 situation conclusion may guide smoothness, phase, and confidence; any signed correction from future loads must be supported by a stable historical association and thermal lag.",
            "Part I must explicitly test whether the final 24-hour trend repeats at comparable phases in the earlier three days. A recent trend that fails this test is not evidence for replacing the native reference's multi-day level trajectory.",
        ),
        context_guided_reasoning=(
            "Part II should compare the auxiliary boundary, mean level, ramp, and 24-hour phase with thermal inertia and Part I's no-future-load conclusion.",
            "The final trajectory should refine the auxiliary path against future loading while preserving uncertainty about lag, causality, and nonlinear thermal response.",
            "Part II must separate a baseline defect from already-assimilated load information: retain plausible reference days unchanged, and make material reconstruction only on named intervals whose same-hour historical shape is repeatable and whose reference shape is visibly inconsistent.",
        ),
    ),
    "ETTH2": DatasetProfile(
        name="ETTH2",
        task="Forecast the oil temperature (OT) of electricity transformer 2 for the next 96 hourly steps from 96 observed hours.",
        target="OT, the transformer oil-temperature measurement.",
        domain_knowledge=(
            "Transformer temperature is load-coupled and thermally inertial; implausible one-step jumps should be treated as a serious warning.",
            "The hourly series may exhibit daily load/temperature phase, but a four-day context cannot establish a full weekly regime reliably.",
            "MULL and HULL are often informative load channels for interpreting transformer loading and delayed thermal response.",
        ),
        historical_covariates=("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"),
        future_known_covariates=("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"),
        hard_bounds=(-10.0, 75.0),
        boundary_multiplier=10.0,
        level_shift_multiplier=6.0,
        range_multiplier=5.0,
        ramp_multiplier=12.0,
        seasonal_multiplier=5.0,
        covariate_directions={name: 1 for name in ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL")},
        covariate_weights={"HUFL": 1.0, "HULL": 0.6, "MUFL": 0.9, "MULL": 0.6, "LUFL": 0.8, "LULL": 0.5},
        covariate_roles={
            "HUFL": "historical high-useful load channel",
            "HULL": "historical high-useless load channel",
            "MUFL": "historical middle-useful load channel",
            "MULL": "historical middle-useless load channel",
            "LUFL": "historical low-useful load channel",
            "LULL": "historical low-useless load channel",
        },
        correction_guidance=(
            "Compare future loads with the historical thermal regime, retaining only associations that are stable enough to support delayed heating or cooling pressure.",
            "A correction is defensible from visible target dynamics, future exogenous evidence, daily phase, and accepted auxiliary-route evidence, with thermal inertia limiting abrupt changes.",
        ),
        situation_analysis_guidance=(
            "Part I should emphasize ETTH2's present thermal regime and compare the complete future MULL/HULL and companion load paths with their historical ranges.",
            "The situation conclusion should prioritize thermal continuity and repeatable hourly phase; ambiguous or unstable load associations should lower confidence rather than create a signed correction.",
        ),
        context_guided_reasoning=(
            "Part II must test whether the auxiliary route respects ETTH2 boundary continuity, delayed thermal response, and visible daily shape before accepting its level shift.",
            "If Part I finds no reliable directional evidence, restrict refinement to small smooth continuity, phase, or amplitude adjustments and carry model disagreement into uncertainty.",
        ),
    ),
    "ETTM1": DatasetProfile(
        name="ETTM1",
        task="Forecast transformer-1 oil temperature (OT) for the next 96 15-minute steps from 96 observed steps.",
        target="OT, the transformer oil-temperature measurement.",
        domain_knowledge=(
            "At 15-minute frequency, 96 steps form one day and 672 steps form one week; the current lookback therefore exposes only one daily cycle.",
            "Thermal inertia favors continuity and smooth ramps. A single observed day is insufficient evidence for aggressive weekly extrapolation.",
            "The six load channels describe the electrical operating regime and may explain lagged oil-temperature changes.",
        ),
        historical_covariates=("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"),
        future_known_covariates=("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"),
        hard_bounds=(-15.0, 65.0),
        boundary_multiplier=10.0,
        level_shift_multiplier=6.0,
        range_multiplier=5.0,
        ramp_multiplier=12.0,
        seasonal_multiplier=6.0,
        covariate_directions={name: 1 for name in ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL")},
        covariate_weights={"HUFL": 1.0, "HULL": 0.6, "MUFL": 0.9, "MULL": 0.6, "LUFL": 0.8, "LULL": 0.5},
        covariate_roles={
            "HUFL": "historical high-useful load channel",
            "HULL": "historical high-useless load channel",
            "MUFL": "historical middle-useful load channel",
            "MULL": "historical middle-useless load channel",
            "LUFL": "historical low-useful load channel",
            "LULL": "historical low-useless load channel",
        },
        correction_guidance=(
            "The one-day lookback is too short to treat a local load correlation as a stable weekly law.",
            "Use future loads directionally only when their local association is coherent; otherwise make conservative smoothness and daily-phase micro-adjustments.",
        ),
        situation_analysis_guidance=(
            "Part I must state that the 96-point history is exactly one 15-minute daily cycle, summarize intraday turning points, and compare every future load channel with that observed regime.",
            "The ETTM1 situation conclusion should normally constrain continuity and phase; a new level direction requires coherent future-load evidence despite the short history.",
        ),
        context_guided_reasoning=(
            "Part II should compare the auxiliary first-day shape directly with the observed day while allowing smooth evolution instead of mechanical repetition.",
            "Because only one historical daily cycle is visible, uncertainty must explicitly cover phase stability and the reliability and lag of future-load guidance.",
        ),
    ),
    "ETTM2": DatasetProfile(
        name="ETTM2",
        task="Forecast transformer-2 oil temperature (OT) for the next 96 15-minute steps from 96 observed steps.",
        target="OT, the transformer oil-temperature measurement.",
        domain_knowledge=(
            "The 96-step history and horizon each span one day. Daily phase matters, but the sample alone cannot establish a stable weekly pattern.",
            "Transformer temperature should remain physically smooth because thermal response lags electrical load.",
            "The six load channels provide operating-regime context for interpreting delayed transformer-temperature response.",
            "With only one observed day, contemporaneous load-temperature correlation cannot identify a reliable thermal lag or convert a future load peak into a temperature-peak magnitude.",
            "When the routed predictor uses load covariates, future-load evidence should diagnose a residual phase or shape defect rather than be applied again independently.",
        ),
        historical_covariates=("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"),
        future_known_covariates=("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"),
        hard_bounds=(-10.0, 75.0),
        boundary_multiplier=10.0,
        level_shift_multiplier=6.0,
        range_multiplier=5.0,
        ramp_multiplier=12.0,
        seasonal_multiplier=6.0,
        covariate_directions={name: 1 for name in ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL")},
        covariate_weights={"HUFL": 1.0, "HULL": 0.6, "MUFL": 0.9, "MULL": 0.6, "LUFL": 0.8, "LULL": 0.5},
        covariate_roles={
            "HUFL": "historical high-useful load channel",
            "HULL": "historical high-useless load channel",
            "MUFL": "historical middle-useful load channel",
            "MULL": "historical middle-useless load channel",
            "LUFL": "historical low-useful load channel",
            "LULL": "historical low-useless load channel",
        },
        correction_guidance=(
            "Only one historical daily cycle is observed, so use future loads conservatively and require a coherent local association before applying a level adjustment.",
            "Thermal continuity and correctly aligned intraday phase are stronger correction constraints than a short-window cross-variable correlation.",
            "Do not synthesize a second temperature peak, reverse a long reference tail, or add several degrees merely because future loads peak later. A load peak supplies qualitative timing pressure only, and its temperature response must be delayed, smoothed, and amplitude-regularized.",
            "For ordinary residual disagreements, keep pointwise changes near 0.5 degrees or less; approach 1 degree only for a clear boundary or same-phase shape defect. Larger edits require a directly observed thermal analogue, not correlation alone.",
            "A horizon-wide flat-load regime with stable positive association may justify smooth amplitude damping, but it does not by itself justify an arbitrary level shift.",
            "Do not automatically close the last-observation-to-first-forecast gap. Preserve it when the reference first step continues the recent OT direction; a boundary correction is justified only when the gap exceeds about two robust step scales and reverses or sharply violates the recent local ramp.",
            "When reliability-weighted aggregate load pressure is approximately neutral (absolute pressure about 0.05 or less), do not add a directional afternoon/evening lift from load timing alone.",
        ),
        situation_analysis_guidance=(
            "Part I should summarize the single visible 15-minute daily cycle, local oil-temperature momentum, and how the complete future load path changes relative to history.",
            "The ETTM2 situation conclusion should rank thermal smoothness and intraday phase above short-window cross-channel correlation, especially when correlations conflict.",
            "Part I must state that lag and temperature elasticity are unidentified from one day; report load extrema as qualitative phase evidence and reject any direct load-to-degrees conversion.",
        ),
        context_guided_reasoning=(
            "Part II must inspect the auxiliary boundary, ramp, extrema timing, and one-day phase against the Part I thermal constraints.",
            "Under weak context, use only small smooth phase/continuity adjustments and name the one-cycle evidence limit and uncertain load-to-temperature lag.",
            "Part II should preserve a plausible native reference and use tapered micro-corrections. It must not replace a reference decline with a large hand-designed evening rise unless the historical OT itself exhibits the same delayed response under a comparable load path.",
        ),
    ),
    "WIND": DatasetProfile(
        name="WIND",
        task="Forecast wind-farm power for the next 96 15-minute steps from 96 observed steps.",
        target="target, the wind-power output in the dataset scale (approximately 0 to 100, with small negative measurement noise possible).",
        domain_knowledge=(
            "Wind power is nonlinear in wind speed, bounded by turbine cut-in/rated/cut-out behavior, and may change rapidly under weather fronts.",
            "At 15-minute frequency, 96 steps are one day. Daily repetition is weaker than in temperature or load series, so weather forecasts deserve more weight than naive seasonality.",
            "Weather and wind-speed channels jointly characterize the resource regime, while their relationship with power remains nonlinear and state dependent.",
        ),
        historical_covariates=("pred_humidity", "pred_pressure", "pred_temp", "pred_w_dir", "pred_w_speed", "ture_w_speed"),
        future_known_covariates=("pred_humidity", "pred_pressure", "pred_temp", "pred_w_dir", "pred_w_speed", "ture_w_speed"),
        hard_bounds=(-2.0, 102.0),
        boundary_multiplier=12.0,
        level_shift_multiplier=7.0,
        range_multiplier=5.0,
        ramp_multiplier=16.0,
        seasonal_multiplier=8.0,
        covariate_directions={"pred_w_speed": 1},
        covariate_weights={"pred_w_speed": 1.0},
        covariate_roles={
            "pred_w_speed": "primary future wind-resource forecast and strongest directional driver away from turbine saturation or cut-out regimes",
            "pred_w_dir": "circular wind-direction forecast; useful for regime and wake context, not a linear signed correction",
            "pred_temp": "air-temperature forecast that can weakly modify air-density and weather-regime interpretation",
            "pred_pressure": "pressure forecast used as supporting air-density and weather-front context",
            "pred_humidity": "humidity forecast used as supporting weather-regime context",
            "ture_w_speed": "wind-speed exogenous channel that is visible over the complete horizon in this experiment",
        },
        correction_guidance=(
            "A large pred_w_speed regime shift with matching historical target association is meaningful correction guidance, but the power curve is nonlinear and may saturate or cut out.",
            "Wind direction is circular and the other weather fields are supporting context; they must not create a signed power correction without corroborating feature or wind-speed evidence.",
        ),
        situation_analysis_guidance=(
            "Part I must begin with future pred_w_speed regime and its local target association, then examine circular pred_w_dir and supporting temperature/pressure/humidity evidence for corroboration or conflict.",
            "The WIND situation conclusion must account for nonlinear power-curve saturation/cut-out and explicitly distinguish a weather-regime warning from a defensible signed power correction.",
        ),
        context_guided_reasoning=(
            "Part II should test whether auxiliary level, volatility, and ramps express the Part I wind-resource conclusion without violating physical bounds or treating daily repetition as dominant.",
            "Conflicting weather variables, weak wind-speed association, or saturation risk must reduce both correction magnitude and confidence while still permitting conservative local smoothing or boundary adjustment.",
        ),
    ),
    "NP": DatasetProfile(
        name="NP",
        task="Forecast Nordic-region day-ahead electricity price (OT) for the next 24 hourly steps from 168 observed hours.",
        target="OT, the hourly electricity-price target.",
        domain_knowledge=(
            "Electricity price combines strong 24-hour/168-hour demand cycles with nonlinear spikes and regime changes; negative values are possible and must not be clipped automatically.",
            "Grid-load and wind-power forecasts are available at the prediction origin. Higher load usually raises price pressure, while higher wind supply usually lowers it, all else equal.",
            "The 168-hour history covers one week, so same-hour daily and weekly anchors are meaningful but should not suppress genuine price spikes.",
        ),
        historical_covariates=("Grid load forecast", "Wind power forecast"),
        future_known_covariates=("Grid load forecast", "Wind power forecast"),
        hard_bounds=(-100.0, 400.0),
        boundary_multiplier=16.0,
        level_shift_multiplier=9.0,
        range_multiplier=8.0,
        ramp_multiplier=22.0,
        seasonal_multiplier=8.0,
        covariate_directions={"Grid load forecast": 1, "Wind power forecast": -1},
        covariate_weights={"Grid load forecast": 1.0, "Wind power forecast": 1.0},
        covariate_roles={
            "Grid load forecast": "future demand-pressure proxy; higher load tends to increase price scarcity pressure",
            "Wind power forecast": "future low-marginal-cost supply proxy; higher wind tends to reduce price pressure",
        },
        correction_guidance=(
            "Combine load and wind pressure rather than following either variable alone; opposing large shifts imply mixed and uncertain correction evidence.",
            "Price spikes are nonlinear, so exogenous pressure supports route/calibration choice but does not determine a pointwise price magnitude by itself.",
        ),
        situation_analysis_guidance=(
            "Part I must jointly evaluate future Grid load forecast and Wind power forecast against their local historical target associations, reporting whether scarcity pressures reinforce or offset one another.",
            "The NP situation conclusion should preserve legitimate negative prices and nonlinear spikes; exogenous balance can guide direction/confidence but cannot specify spike timing or amplitude.",
        ),
        context_guided_reasoning=(
            "Part II should compare the auxiliary 24-hour price shape, level, peaks, and same-hour anchors with the Part I load-wind balance conclusion.",
            "When exogenous pressure and auxiliary behavior conflict, retain explicit regime/spike uncertainty and restrict changes to smooth, evidence-named intervals rather than arbitrary individual hours.",
        ),
    ),
    "PJM": DatasetProfile(
        name="PJM",
        task="Forecast PJM day-ahead electricity price (OT) for the next 24 hourly steps from 168 observed hours.",
        target="OT, the hourly electricity-price target.",
        domain_knowledge=(
            "PJM price follows daily/weekly load cycles but can exhibit congestion-driven spikes; robust checks must allow rare extremes without accepting arbitrary discontinuities.",
            "System-load and COMED zonal-load forecasts are future-known covariates. Sustained load increases normally create upward price pressure.",
            "Negative prices are possible and are not by themselves a physical violation.",
        ),
        historical_covariates=("System load forecast", "Zonal COMED load foecast"),
        future_known_covariates=("System load forecast", "Zonal COMED load foecast"),
        hard_bounds=(-200.0, 500.0),
        boundary_multiplier=16.0,
        level_shift_multiplier=9.0,
        range_multiplier=8.0,
        ramp_multiplier=22.0,
        seasonal_multiplier=8.0,
        covariate_directions={"System load forecast": 1, "Zonal COMED load foecast": 1},
        covariate_weights={"System load forecast": 1.0, "Zonal COMED load foecast": 0.7},
        covariate_roles={
            "System load forecast": "system-wide demand-pressure proxy and primary load driver",
            "Zonal COMED load foecast": "regional demand proxy that can reinforce or localize system-load pressure",
        },
        correction_guidance=(
            "Concordant system and COMED load changes provide stronger directional guidance than either alone; divergence lowers confidence.",
            "Congestion and scarcity can decouple price from load, so even strong load pressure cannot specify spike timing or magnitude without auxiliary evidence.",
        ),
        situation_analysis_guidance=(
            "Part I must compare System load forecast with Zonal COMED load foecast, emphasizing concordance, divergence, and reliability relative to historical price association.",
            "The PJM situation conclusion may identify broad scarcity pressure but must preserve congestion-driven decoupling and cannot manufacture a specific price spike.",
        ),
        context_guided_reasoning=(
            "Part II should reconcile auxiliary peak hours and daily shape with joint system/zonal load pressure plus same-hour weekly anchors.",
            "Load-forecast disagreement or an auxiliary spike unsupported by context should reduce confidence and support a localized, tapered magnitude correction rather than an unexplained point edit.",
        ),
    ),
    "BE": DatasetProfile(
        name="BE",
        task="Forecast Belgian day-ahead electricity price (OT) for the next 24 hourly steps from 168 observed hours.",
        target="OT, the hourly electricity-price target.",
        domain_knowledge=(
            "Belgian prices have daily/weekly structure and occasional large spikes. Bounds must be broad enough to retain legitimate scarcity events.",
            "System-load and generation forecasts are future-known. Load raises scarcity pressure; generation availability generally offsets it, although fuel mix and interconnection can alter the response.",
            "Negative prices are legitimate market outcomes and must not be clipped merely for being negative.",
            "Load minus generation is an ordinal scarcity indicator, not a calibrated price equation: imports, interconnection constraints, renewable composition, bids, and marginal-unit costs can decouple the highest deficit hour from the highest price hour.",
            "When the routed predictor uses future load and generation, a second correction must address a residual conflict supported by price-history anchors.",
        ),
        historical_covariates=("Generation forecast", "System load forecast"),
        future_known_covariates=("Generation forecast", "System load forecast"),
        hard_bounds=(-200.0, 1000.0),
        boundary_multiplier=18.0,
        level_shift_multiplier=10.0,
        range_multiplier=10.0,
        ramp_multiplier=26.0,
        seasonal_multiplier=9.0,
        covariate_directions={"Generation forecast": -1, "System load forecast": 1},
        covariate_weights={"Generation forecast": 0.9, "System load forecast": 1.0},
        covariate_roles={
            "Generation forecast": "available-supply proxy; higher availability generally reduces scarcity pressure",
            "System load forecast": "future demand-pressure proxy; higher load generally raises scarcity pressure",
        },
        correction_guidance=(
            "Use the balance between load and generation rather than an isolated variable; same-direction scarcity signals provide the clearest correction pressure.",
            "Interconnection, fuel mix, negative-price hours, and spikes make the relationship nonlinear, so retain wide physical support and explicit uncertainty.",
            "Preserve the native reference's peak timing and magnitude by default. Never force the maximum deficit hour to become the maximum price hour, relocate a spike from balance ranking alone, or replace reference values with unsupported round price levels.",
            "For regular hours, corrections should normally stay within 10 EUR/MWh and within roughly half a robust target scale. A larger local edit requires both a repeated same-hour daily/weekly price analogue and coherent scarcity evidence, with tapered neighboring transitions.",
        ),
        situation_analysis_guidance=(
            "Part I must form a Belgian scarcity-balance view from future System load forecast and Generation forecast, checking whether their local empirical relations support the expected domain directions.",
            "The BE situation conclusion must allow negative prices and scarcity spikes while separating strong balance evidence from uncertainty due to interconnection and generation mix.",
            "Part I must distinguish ordinal scarcity timing from unknown price elasticity. If generation association conflicts with its domain direction or historical daily repeatability is weak, the conclusion must favor preserving the native price shape over deficit-driven peak relocation.",
        ),
        context_guided_reasoning=(
            "Part II should compare auxiliary level/peak structure with the Part I load-generation balance and with daily/weekly price anchors.",
            "An extreme must have coherent auxiliary and situation evidence; otherwise apply only a bounded, locally tapered magnitude/timing refinement and report the uncertainty without indiscriminate clipping.",
            "Part II must quote the actual same-hour historical anchor before materially changing a spike or trough. Without that anchor, use small residual nudges around the reference and do not invent a new intraday price curve.",
        ),
    ),
    "DE": DatasetProfile(
        name="DE",
        task="Forecast German day-ahead electricity price (OT) for the next 24 hourly steps from 168 observed hours.",
        target="OT, the hourly electricity-price target.",
        domain_knowledge=(
            "German power prices can be substantially negative under high renewable supply, so sign-based clipping would be incorrect.",
            "Wind-power and Amprion load forecasts are future-known. Wind supply usually pushes price downward; load usually pushes it upward.",
            "The weekly lookback supports daily and weekly anchors, but weather-driven renewable ramps can legitimately break simple repetition.",
        ),
        historical_covariates=("Wind power forecast", "Ampirion zonal load forecast"),
        future_known_covariates=("Wind power forecast", "Ampirion zonal load forecast"),
        hard_bounds=(-500.0, 500.0),
        boundary_multiplier=18.0,
        level_shift_multiplier=10.0,
        range_multiplier=10.0,
        ramp_multiplier=26.0,
        seasonal_multiplier=9.0,
        covariate_directions={"Wind power forecast": -1, "Ampirion zonal load forecast": 1},
        covariate_weights={"Wind power forecast": 1.0, "Ampirion zonal load forecast": 1.0},
        covariate_roles={
            "Wind power forecast": "renewable-supply proxy; higher wind generally pushes prices downward",
            "Ampirion zonal load forecast": "regional demand-pressure proxy; higher load generally pushes prices upward",
        },
        correction_guidance=(
            "Joint high wind and low load is meaningful downward-price pressure, while low wind and high load is meaningful upward pressure; conflicting shifts lower confidence.",
            "Negative prices are valid and may be supported by renewable oversupply, so sign alone is never a correction trigger.",
        ),
        situation_analysis_guidance=(
            "Part I must combine future Wind power forecast and Ampirion zonal load forecast, explicitly identifying renewable-oversupply, scarcity, or conflicting regimes and checking local association reliability.",
            "The DE situation conclusion must treat negative-price pressure as physically legitimate and avoid sign-based clipping or unsupported exact spike claims.",
        ),
        context_guided_reasoning=(
            "Part II should verify whether the auxiliary daily shape and sign express Part I's wind-load regime while respecting weekly anchors and possible renewable ramps.",
            "If context supports direction but not magnitude, the final decision must separate directional confidence from price-level and spike uncertainty.",
        ),
    ),
    "FR": DatasetProfile(
        name="FR",
        task="Forecast French day-ahead electricity price (OT) for the next 24 hourly steps from 168 observed hours.",
        target="OT, the hourly electricity-price target.",
        domain_knowledge=(
            "French price has daily/weekly load structure with occasional scarcity or cross-border events; a smooth anchor is useful but not absolute.",
            "System-load and generation forecasts are future-known. Higher load tends to raise price pressure, while stronger generation availability tends to reduce it.",
            "Negative prices are possible and should be retained when supported by the visible context.",
            "French spike magnitude and timing can be dominated by nuclear availability, imports, and cross-border constraints that are absent from the two visible covariates; net load therefore ranks broad pressure but cannot price or relocate a spike by itself.",
            "When the routed predictor uses future system load and generation, reapplying the same pressure as a second large shape correction risks double counting.",
        ),
        historical_covariates=("Generation forecast", "System load forecast"),
        future_known_covariates=("Generation forecast", "System load forecast"),
        hard_bounds=(-200.0, 500.0),
        boundary_multiplier=16.0,
        level_shift_multiplier=9.0,
        range_multiplier=8.0,
        ramp_multiplier=22.0,
        seasonal_multiplier=8.0,
        covariate_directions={"Generation forecast": -1, "System load forecast": 1},
        covariate_weights={"Generation forecast": 0.9, "System load forecast": 1.0},
        covariate_roles={
            "Generation forecast": "available domestic supply proxy; higher availability generally reduces price pressure",
            "System load forecast": "future demand-pressure proxy; higher load generally raises price pressure",
        },
        correction_guidance=(
            "Load-generation balance provides directional context, but nuclear availability, imports, and cross-border scarcity can weaken a simple two-variable mapping.",
            "Use exogenous evidence to support or challenge the auxiliary route, not to manufacture unsupported spike amplitudes or erase legitimate negative prices.",
            "Preserve reference spike timing and scale unless a recent same-hour price analogue with high daily repeatability corroborates a correction. The hour of maximum net load must not automatically become the price peak.",
            "At regular hours, keep corrections within about 10 EUR/MWh and half a robust target scale. A larger spike edit is allowed only when both a repeated historical same-hour spike/phase anchor and coherent exogenous pressure support its direction; otherwise retain the native extreme and express uncertainty.",
            "Do not replace reference segments with aesthetically rounded hand-picked levels. Apply residual, tapered changes to the native values and preserve local rank and curvature unless the historical analogue directly contradicts them.",
            "Electricity price is not a thermally continuous state: a legitimate 23:00-to-00:00 auction-price jump must not be removed merely to match the last observation. Adjust the day boundary only when same-weekday historical transitions and a large residual-scale violation jointly contradict it.",
            "The seven-day historical minimum or maximum is an empirical reference, not a clipping bound. Do not trim an otherwise coherent spike merely because it slightly exceeds that observed range.",
            "FR-specific no-edit rule: when no high-reliability repeated same-hour price anchor contradicts the native reference, preserving the affected reference hours exactly is preferable to mandatory micro-adjustment. Net-load ranking alone must not trigger midnight, midday, or spike edits, even if each proposed edit is numerically small.",
        ),
        situation_analysis_guidance=(
            "Part I must evaluate future System load forecast against Generation forecast as a French supply-demand balance, then test whether local target associations support the expected directions.",
            "The FR situation conclusion should state how nuclear/import/cross-border uncertainty limits correction magnitude while preserving legitimate negative or scarcity regimes.",
            "Part I must report whether the last several daily cycles place peaks at the same hour and whether daily repeatability is high enough to support spike-phase correction. Net-load conflict without this price-history corroboration permits only a small residual adjustment.",
        ),
        context_guided_reasoning=(
            "Part II should reconcile auxiliary level, daily peaks, and weekly anchors with the Part I load-generation conclusion rather than treating either source as absolute.",
            "Unsupported extremes or context conflicts must appear in uncertainty; material local corrections should identify their evidence, interval, direction, and transition, while small point-level continuity refinements may rely on neighborhood coherence.",
            "Part II must distinguish the successful case of correcting an overlarge/misphased spike against a strong recent same-hour analogue from the unsafe case of moving peaks solely to follow net load. State the analogue explicitly before any material spike transformation.",
        ),
    ),
}


@dataclass(frozen=True)
class CovariateSignal:
    name: str
    history_mean: float | None
    history_std: float | None
    history_last: float | None
    history_correlation: float | None
    future_mean: float | None
    future_min: float | None
    future_max: float | None
    future_change: float | None
    direction: int = 0


@dataclass(frozen=True)
class ExogenousSnapshot:
    dataset_name: str
    source_available: bool
    signals: tuple[CovariateSignal, ...] = ()
    note: str = ""
    history_timestamps: tuple[str, ...] = ()
    future_timestamps: tuple[str, ...] = ()
    covariate_columns: tuple[str, ...] = ()
    history_values: tuple[tuple[float, ...], ...] = ()
    future_values: tuple[tuple[float, ...], ...] = ()

    def by_name(self) -> dict[str, CovariateSignal]:
        return {signal.name: signal for signal in self.signals}

    @property
    def has_complete_future_window(self) -> bool:
        return bool(
            self.source_available
            and self.covariate_columns
            and self.history_timestamps
            and len(self.history_values) == len(self.history_timestamps)
            and self.future_timestamps
            and len(self.future_values) == len(self.future_timestamps)
            and all(len(row) == len(self.covariate_columns) for row in self.history_values)
            and all(len(row) == len(self.covariate_columns) for row in self.future_values)
        )

    def predictor_payload(self) -> dict[str, Any]:
        """Return the target-free covariate contract consumed by model_server."""
        if not self.has_complete_future_window:
            raise ValueError(f"Incomplete future-exogenous window for {self.dataset_name}: {self.note}")
        history_matrix = np.asarray(self.history_values, dtype=np.float64)
        future_matrix = np.asarray(self.future_values, dtype=np.float64)
        if not np.isfinite(history_matrix).all() or not np.isfinite(future_matrix).all():
            raise ValueError(f"Non-finite future-exogenous values for {self.dataset_name}")
        return {
            "historical_covariate_timestamps": list(self.history_timestamps),
            "future_exogenous_timestamps": list(self.future_timestamps),
            "historical_covariates": {
                name: history_matrix[:, index].tolist()
                for index, name in enumerate(self.covariate_columns)
            },
            "future_exogenous": {
                name: future_matrix[:, index].tolist()
                for index, name in enumerate(self.covariate_columns)
            },
        }


@dataclass(frozen=True)
class CovariateEvidence:
    name: str
    role: str
    regime_shift_z: float | None
    local_correlation: float | None
    domain_direction: int
    empirical_domain_relation: str
    reliability: str
    pressure_score: float | None
    interpretation: str


@dataclass(frozen=True)
class ForecastEvidenceSynthesis:
    dataset_name: str
    forecast_shift_z: float | None
    aggregate_exogenous_pressure: float | None
    correction_relationship: str
    auxiliary_diagnostics: tuple[str, ...]
    exogenous_analysis: tuple[str, ...]
    contextual_implications: tuple[str, ...]
    covariate_evidence: tuple[CovariateEvidence, ...] = ()

    def render(self) -> str:
        return "\n".join(
            [
                "### Linked evidence synthesis (target-blind)",
                "### Part I - Situation synthesis and analysis",
                "#### 1. Situation summary and exogenous-variable analysis",
                *[f"- {item}" for item in self.exogenous_analysis],
                "",
                "#### 2. Situation correction guidance and evidence basis",
                *[f"- {item}" for item in self.contextual_implications],
                "",
                "### Part II - Situation-guided forecasting reasoning",
                "#### 3. Auxiliary-forecast diagnostics to reconcile with Part I",
                *[f"- {item}" for item in self.auxiliary_diagnostics],
            ]
        )


def canonical_dataset_name(dataset_name: str | None) -> str:
    key = str(dataset_name or "").strip().upper()
    return "WIND" if key == "WIND" else key


def get_dataset_profile(dataset_name: str | None) -> DatasetProfile:
    key = canonical_dataset_name(dataset_name)
    if key not in DATASET_PROFILES:
        raise ValueError(f"Unsupported context dataset: {dataset_name!r}")
    return DATASET_PROFILES[key]


def _parse_history(time_series_data: str) -> tuple[list[datetime], np.ndarray]:
    timestamps: list[datetime] = []
    values: list[float] = []
    for line in str(time_series_data or "").splitlines():
        parts = line.strip().rsplit(maxsplit=1)
        if len(parts) != 2:
            continue
        try:
            timestamp = datetime.fromisoformat(parts[0].replace("T", " "))
            value = float(parts[1])
        except (ValueError, TypeError):
            continue
        if math.isfinite(value):
            timestamps.append(timestamp)
            values.append(value)
    return timestamps, np.asarray(values, dtype=np.float64)


def infer_future_timestamps(time_series_data: str, horizon: int) -> list[datetime]:
    timestamps, _ = _parse_history(time_series_data)
    if not timestamps or horizon <= 0:
        return []
    positive = [right - left for left, right in zip(timestamps, timestamps[1:]) if right > left]
    step = sorted(positive)[len(positive) // 2] if positive else timedelta(hours=1)
    return [timestamps[-1] + step * (index + 1) for index in range(int(horizon))]


def _robust_scale(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median))) * 1.4826
    q25, q75 = np.quantile(finite, [0.25, 0.75])
    return max(mad, float((q75 - q25) / 1.349), abs(median) * 0.02, 1e-6)


def _sample_feature_lines(time_series_data: str, daily_period: int | None) -> list[str]:
    _, values = _parse_history(time_series_data)
    if values.size == 0:
        return ["- Target sample could not be parsed; do not invent sample statistics."]
    recent_window = min(values.size, max(8, int(daily_period or 24)))
    recent = values[-recent_window:]
    slope = float(np.polyfit(np.arange(recent.size), recent, 1)[0]) if recent.size >= 2 else 0.0
    diffs = np.diff(values)
    scale = _robust_scale(values)
    diff_scale = _robust_scale(diffs) if diffs.size else 0.0
    lines = [
        f"- Target level: last={values[-1]:.6g}, history_mean={np.mean(values):.6g}, history_median={np.median(values):.6g}, robust_scale={scale:.6g}.",
        f"- Target dynamics: recent_window={recent_window}, recent_mean={np.mean(recent):.6g}, recent_slope_per_step={slope:.6g}, robust_diff_scale={diff_scale:.6g}.",
        f"- Target range: history_min={np.min(values):.6g}, history_max={np.max(values):.6g}; use this as adaptive evidence, not as a hard clipping interval.",
    ]
    if daily_period and values.size >= 2 * daily_period:
        left = values[-2 * daily_period : -daily_period]
        right = values[-daily_period:]
        corr = float(np.corrcoef(left, right)[0, 1]) if np.std(left) > 1e-12 and np.std(right) > 1e-12 else 0.0
        lines.append(f"- Daily repeatability: correlation between the last two complete daily cycles={corr:.4f}.")
    else:
        lines.append("- Daily repeatability: insufficient complete cycles in this lookback; avoid claiming strong daily stability from the sample alone.")
    return lines


def _raw_candidates(dataset: str, project_root: Path) -> list[Path]:
    raw = project_root / "datasets" / "RAW"
    if dataset in {"ETTH1", "ETTH2", "ETTM1", "ETTM2"}:
        filename = {
            "ETTH1": "ETTh1.csv",
            "ETTH2": "ETTh2.csv",
            "ETTM1": "ETTm1.csv",
            "ETTM2": "ETTm2.csv",
        }[dataset]
        return [raw / "ETT-small" / filename]
    if dataset == "WIND":
        return [raw / "Wind" / "wind.csv"]
    return [raw / dataset / f"EPF_{dataset}_{split}.csv" for split in ("train", "val", "test")]


@lru_cache(maxsize=12)
def _load_raw_frame(dataset: str, project_root_text: str):
    import pandas as pd

    project_root = Path(project_root_text)
    candidates = _raw_candidates(dataset, project_root)
    existing = [path for path in candidates if path.is_file()]
    if not existing:
        return None
    frames = [pd.read_csv(path) for path in existing]
    frame = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    frame.columns = [str(column).strip() for column in frame.columns]
    date_column = "date" if "date" in frame.columns else frame.columns[0]
    frame["__timestamp"] = pd.to_datetime(frame[date_column], errors="coerce")
    frame = frame.dropna(subset=["__timestamp"]).sort_values("__timestamp")
    return frame.drop_duplicates(subset=["__timestamp"], keep="last").reset_index(drop=True)


def collect_exogenous_snapshot(
    *,
    dataset_name: str,
    time_series_data: str,
    forecast_horizon: int,
    project_root: str | Path | None = None,
) -> ExogenousSnapshot:
    profile = get_dataset_profile(dataset_name)
    history_timestamps, history_values = _parse_history(time_series_data)
    future_timestamps = infer_future_timestamps(time_series_data, forecast_horizon)
    if not history_timestamps:
        return ExogenousSnapshot(profile.name, False, note="Historical timestamps were not parseable.")
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    try:
        frame = _load_raw_frame(profile.name, str(root.resolve()))
    except Exception as exc:
        return ExogenousSnapshot(profile.name, False, note=f"Raw covariate lookup failed safely: {type(exc).__name__}.")
    if frame is None:
        return ExogenousSnapshot(profile.name, False, note="Raw covariate source was not found; only static covariate roles are available.")

    import pandas as pd

    covariate_columns = tuple(profile.historical_covariates)
    indexed = frame.set_index("__timestamp", drop=False)
    history_index = pd.DatetimeIndex([timestamp.replace(tzinfo=None) for timestamp in history_timestamps])
    future_index = pd.DatetimeIndex([timestamp.replace(tzinfo=None) for timestamp in future_timestamps])
    missing_columns = [name for name in covariate_columns if name not in frame.columns]
    if missing_columns:
        return ExogenousSnapshot(
            profile.name,
            False,
            note=f"Raw covariate source is missing columns: {missing_columns}.",
        )

    # Select only exogenous columns before looking up future timestamps. This is
    # the hard target-leakage boundary for both prompt and predictor payloads.
    exogenous_indexed = indexed.loc[:, list(covariate_columns)]
    history_frame = exogenous_indexed.reindex(history_index)
    future_frame = exogenous_indexed.reindex(future_index)
    numeric_history = history_frame.apply(pd.to_numeric, errors="coerce")
    numeric_future = future_frame.apply(pd.to_numeric, errors="coerce")
    history_matrix = numeric_history.to_numpy(dtype=np.float64, copy=True)
    future_matrix = numeric_future.to_numpy(dtype=np.float64, copy=True)
    complete = bool(
        len(history_matrix) == len(history_timestamps)
        and len(future_matrix) == len(future_timestamps)
        and history_matrix.size
        and future_matrix.size
        and np.isfinite(history_matrix).all()
        and np.isfinite(future_matrix).all()
    )

    signals: list[CovariateSignal] = []
    target_history = np.asarray(history_values, dtype=np.float64)
    for name in covariate_columns:
        hist = numeric_history[name].to_numpy(dtype=np.float64)
        hist = hist[np.isfinite(hist)]
        correlation = None
        paired_count = min(len(hist), len(target_history))
        if paired_count >= 3:
            paired_covariate = hist[-paired_count:]
            paired_target = target_history[-paired_count:]
            finite = np.isfinite(paired_covariate) & np.isfinite(paired_target)
            if (
                int(np.sum(finite)) >= 3
                and np.std(paired_covariate[finite]) > 1e-12
                and np.std(paired_target[finite]) > 1e-12
            ):
                correlation = float(np.corrcoef(paired_covariate[finite], paired_target[finite])[0, 1])
        future = numeric_future[name].to_numpy(dtype=np.float64)
        future = future[np.isfinite(future)]
        signals.append(
            CovariateSignal(
                name=name,
                history_mean=float(np.mean(hist)) if hist.size else None,
                history_std=float(np.std(hist)) if hist.size else None,
                history_last=float(hist[-1]) if hist.size else None,
                history_correlation=correlation,
                future_mean=float(np.mean(future)) if future.size else None,
                future_min=float(np.min(future)) if future.size else None,
                future_max=float(np.max(future)) if future.size else None,
                future_change=float(future[-1] - future[0]) if future.size >= 2 else None,
                direction=int(profile.covariate_directions.get(name, 0)),
            )
        )
    note = (
        f"Matched {int(np.all(np.isfinite(history_matrix), axis=1).sum())}/{len(history_timestamps)} "
        f"historical rows and {int(np.all(np.isfinite(future_matrix), axis=1).sum())}/"
        f"{len(future_timestamps)} complete future-exogenous rows."
    )
    return ExogenousSnapshot(
        profile.name,
        complete,
        tuple(signals),
        note=note,
        history_timestamps=tuple(timestamp.strftime("%Y-%m-%d %H:%M:%S") for timestamp in history_index),
        future_timestamps=tuple(timestamp.strftime("%Y-%m-%d %H:%M:%S") for timestamp in future_index),
        covariate_columns=covariate_columns,
        history_values=tuple(tuple(float(value) for value in row) for row in history_matrix),
        future_values=tuple(tuple(float(value) for value in row) for row in future_matrix),
    )


def _fmt(value: float | None) -> str:
    return "unavailable" if value is None or not math.isfinite(value) else f"{value:.6g}"


def _direction_word(direction: int) -> str:
    if direction > 0:
        return "upward"
    if direction < 0:
        return "downward"
    return "non-directional"


def _analyze_covariate_signal(profile: DatasetProfile, signal: CovariateSignal) -> CovariateEvidence:
    role = profile.covariate_roles.get(signal.name, "dataset covariate")
    regime_z = None
    if (
        signal.history_mean is not None
        and signal.history_std is not None
        and signal.future_mean is not None
        and math.isfinite(signal.history_mean)
        and math.isfinite(signal.history_std)
        and math.isfinite(signal.future_mean)
        and abs(signal.history_std) > 1e-8
    ):
        regime_z = (signal.future_mean - signal.history_mean) / abs(signal.history_std)

    correlation = signal.history_correlation
    if correlation is not None and not math.isfinite(correlation):
        correlation = None
    direction = int(profile.covariate_directions.get(signal.name, signal.direction))
    pressure = None
    if direction == 0:
        relation = "context_only"
        reliability = "context-only"
        interpretation = (
            f"Role: {role}. It can refine regime interpretation, but the profile does not "
            "assign it an independent signed target correction."
        )
    elif regime_z is None:
        relation = "future_regime_unavailable"
        reliability = "unavailable"
        interpretation = (
            f"Role: {role}. A signed domain relation exists, but no complete, permitted "
            "future regime shift is available for this sample."
        )
    else:
        abs_corr = abs(correlation) if correlation is not None else 0.0
        if correlation is None:
            relation = "domain_only"
            reliability_value = 0.30
            reliability = "low (domain prior only)"
        elif abs_corr < 0.20:
            relation = "weak_local_association"
            reliability_value = 0.25
            reliability = "low (weak local association)"
        elif correlation * direction > 0:
            relation = "empirical_domain_agreement"
            reliability_value = min(0.95, max(0.45, abs_corr))
            reliability = "high" if abs_corr >= 0.60 else "moderate"
        else:
            relation = "empirical_domain_conflict"
            reliability_value = 0.0
            reliability = "withheld (local association conflicts with domain direction)"
        weight = max(0.0, float(profile.covariate_weights.get(signal.name, 1.0)))
        pressure = float(np.clip(regime_z, -3.0, 3.0) * direction * reliability_value * weight)
        if relation == "empirical_domain_conflict":
            interpretation = (
                f"Role: {role}. The future mean shifts {regime_z:+.2f} historical standard "
                f"deviations, but local target correlation {_fmt(correlation)} conflicts with "
                f"the domain {_direction_word(direction)} relation; directional pressure is "
                "withheld rather than forcing a correction."
            )
        else:
            interpretation = (
                f"Role: {role}. The future mean shifts {regime_z:+.2f} historical standard "
                f"deviations; local target correlation={_fmt(correlation)}, relation={relation}, "
                f"reliability={reliability}, weighted target pressure={pressure:+.2f}."
            )
    return CovariateEvidence(
        name=signal.name,
        role=role,
        regime_shift_z=regime_z,
        local_correlation=correlation,
        domain_direction=direction,
        empirical_domain_relation=relation,
        reliability=reliability,
        pressure_score=pressure,
        interpretation=interpretation,
    )


def _relationship_between_pressure_and_forecast(
    pressure: float | None,
    forecast_shift_z: float | None,
) -> str:
    if pressure is None or abs(pressure) < 0.35:
        return "weak_or_mixed_context"
    if forecast_shift_z is None or abs(forecast_shift_z) < 0.35:
        return "context_pressure_not_expressed"
    if pressure * forecast_shift_z > 0:
        return "context_supports_auxiliary"
    return "context_contradicts_auxiliary"


def build_forecast_evidence_synthesis(
    *,
    dataset_name: str,
    historical_data: str,
    prediction_text: str,
    exogenous_snapshot: ExogenousSnapshot | None,
    daily_period: int | None,
    selected_model: str | None = None,
    calibration: str | None = None,
) -> ForecastEvidenceSynthesis:
    """Compare an auxiliary baseline with target-blind context for final refinement."""
    profile = get_dataset_profile(dataset_name)
    _, history = _parse_history(historical_data)
    _, prediction = _parse_history(prediction_text)
    auxiliary: list[str] = []
    exogenous: list[str] = []
    contextual: list[str] = []
    route = selected_model or "unrecorded"
    calibration_name = calibration or "none"
    auxiliary.append(f"Accepted route={route}, global_calibration={calibration_name}.")

    forecast_shift_z = None
    if history.size == 0 or prediction.size == 0:
        auxiliary.append(
            "Finite history or auxiliary values are unavailable, so numerical consistency cannot be synthesized."
        )
    else:
        level_scale = _robust_scale(history)
        diff_scale = _robust_scale(np.diff(history)) if history.size >= 2 else level_scale
        recent_window = min(history.size, max(8, int(daily_period or 24)))
        recent_level = float(np.mean(history[-recent_window:]))
        forecast_shift_z = float(np.mean(prediction) - recent_level) / max(level_scale, 1e-6)
        boundary_z = abs(float(prediction[0] - history[-1])) / max(diff_scale, 0.15 * level_scale, 1e-6)
        history_range = max(float(np.quantile(history, 0.95) - np.quantile(history, 0.05)), level_scale)
        forecast_range_ratio = float(np.max(prediction) - np.min(prediction)) / max(history_range, 1e-6)
        forecast_slope_z = (
            float(np.polyfit(np.arange(prediction.size), prediction, 1)[0]) / max(level_scale, 1e-6)
            if prediction.size >= 2
            else 0.0
        )
        auxiliary.append(
            f"Relative to the last {recent_window}-step historical baseline, auxiliary mean shift="
            f"{forecast_shift_z:+.2f} robust target scales, boundary gap={boundary_z:.2f} adaptive "
            f"difference scales, range ratio={forecast_range_ratio:.2f}, and slope="
            f"{forecast_slope_z:+.3f} robust scales per step."
        )
        if daily_period and history.size >= daily_period and prediction.size >= daily_period:
            latest_cycle = history[-daily_period:]
            first_cycle = prediction[:daily_period]
            phase_error_z = float(np.median(np.abs(first_cycle - latest_cycle))) / max(level_scale, 1e-6)
            if history.size >= 2 * daily_period:
                previous_cycle = history[-2 * daily_period : -daily_period]
                if np.std(previous_cycle) > 1e-12 and np.std(latest_cycle) > 1e-12:
                    repeatability = float(np.corrcoef(previous_cycle, latest_cycle)[0, 1])
                    repeatability_text = f"historical daily repeatability={repeatability:.3f}"
                else:
                    repeatability_text = "historical daily repeatability is degenerate"
            else:
                repeatability_text = "only one complete historical daily cycle is visible"
            auxiliary.append(
                f"Daily-phase comparison: first forecast cycle differs from the latest observed "
                f"cycle by median {phase_error_z:.2f} robust scales; {repeatability_text}."
            )
        else:
            auxiliary.append("A complete daily phase comparison is unavailable for this sample contract.")

    evidence: list[CovariateEvidence] = []
    if exogenous_snapshot is None or not exogenous_snapshot.source_available:
        exogenous.append("Raw covariate evidence is unavailable; do not invent exogenous correction pressure.")
    elif not profile.future_known_covariates:
        exogenous.append(
            "This dataset exposes no future-known covariates. Historical cross-variable associations "
            "can explain the observed regime but cannot support a sample-specific directional horizon correction."
        )
    else:
        by_name = exogenous_snapshot.by_name()
        for name in profile.future_known_covariates:
            signal = by_name.get(name)
            if signal is None:
                exogenous.append(f"{name}: permitted by profile but missing from the matched sample; no pressure assigned.")
                continue
            item = _analyze_covariate_signal(profile, signal)
            evidence.append(item)
            exogenous.append(f"{name}: {item.interpretation}")
        exogenous.append(
            "All correlations above are local historical associations, not causal coefficients; "
            "future target values are absent from this analysis."
        )

    usable_pressures = [item.pressure_score for item in evidence if item.pressure_score is not None]
    aggregate_pressure = float(np.mean(usable_pressures)) if usable_pressures else None
    relationship = _relationship_between_pressure_and_forecast(aggregate_pressure, forecast_shift_z)
    if aggregate_pressure is None:
        contextual.append(
            "No defensible signed exogenous aggregate is available; context does not authorize an "
            "independent directional correction to the auxiliary forecast."
        )
    else:
        strength = "strong" if abs(aggregate_pressure) >= 1.0 else "moderate" if abs(aggregate_pressure) >= 0.35 else "weak"
        contextual.append(
            f"The reliability-weighted exogenous aggregate is {aggregate_pressure:+.2f} ({strength} "
            f"{_direction_word(1 if aggregate_pressure > 0 else -1)} target pressure)."
        )
    relationship_text = {
        "weak_or_mixed_context": (
            "The available context is weak, mixed, or non-directional. Use it to limit the "
            "magnitude of refinement: prefer small smooth boundary, phase, amplitude, or "
            "segment-level adjustments instead of leaving the baseline mechanically unchanged."
        ),
        "context_pressure_not_expressed": (
            "Directional context is present but is not materially expressed in the auxiliary level. "
            "Apply a cautious directional refinement to the implicated intervals, accounting for "
            "lag and uncertainty rather than imposing one horizon-wide offset."
        ),
        "context_supports_auxiliary": (
            "The contextual pressure and auxiliary level shift point in the same direction. Preserve "
            "that supported direction while refining local amplitude, timing, boundary, and event "
            "shape where the complete covariate path or temporal diagnostics justify it."
        ),
        "context_contradicts_auxiliary": (
            "The contextual pressure and auxiliary level shift oppose one another. Reconsider the route "
            "or coarse calibration when the hard-rule gate fires; otherwise apply a conservative, "
            "localized counter-correction to the implicated intervals and state the contradiction as "
            "material uncertainty."
        ),
    }[relationship]
    contextual.append(relationship_text)
    contextual.extend(profile.correction_guidance)
    contextual.append(
        "The auxiliary path is a baseline rather than a terminal target. Stage 3 should always perform "
        "an evidence-proportional refinement: weak evidence yields micro-adjustments, strong coherent "
        "evidence yields larger targeted segment corrections. Material local edits should name their "
        "evidence; small point-level micro-adjustments may instead rely on neighborhood and shape coherence."
    )
    return ForecastEvidenceSynthesis(
        dataset_name=profile.name,
        forecast_shift_z=forecast_shift_z,
        aggregate_exogenous_pressure=aggregate_pressure,
        correction_relationship=relationship,
        auxiliary_diagnostics=tuple(auxiliary),
        exogenous_analysis=tuple(exogenous),
        contextual_implications=tuple(contextual),
        covariate_evidence=tuple(evidence),
    )


def render_exogenous_snapshot(profile: DatasetProfile, snapshot: ExogenousSnapshot) -> str:
    lines = [
        f"- Historical covariates: {', '.join(profile.historical_covariates) if profile.historical_covariates else 'none'}.",
        "- Future exogenous variables are provided and visible.",
        f"- Future-known covariates: {', '.join(profile.future_known_covariates)}.",
    ]
    lines.append(f"- Lookup status: {snapshot.note}")
    for guidance in profile.correction_guidance:
        lines.append(f"- Dataset correction contract: {guidance}")
    for signal in snapshot.signals:
        history_text = (
            f"hist_mean={_fmt(signal.history_mean)}, hist_std={_fmt(signal.history_std)}, "
            f"hist_last={_fmt(signal.history_last)}, hist_target_corr={_fmt(signal.history_correlation)}"
        )
        if signal.name in profile.future_known_covariates:
            future_text = (
                f"future_mean={_fmt(signal.future_mean)}, future_min={_fmt(signal.future_min)}, "
                f"future_max={_fmt(signal.future_max)}, future_first_to_last_change={_fmt(signal.future_change)}"
            )
        else:
            future_text = "future values unavailable by contract"
        role = profile.covariate_roles.get(signal.name, "dataset covariate")
        lines.append(f"- {signal.name} ({role}): {history_text}; {future_text}.")
        if signal.name in profile.future_known_covariates:
            evidence = _analyze_covariate_signal(profile, signal)
            lines.append(f"  Pre-forecast interpretation: {evidence.interpretation}")
    if snapshot.has_complete_future_window:
        lines.extend(
            [
                "- Complete future-window exogenous matrix:",
                "```csv",
                "timestamp," + ",".join(snapshot.covariate_columns),
                *[
                    timestamp + "," + ",".join(f"{value:.10g}" for value in row)
                    for timestamp, row in zip(
                        snapshot.future_timestamps,
                        snapshot.future_values,
                        strict=True,
                    )
                ],
                "```",
            ]
        )
    return "\n".join(lines)


def build_situation_information(
    *,
    dataset_name: str,
    time_series_data: str,
    lookback_window: int,
    forecast_horizon: int,
    daily_period: int | None,
    weekly_period: int | None,
    project_root: str | Path | None = None,
) -> tuple[str, ExogenousSnapshot]:
    profile = get_dataset_profile(dataset_name)
    history_timestamps, _ = _parse_history(time_series_data)
    future_timestamps = infer_future_timestamps(time_series_data, forecast_horizon)
    snapshot = collect_exogenous_snapshot(
        dataset_name=profile.name,
        time_series_data=time_series_data,
        forecast_horizon=forecast_horizon,
        project_root=project_root,
    )
    if not snapshot.has_complete_future_window:
        raise RuntimeError(
            f"Complete future exogenous variables are required for {profile.name}: {snapshot.note}"
        )
    observed_range = (
        f"{history_timestamps[0]:%Y-%m-%d %H:%M:%S} to {history_timestamps[-1]:%Y-%m-%d %H:%M:%S}"
        if history_timestamps
        else "unknown"
    )
    forecast_range = (
        f"{future_timestamps[0]:%Y-%m-%d %H:%M:%S} to {future_timestamps[-1]:%Y-%m-%d %H:%M:%S}"
        if future_timestamps
        else "unknown"
    )
    block = "\n".join(
        [
            "### Task information",
            f"- {profile.task}",
            f"- Target semantics: {profile.target}",
            f"- Contract: lookback={int(lookback_window)}, horizon={int(forecast_horizon)}, daily_period={daily_period or 'unknown'}, weekly_period={weekly_period or 'unknown'}.",
            "",
            "### Date and forecast-origin information",
            f"- Observed timestamp range: {observed_range}.",
            f"- Forecast timestamp range: {forecast_range}.",
            "- Treat these timestamps as the only current sample date context; do not substitute the wall-clock date.",
            "",
            "### Dataset-specific domain knowledge",
            *[f"- {item}" for item in profile.domain_knowledge],
            "",
            "### Dataset-specific Part I analysis focus",
            *[f"- {item}" for item in profile.situation_analysis_guidance],
            "",
            "### Dataset-specific Part II reasoning focus",
            *[f"- {item}" for item in profile.context_guided_reasoning],
            "",
            "### Sample-specific target features",
            *_sample_feature_lines(time_series_data, daily_period),
            "",
            "### Exogenous-variable information (target-blind)",
            render_exogenous_snapshot(profile, snapshot),
        ]
    )
    return block, snapshot


def snapshot_to_mapping(snapshot: ExogenousSnapshot) -> dict[str, Any]:
    return {
        "dataset_name": snapshot.dataset_name,
        "source_available": snapshot.source_available,
        "note": snapshot.note,
        "history_timestamps": list(snapshot.history_timestamps),
        "future_timestamps": list(snapshot.future_timestamps),
        "covariate_columns": list(snapshot.covariate_columns),
        "history_values": [list(row) for row in snapshot.history_values],
        "future_values": [list(row) for row in snapshot.future_values],
        "signals": {
            signal.name: {
                "history_mean": signal.history_mean,
                "history_std": signal.history_std,
                "history_last": signal.history_last,
                "history_correlation": signal.history_correlation,
                "future_mean": signal.future_mean,
                "future_min": signal.future_min,
                "future_max": signal.future_max,
                "future_change": signal.future_change,
                "direction": signal.direction,
            }
            for signal in snapshot.signals
        },
    }
