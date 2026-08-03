# CastFSR:  A Fast–Slow–Reflect Agentic Reasoning Framework for Context-Aware Time Series Forecasting

CastFSR is a Fast--Slow--Reflect agentic forecasting framework for
target-blind time-series prediction. It combines numerical forecast priors,
future-known contextual evidence, and reflective domain checks to produce
accurate and explainable forecasts across long-term and short-term settings.

<p align="center">
  <img src="assets/0-Motivation.png" alt="CastFSR motivation: fast forecasting, slow deliberation, and reflective evaluation" width="96%">
</p>

## 🔍 Overview

Existing LLM-based forecasting methods often treat each instance as an isolated
reasoning problem, which makes it difficult to integrate numerical priors,
future-known context, and domain constraints in a controlled way. CastFSR
introduces a structured Fast--Slow--Reflect paradigm:

**Fast-thinking Forecasting:** Profiles the historical signal and selects a
numerical forecaster from ARIMA, DLinear, PatchTST, iTransformer, and Chronos2
to obtain an initial forecast prior.

**Slow Deliberative Reasoning:** Uses future-known contextual variables, such
as calendar effects, weather conditions, external events, and exogenous
features, to make evidence-supported local forecast adjustments.

**Reflective Evaluation:** Validates the revised forecast with temporal,
contextual, timestamp, numerical, and domain-constraint checks before returning
the final prediction.

`CastFSR-Zero` uses an external general-purpose LLM coordinator without
task-specific parameter updates. `CastFSR-R1` uses Qwen3-4B with the two-stage
SFT plus GRPO training recipe recorded in `configs/castfsr_r1.yaml`.

<p align="center">
  <img src="assets/1-Framework.png" alt="CastFSR framework" width="96%">
</p>

## ✨ Key Features

✅ **Fast--Slow--Reflect Workflow:** Separates numerical extrapolation,
context-aware reasoning, and reflective validation into auditable stages.

🔗 **Autonomous Predictor Selection:** Routes each instance to a suitable
forecasting model according to temporal statistics, within-channel dynamics,
forecast residuals, data quality, and event summaries.

🔄 **Contextual Forecast Revision:** Uses future-known evidence to reshape local
forecast behavior while preserving useful structure from the numerical prior.

🧠 **Knowledge-Constrained Reflection:** Applies consistency and domain checks,
such as non-negativity constraints for wind-power generation, to refine invalid
or implausible predictions.

📊 **Paper-Aligned Runtime:** Provides the prompt protocol, predictor service,
reward implementation, training configuration, and contract tests used by the
reported CastFSR-Zero and CastFSR-R1 workflows.

🏆 **Strong Benchmark Performance:** Achieves competitive or best results
against statistical methods, neural forecasters, time-series foundation models,
and LLM-based forecasting agents on long-term and short-term benchmarks.

## 🚀 Getting Started

### 1. Environment Setup

Python 3.11 is recommended.

```bash
pip install -r requirements.txt
source activate_workspace.sh
```

NPU training additionally requires a hardware-compatible CANN, `torch-npu`,
vLLM, and MindSpeed installation. These platform packages are not installed by
the generic requirements file.

### 2. Prepare Data

Place prepared Parquet splits under `datasets/RL/<DATASET>/`, where `DATASET`
is one of `ETTH1`, `ETTH2`, `ETTM1`, `ETTM2`, `Wind`, `DE`, `FR`, `NP`, `BE`,
or `PJM`.

Each dataset directory should contain:

```text
train.parquet
val.parquet
test.parquet
```

Long-term forecasting tasks use look-back/horizon `96/96`. Short-term
electricity-price forecasting tasks use `168/24`. The target column is
`target`; timestamps are stored in `date` or `timestamp`; other numeric columns
are treated as contextual variables.

### 3. Prepare Predictor Checkpoints

ARIMA requires no checkpoint. Other predictors use the following layout:

```text
models/
  dlinear/<DATASET>/{config.json,checkpoint.pth}
  patchtst/<DATASET>/{config.json,checkpoint.pth}
  itransformer/<DATASET>/{config.json,checkpoint.pth}
  chronos2/                         pretrained Chronos2 model directory
```

Useful environment variables:

```bash
export CASTFSR_MODELS_ROOT=/path/to/models
export TSL_LIBRARY_PATH=/path/to/Time-Series-Library
export CHRONOS2_MODEL_PATH=/path/to/chronos2
```

### 4. Start the Predictor Service

```bash
python -m recipe.time_series_forecast.model_server --device cpu --port 8996
```

The agent uses `MODEL_SERVICE_URL=http://127.0.0.1:8996` by default.

### 5. Run Preflight Checks

```bash
python scripts/check_external_assets.py --profile source
pytest -q tests/test_paper_alignment.py
bash scripts/check_anonymity.sh
```

For a complete local reproduction after preparing datasets and checkpoints:

```bash
python scripts/check_external_assets.py --profile all
```

Then start the predictor service, launch the configured SFT/GRPO jobs with
`configs/castfsr_r1.yaml`, and evaluate each dataset split with the strict
timestamp-value output contract used by the reward module.

## 📊 Benchmark Results

CastFSR is evaluated on long-term forecasting datasets
`ETTH1`, `ETTH2`, `ETTM1`, `ETTM2`, and `Wind`, plus short-term
electricity-price forecasting datasets `BE`, `DE`, `FR`, `NP`, and `PJM`.

The main table compares CastFSR with statistical methods, neural forecasters,
time-series foundation models, and LLM-based forecasting agents using MSE and
MAE.

<p align="center">
  <img src="assets/2-Main-Results.png" alt="Main forecasting results" width="96%">
</p>

## 🧪 Ablation Study

The ablation study validates the contribution of each stage in the
Fast--Slow--Reflect workflow. Removing fast-thinking forecasting weakens the
numerical prior, removing slow deliberative reasoning reduces contextual
correction, and removing reflective evaluation leaves more invalid or
implausible forecasts uncorrected.

<p align="center">
  <img src="assets/3-Ablation.png" alt="CastFSR ablation results" width="96%">
</p>

## 🔎 Analysis

### Predictor Selection

CastFSR does not rely on a single globally best model. It selects different
predictors according to instance-level feature tools and temporal diagnostics.

<p align="center">
  <img src="assets/4-tool.png" alt="Model-selection percentage across feature tools" width="96%">
</p>

<p align="center">
  <img src="assets/4-model.png" alt="CastFSR predictor-selection comparison" width="72%">
</p>

### Contextual Adjustment

Future-known contextual variables can trigger localized forecast revisions
while retaining the useful shape of the numerical prior.

<p align="center">
  <img src="assets/5-feature.png" alt="Feature-level contextual forecast adjustment examples" width="72%">
</p>

### Qualitative Case

The wind-power case shows how CastFSR first builds a Chronos2 prior, then uses
future meteorological context to correct an overly deep midday trough, and
finally enforces the non-negativity constraint during reflection.

<p align="center">
  <img src="assets/6-case.png" alt="CastFSR end-to-end qualitative case" width="96%">
</p>

## 📁 Project Structure

```text
arft/                              SFT/GRPO agent training runtime
recipe/time_series_forecast/       CastFSR workflow, prompts, tools, reward
recipe/time_series_forecast/model_server.py
                                   Unified numerical predictor service
configs/castfsr_r1.yaml            Reported training and task settings
scripts/check_external_assets.py   Dataset/model preflight audit
scripts/check_anonymity.sh         Anonymous-package audit
tests/test_paper_alignment.py      Lightweight contract tests
assets/                            README figures and result visualizations
verl/                              Vendored third-party training runtime
```

