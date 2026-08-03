#!/usr/bin/env python3
"""Audit the external assets required by the anonymous supplement."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


DATASETS = ("ETTH1", "ETTH2", "ETTM1", "ETTM2", "Wind", "DE", "FR", "NP", "BE", "PJM")
CHECKPOINT_PREDICTORS = ("dlinear", "patchtst", "itransformer", "chronos2")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("source", "data", "predictors", "all"), default="all")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    checks: list[dict[str, object]] = []

    def add(name: str, path: Path, required: bool = True) -> None:
        checks.append({"name": name, "path": str(path), "required": required, "ok": path.exists()})

    if args.profile in {"source", "all"}:
        add("agent_flow", root / "recipe/time_series_forecast/time_series_forecast_agent_flow.py")
        add("predictor_service", root / "recipe/time_series_forecast/model_server.py")
        add("training_config", root / "configs/castfsr_r1.yaml")
    if args.profile in {"data", "all"}:
        for dataset in DATASETS:
            for split in ("train", "val", "test"):
                add(f"data:{dataset}:{split}", root / f"datasets/RL/{dataset}/{split}.parquet")
    if args.profile in {"predictors", "all"}:
        models_root = Path(os.environ.get("CASTFSR_MODELS_ROOT", root / "models")).expanduser()
        for model in CHECKPOINT_PREDICTORS:
            add(f"predictor:{model}", models_root / model, required=False)

    failed = [item for item in checks if item["required"] and not item["ok"]]
    if args.json:
        print(json.dumps({"checks": checks, "ok": not failed}, indent=2))
    else:
        for item in checks:
            status = "OK" if item["ok"] else ("MISSING" if item["required"] else "OPTIONAL")
            print(f"[{status:8}] {item['name']}: {item['path']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
