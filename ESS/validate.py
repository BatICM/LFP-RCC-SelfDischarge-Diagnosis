"""Run external validation for the ESS battery cases."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from train_model import AECNNLSTM, SequenceAutoencoder, normalize_features

PROJECT_ROOT = Path(__file__).resolve().parent
VALIDATION_DIR = PROJECT_ROOT / "data" / "processed" / "validation"
APPLICATION = "ess"
SEQUENCE_LENGTH = 60
CELL_COUNT = 416
DEFAULT_RCC = 9.27
DEFAULT_CUSUM = 6
CASE_DEVICES = {"normal": "1-18", "fault": "11-2"}


def save_case(path, features, targets, cycle_ids, window_end):
    """Save aligned windows and capacity references for complete pack cycles."""

    features = np.asarray(features, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    if features.ndim != 4 or features.shape[1:] != (CELL_COUNT, SEQUENCE_LENGTH, 3):
        raise ValueError(f"Unexpected validation input shape: {features.shape}.")
    if (
        not len(features)
        or not np.isfinite(features).all()
        or targets.shape != features.shape[:2]
        or len(cycle_ids) != len(features)
        or len(window_end) != len(features)
    ):
        raise ValueError("Validation windows, capacity references, and cycle metadata do not align.")
    np.savez_compressed(
        path,
        features=features,
        targets_ah=targets,
        cycle_ids=np.asarray(cycle_ids, dtype=str),
        window_end=np.asarray(window_end, dtype=str),
    )


def validate_case(case, path, model, stats, capacity_scale, thresholds, output_dir, device):
    with np.load(path, allow_pickle=False) as data:
        features = data["features"]
        targets = data["targets_ah"]
        cycle_ids = data["cycle_ids"]
        window_end = data["window_end"]

    if (
        features.ndim != 4
        or features.shape[1:] != (CELL_COUNT, SEQUENCE_LENGTH, 3)
        or not len(features)
        or targets.shape != features.shape[:2]
        or not np.isfinite(features).all()
    ):
        raise ValueError(f"Invalid validation arrays in {path}.")
    inputs = normalize_features(features, stats).reshape(-1, SEQUENCE_LENGTH, 3)
    with torch.inference_mode():
        batches = torch.from_numpy(inputs).split(256)
        outputs = [model(batch.to(device)).cpu().numpy().reshape(-1) for batch in batches]

    prediction = np.concatenate(outputs).reshape(targets.shape).astype(float) * capacity_scale
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Validation returned a non-finite capacity prediction.")

    threshold_rcc, threshold_cusum = thresholds
    rcc = prediction - prediction.min(axis=1, keepdims=True)
    cusum = np.empty_like(rcc)
    running = np.zeros(CELL_COUNT)
    for index, values in enumerate(rcc):
        running = np.maximum(0, running + values - threshold_rcc)
        cusum[index] = running
    alarms = (rcc > threshold_rcc) & (cusum > threshold_cusum)

    matched = np.isfinite(targets)
    capacity_metrics = {
        "number_of_capacity_references": int(matched.sum()),
        "capacity_reference_coverage": float(matched.mean()),
    }
    if matched.any():
        error = prediction[matched] - targets[matched]
        capacity_metrics["mae_ah"] = float(np.abs(error).mean())
        capacity_metrics["rmse_ah"] = float(np.sqrt(np.mean(error**2)))

    first_alarms = []
    for cell in np.flatnonzero(alarms.any(axis=0)):
        row = int(np.flatnonzero(alarms[:, cell])[0])
        first_alarms.append({
            "cell": int(cell + 1),
            "valid_cycle_number": row + 1,
            "cycle_id": str(cycle_ids[row]),
            "window_end": str(window_end[row]),
        })
    np.savez_compressed(
        output_dir / f"{case}_predictions.npz",
        prediction_ah=prediction,
        targets_ah=targets,
        rcc_ah=rcc,
        cusum_ah=cusum,
        alarms=alarms,
        cycle_ids=cycle_ids,
        window_end=window_end,
    )
    return {
        "device_id": CASE_DEVICES[case],
        "valid_cycles": len(cycle_ids),
        "cells": CELL_COUNT,
        "capacity_metrics": capacity_metrics,
        "number_of_alarmed_cells": len(first_alarms),
        "first_alarms": first_alarms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument("--case", choices=("all", "normal", "fault"), default="all")
    parser.add_argument("--rcc-threshold", type=float, default=DEFAULT_RCC)
    parser.add_argument("--cusum-threshold", type=float, default=DEFAULT_CUSUM)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    thresholds = args.rcc_threshold, args.cusum_threshold
    if not all(np.isfinite(value) and value > 0 for value in thresholds):
        parser.error("Both thresholds must be positive and finite.")

    cases = ("normal", "fault") if args.case == "all" else (args.case,)
    for case in cases:
        if not (args.data_dir / f"{case}.npz").is_file():
            parser.error(f"Missing {case} windows. Extract data/validation_data.zip or run feature_extraction.py.")

    model_summary = json.loads((args.model_dir / "training_summary.json").read_text(encoding="utf-8"))
    if model_summary["application"] != APPLICATION or model_summary["sequence_length"] != SEQUENCE_LENGTH:
        parser.error("The checkpoint does not belong to this application's training workflow.")
    stats = json.loads((args.model_dir / "normalization_stats.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AECNNLSTM(SequenceAutoencoder()).to(device)
    model.load_state_dict(
        torch.load(args.model_dir / "best_ae_cnn_lstm.pth", map_location=device, weights_only=True)
    )
    model.eval()

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output_dir or PROJECT_ROOT / "artifacts" / "validation" / run_name
    output.mkdir(parents=True, exist_ok=False)
    results = {
        "application": APPLICATION,
        "model_dir": str(args.model_dir.resolve()),
        "rcc_threshold_ah": args.rcc_threshold,
        "cusum_threshold_ah": args.cusum_threshold,
        "cases": {},
    }
    for case in cases:
        summary = validate_case(
            case, args.data_dir / f"{case}.npz", model, stats,
            model_summary["capacity_scale_ah"], thresholds, output, device,
        )
        results["cases"][case] = summary
        print(f"{case}: {summary['valid_cycles']} cycles, {summary['number_of_alarmed_cells']} alarmed cells", flush=True)

    (output / "validation_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Validation files saved to {output}", flush=True)


if __name__ == "__main__":
    main()
