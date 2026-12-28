"""Build EV training windows or validation cases from raw QAS tensors."""

from __future__ import annotations

import argparse
import csv
import io
import pickle
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from validate import save_case

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class CarConfig:
    voltage_column: str = "电压值"
    temperature_column: str = "温度值"
    current_column: str = "电池簇总流"
    relative_time_column: str = "相对时间/s"
    sequence_length: int = 180
    expected_num_cells: int = 110
    cycle_voltage_jump_threshold: float = 0.1
    cycle_current_threshold: float = -20.0
    minimum_soc: float = 0.9
    start_voltage: float = 3.31
    cutoff_voltage: float = 3.60


def _number(column: str) -> int:
    values = re.findall(r"\d+", column)
    return int(values[0]) if values else 10**9


def filter_cycles(
    cycles: Sequence[pd.DataFrame],
    config: CarConfig,
) -> list[pd.DataFrame]:
    selected: list[pd.DataFrame] = []
    for cycle in cycles:
        voltage_columns = sorted(
            [column for column in cycle.columns if column.startswith("电压_")],
            key=_number,
        )
        if (
            not voltage_columns
            or config.current_column not in cycle.columns
            or "簇总SOC值" not in cycle.columns
            or float(cycle[config.current_column].min()) <= config.cycle_current_threshold
            or float(cycle["簇总SOC值"].max()) < config.minimum_soc
        ):
            continue
        if any(
            float(cycle[column].diff().abs().max())
            > config.cycle_voltage_jump_threshold
            for column in voltage_columns
        ):
            continue
        selected.append(cycle.copy().reset_index(drop=True))
    return selected


def _start_index(cycle: pd.DataFrame, voltage_columns: list[str], config: CarConfig) -> int | None:
    median = cycle.loc[:, voltage_columns].median(axis=1)
    if float(median.min()) >= config.start_voltage:
        return None
    candidates = median.index[median >= config.start_voltage]
    return int(candidates[0]) if len(candidates) else None


@dataclass(frozen=True)
class SampleMetadata:
    vehicle_id: int
    vehicle_label: int
    qas_group: str
    cycle_index: int
    cell_number: int
    window_start: int
    window_stop: int
    cutoff_index: int
    charge_ah: float


class _CPUUnpickler(pickle.Unpickler):
    """Load a directly pickled CUDA tensor onto CPU."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda data: torch.load(
                io.BytesIO(data), map_location="cpu", weights_only=False
            )
        return super().find_class(module, name)


def load_pickled_tensor_cpu(path: Path) -> np.ndarray:
    with path.open("rb") as file:
        value = _CPUUnpickler(file).load()
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.ndim != 2:
        raise ValueError(f"QAS tensor must be two-dimensional, got {array.shape}: {path}")
    return array


def _replace_voltage_outliers(voltages: np.ndarray) -> np.ndarray:
    result = np.asarray(voltages, dtype=float).copy()
    for column_index in range(result.shape[1]):
        column = result[:, column_index]
        outlier = (column < 2.0) | (column > 5.0)
        if outlier.any():
            column[outlier] = np.nanmean(column)
    return result


def tensor_to_charge_cycles(
    tensor: np.ndarray,
    config: CarConfig,
    sample_period_seconds: float = 30.0,
) -> list[pd.DataFrame]:
    """Convert one vehicle's vin_2 tensor into contiguous charging cycles."""

    voltage_start = 2
    voltage_stop = voltage_start + config.expected_num_cells
    # The final three columns are temperature, SOC and current and must not
    # overlap the 110-cell voltage block.
    minimum_columns = voltage_stop + 3
    if tensor.shape[1] < minimum_columns:
        raise ValueError(
            f"vin_2 needs at least {minimum_columns} columns, got {tensor.shape[1]}"
        )

    source_rows = np.arange(len(tensor), dtype=np.int64)
    voltages = np.asarray(tensor[:, voltage_start:voltage_stop], dtype=float)
    temperature = np.asarray(tensor[:, -3], dtype=float)
    soc = np.asarray(tensor[:, -2], dtype=float)
    current = np.asarray(tensor[:, -1], dtype=float)

    # sample_car_length copied the one pack-temperature channel 110 times.  A
    # missing temperature therefore exceeded its five-NaN row threshold.
    nan_count = np.isnan(voltages).sum(axis=1)
    nan_count += np.where(np.isnan(temperature), config.expected_num_cells, 0)
    nan_count += np.isnan(soc).astype(int) + np.isnan(current).astype(int)
    keep = (nan_count <= 5) & np.isfinite(current) & (current >= -300.0)
    source_rows = source_rows[keep]
    voltages = _replace_voltage_outliers(voltages[keep])
    temperature = temperature[keep]
    soc = soc[keep]
    current = current[keep]

    charge = np.isfinite(current) & (current < 0.0)
    source_rows = source_rows[charge]
    voltages = voltages[charge]
    temperature = temperature[charge]
    soc = soc[charge]
    current = current[charge]
    if not len(source_rows):
        return []

    # Preserve original row gaps.  The legacy script reset the row index before
    # this step, which could accidentally merge charge segments across removed
    # outliers.
    cycle_starts = np.r_[True, np.diff(source_rows) > 1]
    cycle_ids = np.cumsum(cycle_starts)
    cycles: list[pd.DataFrame] = []
    for cycle_id in np.unique(cycle_ids):
        indices = np.flatnonzero(cycle_ids == cycle_id)
        if len(indices) <= 100:
            continue
        first_source_row = source_rows[indices[0]]
        values: dict[str, np.ndarray] = {
            config.relative_time_column: (
                source_rows[indices] - first_source_row
            ).astype(float)
            * sample_period_seconds,
            config.current_column: current[indices],
            "source_row": source_rows[indices],
            "簇总SOC值": soc[indices],
        }
        for cell_index in range(config.expected_num_cells):
            cell_number = cell_index + 1
            values[f"电压_{cell_number}"] = voltages[indices, cell_index]
            # QAS vin_2 contains one pack-level temperature channel.  Matching
            # sample_car_length, broadcast it to each cell explicitly.
            values[f"温度_{cell_number}"] = temperature[indices]
        cycles.append(pd.DataFrame(values))
    return cycles


def extract_vehicle_training_samples(
    cycles: list[pd.DataFrame],
    vehicle_id: int,
    vehicle_label: int,
    qas_group: str,
    config: CarConfig,
) -> tuple[list[pd.DataFrame], list[float], list[SampleMetadata]]:
    inputs: list[pd.DataFrame] = []
    labels: list[float] = []
    metadata: list[SampleMetadata] = []

    for cycle_index, cycle in enumerate(cycles):
        accepted = filter_cycles([cycle], config)
        if not accepted:
            continue
        cycle = accepted[0]
        voltage_columns = sorted(
            [column for column in cycle.columns if column.startswith("电压_")],
            key=_number,
        )[: config.expected_num_cells]
        if len(voltage_columns) != config.expected_num_cells:
            continue
        start = _start_index(cycle, voltage_columns, config)
        stop = None if start is None else start + config.sequence_length
        if start is None or stop is None or stop >= len(cycle):
            continue

        for voltage_column in voltage_columns:
            if float(cycle[voltage_column].max()) <= config.cutoff_voltage:
                continue
            cell_number = _number(voltage_column)
            temperature_column = f"温度_{cell_number}"
            if temperature_column not in cycle.columns:
                continue
            # Preserve sample_car_length's boundary convention: the final
            # point of the 180-point input is also the first integration point.
            output_start = stop - 1
            cutoff_candidates = cycle.index[
                (cycle.index >= output_start)
                & (cycle[voltage_column] >= config.cutoff_voltage)
            ]
            if len(cutoff_candidates) == 0:
                continue
            cutoff = int(cutoff_candidates[0])
            output = cycle.iloc[output_start : cutoff + 1]
            if len(output) < 2:
                continue

            section = cycle.iloc[start:stop]
            frame = pd.DataFrame(
                {
                    config.voltage_column: section[voltage_column].to_numpy(copy=True),
                    config.current_column: section[config.current_column].to_numpy(copy=True),
                    config.temperature_column: section[
                        temperature_column
                    ].to_numpy(copy=True),
                }
            )
            if (
                len(frame) != config.sequence_length
                or not np.isfinite(frame.to_numpy(dtype=float)).all()
            ):
                continue
            output_time = pd.to_numeric(
                output[config.relative_time_column], errors="raise"
            )
            output_current = pd.to_numeric(output[config.current_column], errors="raise")
            charge_ah = float(
                np.trapezoid(output_current, output_time.to_numpy() / 3600.0)
            )
            inputs.append(frame)
            labels.append(charge_ah)
            metadata.append(
                SampleMetadata(
                    vehicle_id=vehicle_id,
                    vehicle_label=vehicle_label,
                    qas_group=qas_group,
                    cycle_index=cycle_index,
                    cell_number=cell_number,
                    window_start=int(start),
                    window_stop=int(stop),
                    cutoff_index=cutoff,
                    charge_ah=charge_ah,
                )
            )
    return inputs, labels, metadata


def build_training(rows, output: Path):
    cfg = CarConfig()
    windows, labels, metadata = [], [], []
    for row in rows:
        number = int(row["device_id"])
        if row["case"] != "healthy" or number in {8, 358}:
            raise ValueError(f"Vehicle {number} is outside the healthy training cohort.")
        cycles = tensor_to_charge_cycles(load_pickled_tensor_cpu(row["source"]), cfg)
        inputs, targets, records = extract_vehicle_training_samples(cycles, number, 0, row["source_group"], cfg)
        windows.extend(inputs)
        labels.extend(targets)
        metadata.extend(asdict(record) for record in records)
        print(f"Vehicle {number}: {len(inputs)} eligible training windows", flush=True)
    if not windows:
        raise ValueError("No eligible EV training windows were extracted.")
    for name, values in (("training_inputs_180.pkl", windows), ("training_labels_180.pkl", labels)):
        with (output / name).open("wb") as file:
            pickle.dump(values, file, protocol=pickle.HIGHEST_PROTOCOL)
    pd.DataFrame(metadata).to_csv(output / "training_manifest_180.csv", index=False, encoding="utf-8")


def build_validation(rows, output: Path):
    cfg = CarConfig()
    valid_cases = {"normal": 8, "fault": 358}
    if len({row["case"] for row in rows}) != len(rows):
        raise ValueError("The EV index must have one source vehicle per validation case.")
    for row in rows:
        number = int(row["device_id"])
        case = row["case"]
        if valid_cases.get(case) != number:
            raise ValueError(f"Unexpected validation vehicle for {case}: {number}")
        cycles = tensor_to_charge_cycles(load_pickled_tensor_cpu(row["source"]), cfg)
        _, train_style_labels, metadata = extract_vehicle_training_samples(
            cycles, number, int(case == "fault"), row["source_group"], cfg
        )
        target_lookup = {
            (record.cycle_index, record.cell_number): -label
            for record, label in zip(metadata, train_style_labels, strict=True)
        }
        features, targets, cycle_ids, window_end = [], [], [], []
        for index, raw_cycle in enumerate(cycles):
            accepted = filter_cycles([raw_cycle], cfg)
            if not accepted:
                continue
            cycle = accepted[0]
            voltage_names = [f"电压_{cell}" for cell in range(1, cfg.expected_num_cells + 1)]
            start = _start_index(cycle, voltage_names, cfg)
            if start is None or start + cfg.sequence_length > len(cycle):
                continue
            end = start + cfg.sequence_length
            segment = cycle.iloc[start:end]
            voltage = segment[voltage_names].to_numpy(dtype=float).T
            temperature = segment[[f"温度_{cell}" for cell in range(1, cfg.expected_num_cells + 1)]].to_numpy(dtype=float).T
            current = np.broadcast_to(segment[cfg.current_column].to_numpy(dtype=float), voltage.shape)
            window = np.stack((voltage, temperature, current), axis=-1)
            if not np.isfinite(window).all():
                continue
            features.append(window)
            targets.append([target_lookup.get((index, cell), np.nan) for cell in range(1, cfg.expected_num_cells + 1)])
            cycle_ids.append(f"raw_cycle_{index + 1}")
            window_end.append(str(int(segment["source_row"].iloc[-1]) * 30))
        save_case(output / f"{case}.npz", features, targets, cycle_ids, window_end)
        print(f"Vehicle {number}: {len(features)} complete validation cycles", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--subset", choices=("training", "validation"), required=True)
    parser.add_argument("--source-index", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--case", choices=("all", "normal", "fault"), default="all")
    parser.add_argument("--limit-sources", type=int)
    args = parser.parse_args()
    if args.limit_sources is not None and args.limit_sources < 1:
        parser.error("--limit-sources must be positive.")
    if args.subset == "training" and args.case != "all":
        parser.error("--case applies to the validation subset.")

    index = args.source_index or PROJECT_ROOT / "data" / "raw" / args.subset / "sources.csv"
    root = args.raw_root.resolve(strict=True)
    with index.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if args.subset == "validation" and args.case != "all":
        rows = [row for row in rows if row["case"] == args.case]
    if args.limit_sources is not None:
        rows = rows[:args.limit_sources]
    if not rows:
        parser.error("The source index contains no matching records.")
    for row in rows:
        source = (root / row["relative_path"]).resolve(strict=True)
        if not source.is_relative_to(root) or not source.is_file():
            raise ValueError(f"Source is outside the raw-data directory: {source}")
        if source.stat().st_size != int(row["bytes"]):
            raise ValueError(f"Source size does not match its index entry: {source}")
        row["source"] = source

    output = args.output_dir or PROJECT_ROOT / "data" / "processed" / args.subset
    if output.exists():
        parser.error(f"Output already exists: {output}. Choose a new --output-dir.")
    output.mkdir(parents=True)
    if args.subset == "training":
        build_training(rows, output)
    else:
        build_validation(rows, output)
    print(f"Features saved to {output}", flush=True)


if __name__ == "__main__":
    main()
