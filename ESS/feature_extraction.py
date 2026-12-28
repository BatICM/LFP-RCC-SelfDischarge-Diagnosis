"""Build ESS training windows or validation cases from raw cell-level CSV files."""

from __future__ import annotations

import argparse
import csv
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from validate import save_case

PROJECT_ROOT = Path(__file__).resolve().parent
RECORD_TIME = "记录时间"
PACK_CURRENT = "电池簇总流"
PACK_SOC = "簇总SOC值"
VOLTAGE_VALUE = "电压值"
TEMPERATURE_VALUE = "温度值"
RELATIVE_TIME = "相对时间/s"
VOLTAGE_PREFIX = "电压_"
TEMPERATURE_PREFIX = "温度_"
VOLTAGE_MIN = "V_min"
VOLTAGE_MAX = "V_max"


@dataclass(frozen=True)
class SampleWindow:
    before_split: int = 45
    after_split: int = 15

    @property
    def length(self) -> int:
        return self.before_split + self.after_split


MODEL_INPUT_WINDOW = SampleWindow()


def _number_in_column(column: str) -> int:
    numbers = re.findall(r"\d+", column)
    return int(numbers[0]) if numbers else 10**9


def _split_index_from_current_step(
    cycle: pd.DataFrame,
    diff_periods: int,
    minimum_diff: float,
) -> int | None:
    split_region = cycle.loc[(cycle[PACK_SOC] >= 94) & (cycle[PACK_SOC] <= 95.5)]
    if split_region.empty:
        return None

    current_step = split_region[PACK_CURRENT].diff(diff_periods)
    candidates = current_step[current_step > minimum_diff]
    if candidates.empty:
        return None
    return int(current_step.idxmax())


def select_charge_cycles(
    cycles: Sequence[pd.DataFrame],
    qualification_diff_periods: int = 1,
) -> list[pd.DataFrame]:
    """保留满足原 RCC 样本筛选条件的充电循环。

    参数:
        cycles: 时间间隔拆分后的充电循环。
        qualification_diff_periods: 筛选循环时电流差分步长。
            无故障和训练旧逻辑为 1，故障旧逻辑为 2。
    返回:
        selected_cycles: 满足时间、电压、SOC 和电流跳变条件的循环。
    """

    selected_cycles: list[pd.DataFrame] = []
    for cycle in cycles:
        time_diffs = cycle[RELATIVE_TIME].diff().dropna()
        current_diffs = cycle[PACK_CURRENT].diff().fillna(0)
        middle_soc = cycle.loc[(cycle[PACK_SOC] > 60) & (cycle[PACK_SOC] < 95.5)]
        if (
            middle_soc.empty
            or not (time_diffs < 360).all()
            or cycle.loc[cycle[VOLTAGE_MAX] >= 3.57].empty
            or not (current_diffs.loc[middle_soc.index] > 5).any()
        ):
            continue

        split_index = _split_index_from_current_step(
            cycle,
            diff_periods=qualification_diff_periods,
            minimum_diff=0,
        )
        if split_index is not None and float(cycle.loc[split_index, VOLTAGE_MAX]) < 3.45:
            selected_cycles.append(cycle)
    return selected_cycles


def _cell_columns(cycle: pd.DataFrame, high_voltage_only: bool) -> list[str]:
    voltage_columns = [
        column for column in cycle.columns if column.startswith(VOLTAGE_PREFIX)
    ]
    if high_voltage_only:
        voltage_columns = [
            column for column in voltage_columns if float(cycle[column].max()) > 3.57
        ]
    return sorted(voltage_columns, key=_number_in_column)


def _temperature_column(voltage_column: str) -> str:
    return f"{TEMPERATURE_PREFIX}{_number_in_column(voltage_column)}"


def _slice_cell_frame(
    cycle: pd.DataFrame,
    voltage_column: str,
    temperature_column: str,
    start: int,
    stop: int,
) -> pd.DataFrame:
    """抽取一个单体的 [start, stop) 片段。"""

    cell_slice = cycle.iloc[start:stop]
    return pd.DataFrame(
        {
            VOLTAGE_VALUE: cell_slice[voltage_column].to_numpy(copy=True),
            TEMPERATURE_VALUE: cell_slice[temperature_column].to_numpy(copy=True),
            PACK_CURRENT: cell_slice[PACK_CURRENT].to_numpy(copy=True),
            RECORD_TIME: cell_slice[RECORD_TIME].to_numpy(copy=True),
        }
    )


def extract_cycle_cell_samples(
    cycle: pd.DataFrame,
    window: SampleWindow,
    high_voltage_only: bool,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]] | None:
    """围绕电流切换点提取一个循环的单体输入和标签积分片段。

    返回:
        inputs: 每个元素为 [window.length, 4] 的单体输入 DataFrame。
        outputs: 从输入片段末尾到循环结束的单体输出片段。
    """

    split_index = _split_index_from_current_step(
        cycle,
        diff_periods=1,
        minimum_diff=5,
    )
    if split_index is None:
        return None

    start = split_index - window.before_split
    stop = split_index + window.after_split
    if start < 0 or stop > len(cycle):
        return None

    inputs: list[pd.DataFrame] = []
    outputs: list[pd.DataFrame] = []
    for voltage_column in _cell_columns(cycle, high_voltage_only=high_voltage_only):
        temperature_column = _temperature_column(voltage_column)
        if temperature_column not in cycle.columns:
            raise ValueError(f"missing temperature column for {voltage_column}: {temperature_column}")

        input_frame = _slice_cell_frame(
            cycle,
            voltage_column,
            temperature_column,
            start=start,
            stop=stop,
        )
        output_frame = _slice_cell_frame(
            cycle,
            voltage_column,
            temperature_column,
            start=stop,
            stop=len(cycle),
        )
        if len(input_frame) == window.length and not output_frame.empty:
            inputs.append(input_frame)
            outputs.append(output_frame)

    if not inputs:
        return None
    return inputs, outputs


def _time_differences_seconds(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        return values.diff().dt.total_seconds().fillna(0)
    numeric_values = pd.to_numeric(values, errors="raise")
    return numeric_values.diff().fillna(0)


def charge_labels_from_outputs(outputs: Sequence[pd.DataFrame]) -> list[float]:
    """对输出片段积分得到训练监督标签。"""

    labels: list[float] = []
    for output in outputs:
        delta_seconds = _time_differences_seconds(output[RECORD_TIME])
        charge = (output[PACK_CURRENT] * delta_seconds / 3600).sum()
        labels.append(float(charge))
    return labels


def stream_cycles(paths, mapping_path):
    mapping = pd.read_csv(mapping_path, encoding="utf-8-sig")
    temperature_sources = {}
    for row in mapping.to_dict("records"):
        original_base = _number_in_column(str(row["温度编号"]))
        new_base = _number_in_column(str(row["新温度编号"]))
        for offset in range(0, 224, 14):
            old = f"{TEMPERATURE_PREFIX}{original_base + offset}"
            new = f"{TEMPERATURE_PREFIX}{new_base + (offset // 14) * 26}"
            temperature_sources[new] = old

    voltage_columns = [f"{VOLTAGE_PREFIX}{cell}" for cell in range(1, 417)]
    temperature_columns = [f"{TEMPERATURE_PREFIX}{cell}" for cell in range(1, 417)]
    metadata = [RECORD_TIME, PACK_CURRENT, PACK_SOC]
    pending = None
    for path in paths:
        available = []
        for encoding in ("utf-8-sig", "gb18030"):
            try:
                available = pd.read_csv(path, nrows=0, encoding=encoding).columns.tolist()
            except UnicodeDecodeError:
                continue
            break
        mapped = {name: temperature_sources.get(name) for name in temperature_columns}
        required = set(metadata + voltage_columns + list(mapped.values()))
        missing = required - set(available)
        if missing:
            raise ValueError(f"Missing required ESS source columns in {path}: {len(missing)}")
        with pd.read_csv(path, encoding=encoding, usecols=list(required), chunksize=12000) as chunks:
            for raw in chunks:
                charging = raw.loc[raw[PACK_CURRENT] < 0]
                if charging.empty:
                    continue
                timestamps = pd.to_datetime(charging[RECORD_TIME], format="mixed")
                v = charging[voltage_columns]
                meta = charging[metadata].copy()
                meta[RECORD_TIME] = timestamps
                meta[VOLTAGE_MAX] = v.max(axis=1)
                meta[VOLTAGE_MIN] = v.min(axis=1)
                temp = pd.DataFrame({name: charging[source] for name, source in mapped.items()})
                frame = pd.concat([meta, v, temp], axis=1)
                if pending is not None:
                    frame = pd.concat([pending, frame], ignore_index=True)
                cuts = np.flatnonzero(frame[RECORD_TIME].diff().dt.total_seconds().abs().to_numpy() > 180)
                starts = np.r_[0, cuts]
                for start, end in zip(starts[:-1], cuts, strict=True):
                    cycle = frame.iloc[start:end].reset_index(drop=True)
                    relative = (cycle[RECORD_TIME] - cycle[RECORD_TIME].iloc[0]).dt.total_seconds()
                    yield pd.concat([cycle, relative.rename(RELATIVE_TIME)], axis=1)
                pending = frame.iloc[starts[-1]:].copy()
    if pending is not None:
        pending = pending.reset_index(drop=True)
        relative = (pending[RECORD_TIME] - pending[RECORD_TIME].iloc[0]).dt.total_seconds()
        yield pd.concat([pending, relative.rename(RELATIVE_TIME)], axis=1)


def build_training(rows, output: Path, mapping_path: Path):
    windows, labels, groups = [], [], []
    for row in rows:
        device_id = row["device_id"]
        if row["case"] != "training" or device_id in {"1-18", "11-2"}:
            raise ValueError(f"Unit {device_id} is outside the training cohort.")
        source_windows, source_labels = [], []
        for cycle in stream_cycles((row["source"],), mapping_path):
            if not select_charge_cycles([cycle], qualification_diff_periods=1):
                continue
            samples = extract_cycle_cell_samples(cycle, MODEL_INPUT_WINDOW, high_voltage_only=True)
            if samples is not None:
                inputs, outputs = samples
                source_windows.extend(inputs)
                source_labels.extend(charge_labels_from_outputs(outputs))
        windows.append(source_windows)
        labels.append(source_labels)
        groups.append({
            "group_index": len(groups),
            "source_file": f"{row['source_group']}/result_{device_id}.pkl",
        })
        print(f"{row['source_group']} {device_id}: {len(source_windows)} eligible training windows", flush=True)
    if not any(windows):
        raise ValueError("No eligible ESS training windows were extracted.")
    for name, values in (("all_filtered_before.pkl", windows), ("all_total_charge_pack.pkl", labels)):
        with (output / name).open("wb") as file:
            pickle.dump(values, file, protocol=pickle.HIGHEST_PROTOCOL)
    pd.DataFrame(groups).to_csv(output / "all_filtered_before.groups.csv", index=False, encoding="utf-8")


def build_validation(rows, output: Path, mapping_path: Path):
    valid_cases = {"normal": "1-18", "fault": "11-2"}
    cases = {}
    for row in rows:
        case = row["case"]
        if valid_cases.get(case) != row["device_id"]:
            raise ValueError(f"Invalid ESS validation source: {row['relative_path']}")
        cases.setdefault(case, []).append(row["source"])
    for case, sources in cases.items():
        features, targets, cycle_ids, window_end = [], [], [], []
        qualification = 1 if case == "normal" else 2
        for index, cycle in enumerate(stream_cycles(sources, mapping_path), start=1):
            if not select_charge_cycles([cycle], qualification_diff_periods=qualification):
                continue
            samples = extract_cycle_cell_samples(cycle, MODEL_INPUT_WINDOW, high_voltage_only=False)
            if samples is None:
                continue
            inputs, outputs = samples
            if len(inputs) != 416:
                continue
            window = np.stack([frame[[VOLTAGE_VALUE, TEMPERATURE_VALUE, PACK_CURRENT]].to_numpy(dtype=np.float32) for frame in inputs])
            if not np.isfinite(window).all():
                continue
            features.append(window)
            targets.append(-np.asarray(charge_labels_from_outputs(outputs), dtype=np.float32))
            cycle_ids.append(f"raw_cycle_{index}")
            window_end.append(str(inputs[0][RECORD_TIME].iloc[-1]))
        save_case(output / f"{case}.npz", features, targets, cycle_ids, window_end)
        print(f"{case}: {len(features)} complete validation cycles", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--temperature-map", type=Path, default=PROJECT_ROOT / "data" / "raw" / "temperature_mapping.csv")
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
        build_training(rows, output, args.temperature_map)
    else:
        build_validation(rows, output, args.temperature_map)
    print(f"Features saved to {output}", flush=True)


if __name__ == "__main__":
    main()
