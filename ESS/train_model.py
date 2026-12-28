"""Train the RCC capacity estimator on prepared ESS windows."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data" / "processed" / "training"
FEATURE_COLUMNS = ("电压值", "温度值", "电池簇总流")
INPUT_FEATURES = ("voltage", "temperature", "pack_current")
RECONSTRUCTION_CHANNELS = (0, 2)
SUBSETS = ("train", "validation", "test")


@dataclass(frozen=True)
class BatterySamples:
    features: np.ndarray
    targets: np.ndarray
    devices: np.ndarray
    current_divisor: float
    capacity_scale_ah: float


@dataclass(frozen=True)
class DataPartition:
    features: np.ndarray
    targets: np.ndarray
    device_ids: list[int] | list[str]


def _load_pickle(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Extract data/training_data.zip into the ESS directory."
        )
    with path.open("rb") as file:
        return pickle.load(file)


def _feature_values(frame: pd.DataFrame) -> np.ndarray:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Each training window must be a table of battery measurements.")
    return frame.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)


def _scalar_label(value) -> float:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"Expected one capacity value per cell window, got {array.shape}.")
    return float(array.reshape(-1)[0])


def _pack_samples(
    features: list[np.ndarray],
    targets: list[float],
    devices: list[int] | list[str],
    current_divisor: float,
    capacity_scale_ah: float,
) -> BatterySamples:
    if not features:
        raise ValueError("No valid battery windows remain after screening.")
    return BatterySamples(
        np.stack(features),
        np.asarray(targets, dtype=np.float32).reshape(-1, 1),
        np.asarray(devices),
        current_divisor,
        capacity_scale_ah,
    )


def _flatten(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _flatten(item)
    elif isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.ndim > 0):
        for item in value:
            yield from _flatten(item)
    else:
        yield value


def _ess_source_units(path: Path, expected_count: int) -> list[str]:
    source_paths = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if rows.fieldnames != ["group_index", "source_file"]:
            raise ValueError(f"Invalid ESS source manifest header in {path}.")
        for index, row in enumerate(rows):
            source = Path(row["source_file"] or "")
            if (
                row["group_index"] != str(index)
                or len(source.parts) != 2
                or not source.parent.name.startswith("month")
                or not source.stem.startswith("result_")
                or not source.stem.removeprefix("result_")
                or source.suffix != ".pkl"
            ):
                raise ValueError(f"Invalid ESS source manifest entry at group {index}.")
            source_paths.append(source)
    if len(source_paths) != expected_count or len(set(source_paths)) != expected_count:
        raise ValueError("The ESS source manifest must list each monthly source once.")
    return [source.stem.removeprefix("result_") for source in source_paths]


def load_ess_samples(training_dir: Path = DATA_ROOT) -> BatterySamples:
    folder = training_dir
    windows = _load_pickle(folder / "all_filtered_before.pkl")
    labels = _load_pickle(folder / "all_total_charge_pack.pkl")
    if len(windows) != len(labels):
        raise ValueError("ESS window and capacity files must have the same monthly groups.")
    unit_ids = _ess_source_units(folder / "all_filtered_before.groups.csv", len(windows))

    features, targets, devices = [], [], []
    capacity_scale_ah = 30.0
    external_case_ids = {"1-18", "11-2"}
    for window_group, label_group, unit_id in zip(windows, labels, unit_ids, strict=True):
        if unit_id in external_case_ids:
            continue
        for window, label in zip(_flatten(window_group), _flatten(label_group), strict=True):
            values = _feature_values(window)
            target = -_scalar_label(label) / capacity_scale_ah
            if len(values) != 60 or not np.isfinite(values).all() or not 0.1 <= target <= 1.0:
                continue
            features.append(values)
            targets.append(target)
            devices.append(unit_id)
    return _pack_samples(features, targets, devices, -82.0, capacity_scale_ah)


def split_device_indices(devices: np.ndarray, seed: int) -> tuple[np.ndarray, ...]:
    """Approximate 80/10/10 by device count, with one device minimum per subset."""

    device_count = len(np.unique(devices))
    if device_count < 3:
        raise ValueError("Device-level partitioning requires at least three devices.")
    held_out_count = max(1, round(device_count * 0.10))
    indices = np.arange(len(devices))

    training_pool, test = next(
        GroupShuffleSplit(n_splits=1, test_size=held_out_count, random_state=seed)
        .split(indices, groups=devices)
    )
    train, validation = next(
        GroupShuffleSplit(n_splits=1, test_size=held_out_count, random_state=seed)
        .split(training_pool, groups=devices[training_pool])
    )
    return training_pool[train], training_pool[validation], test


def normalize_features(features: np.ndarray, stats: dict[str, float]) -> np.ndarray:
    """Apply the feature scaling fitted on the training devices."""

    offset = np.asarray([stats["voltage_min"], stats["temperature_min"], 0.0])
    divisor = np.asarray([
        stats["voltage_max"] - stats["voltage_min"],
        stats["temperature_max"] - stats["temperature_min"],
        stats["current_divisor"],
    ])
    if not np.isfinite(offset).all() or not np.isfinite(divisor).all():
        raise ValueError("Normalization parameters must be finite.")
    if np.any(divisor[:2] <= 0) or divisor[2] == 0:
        raise ValueError("Invalid training-set normalization ranges.")
    return ((features - offset) / divisor).astype(np.float32)


def prepare_partitions(
    samples: BatterySamples, seed: int
) -> tuple[dict[str, DataPartition], dict[str, float]]:
    indices = split_device_indices(samples.devices, seed)
    train_values = samples.features[indices[0], :, :2]
    lower = train_values.min(axis=(0, 1))
    upper = train_values.max(axis=(0, 1))
    stats = {
        "voltage_min": float(lower[0]),
        "voltage_max": float(upper[0]),
        "temperature_min": float(lower[1]),
        "temperature_max": float(upper[1]),
        "current_divisor": samples.current_divisor,
    }
    partitions = {}
    for name, sample_indices in zip(SUBSETS, indices, strict=True):
        partitions[name] = DataPartition(
            normalize_features(samples.features[sample_indices], stats),
            samples.targets[sample_indices],
            np.unique(samples.devices[sample_indices]).tolist(),
        )
    return partitions, stats


class SequenceAutoencoder(nn.Module):
    """Encode three input channels and reconstruct voltage and current."""

    def __init__(self, encoding_dim: int = 32, hidden_dim: int = 128) -> None:
        super().__init__()
        self.encoding_dim = encoding_dim
        self.encoder_lstm = nn.LSTM(3, hidden_dim, num_layers=2, batch_first=True)
        self.encoder_projection = nn.Linear(hidden_dim, encoding_dim)
        self.decoder_lstm = nn.LSTM(encoding_dim, hidden_dim, batch_first=True)
        self.decoder_projection = nn.Linear(hidden_dim, 2)

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.encoder_lstm(inputs)
        return self.encoder_projection(sequence)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        decoded, _ = self.decoder_lstm(self.encode(inputs))
        return self.decoder_projection(decoded)


class AECNNLSTM(nn.Module):
    """Use a frozen encoder and attention over the BiLSTM time steps."""

    def __init__(self, autoencoder: SequenceAutoencoder, dropout: float = 0.3) -> None:
        super().__init__()
        self.encoder_lstm = autoencoder.encoder_lstm.requires_grad_(False)
        self.encoder_projection = autoencoder.encoder_projection.requires_grad_(False)

        self.conv = nn.Sequential(
            nn.Conv1d(autoencoder.encoding_dim, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(128, 128, batch_first=True, bidirectional=True)
        self.attention = nn.Sequential(
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
            nn.Softmax(dim=1),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            sequence, _ = self.encoder_lstm(inputs)
            encoded = self.encoder_projection(sequence)
        convolved = self.conv(encoded.transpose(1, 2)).transpose(1, 2)
        sequence, _ = self.lstm(convolved)
        context = (self.attention(sequence) * sequence).sum(dim=1)
        return self.head(context)

@dataclass(frozen=True)
class TrainingSettings:
    autoencoder_epochs: int = 300
    regression_epochs: int = 200
    autoencoder_learning_rate: float = 1e-4
    regression_learning_rate: float = 5e-4
    batch_size: int = 64
    dropout: float = 0.3
    seed: int = 42
    gradient_clip_norm: float = 1.0


@dataclass
class LossHistory:
    train_mae: list[float]
    validation_mae: list[float]
    best_epoch: int
    best_validation_mae: float


BatchLoss = Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor]


def reconstruction_loss(
    model: nn.Module, inputs: torch.Tensor, _: torch.Tensor
) -> torch.Tensor:
    return F.l1_loss(model(inputs), inputs[..., list(RECONSTRUCTION_CHANNELS)])


def regression_loss(
    model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    return F.l1_loss(model(inputs), targets)


def _epoch_mae(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: BatchLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    trainable: list[nn.Parameter] | None = None,
    gradient_clip_norm: float = 1.0,
) -> float:
    model.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for inputs, targets in loader:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, inputs.to(device), targets.to(device))
            batch_mae = loss.detach().item()
            if not np.isfinite(batch_mae):
                raise FloatingPointError("Training or evaluation produced a non-finite loss.")
            if optimizer is not None:
                loss.backward()
                if trainable is not None:
                    nn.utils.clip_grad_norm_(
                        trainable, gradient_clip_norm, error_if_nonfinite=True
                    )
                optimizer.step()
            total += batch_mae * len(inputs)
    return total / len(loader.dataset)


def _fit(
    model: nn.Module,
    stage: str,
    train: DataLoader,
    validation: DataLoader,
    loss_fn: BatchLoss,
    epochs: int,
    learning_rate: float,
    checkpoint: Path,
    device: torch.device,
    gradient_clip_norm: float,
) -> LossHistory:
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=learning_rate)
    history = LossHistory([], [], 0, float("inf"))
    for epoch in range(1, epochs + 1):
        train_mae = _epoch_mae(
            model, train, loss_fn, device, optimizer, trainable, gradient_clip_norm
        )
        validation_mae = _epoch_mae(model, validation, loss_fn, device)
        history.train_mae.append(train_mae)
        history.validation_mae.append(validation_mae)
        if validation_mae < history.best_validation_mae:
            history.best_epoch = epoch
            history.best_validation_mae = validation_mae
            torch.save(model.state_dict(), checkpoint)
        print(
            f"{stage} {epoch}/{epochs} | train MAE={train_mae:.6f} "
            f"| validation MAE={validation_mae:.6f}",
            flush=True,
        )
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return history


@torch.inference_mode()
def _evaluate_regressor(
    model: AECNNLSTM, test: DataLoader, device: torch.device, capacity_scale_ah: float
) -> tuple[dict[str, float | None], np.ndarray, np.ndarray]:
    model.eval()
    batches = []
    for inputs, targets in test:
        prediction = model(inputs.to(device)).cpu().numpy()
        batches.append((prediction, targets.numpy()))
    predictions, ground_truth = [
        np.concatenate(parts).reshape(-1).astype(np.float64) for parts in zip(*batches)
    ]
    residual = predictions - ground_truth
    mae = float(np.abs(residual).mean())
    squared_error = float(np.square(residual).sum())
    total_variation = float(np.square(ground_truth - ground_truth.mean()).sum())
    metrics = {
        "mae_normalized": mae,
        "mae_normalized_percent": 100 * mae,
        "mae_ah": mae * capacity_scale_ah,
        "rmse_ah": float(np.sqrt(squared_error / len(residual))) * capacity_scale_ah,
        "r2": 1.0 - squared_error / total_variation if total_variation else None,
    }
    return metrics, predictions * capacity_scale_ah, ground_truth * capacity_scale_ah


def _save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ae-epochs", type=int)
    parser.add_argument("--regression-epochs", type=int)
    args = parser.parse_args()
    application = "ess"
    default_settings = TrainingSettings()
    settings = replace(
        default_settings,
        autoencoder_epochs=(
            default_settings.autoencoder_epochs if args.ae_epochs is None else args.ae_epochs
        ),
        regression_epochs=(
            default_settings.regression_epochs
            if args.regression_epochs is None
            else args.regression_epochs
        ),
    )
    if settings.autoencoder_epochs < 1 or settings.regression_epochs < 1:
        parser.error("Both stages require at least one epoch.")
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = (args.output_dir or PROJECT_ROOT / "artifacts" / run_name).resolve()
    if output.exists():
        parser.error(f"The output directory already exists: {output}")

    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{application.upper()} | device={device} | output={output}", flush=True)
    samples = load_ess_samples(args.training_dir)
    partitions, normalization = prepare_partitions(samples, settings.seed)
    sequence_length = samples.features.shape[1]
    capacity_scale_ah = samples.capacity_scale_ah
    del samples
    output.mkdir(parents=True)
    _save_json(output / "normalization_stats.json", normalization)

    loaders, split = {}, {}
    for name, partition in partitions.items():
        split[name] = {
            "device_ids": partition.device_ids,
            "device_count": len(partition.device_ids),
            "sample_count": len(partition.features),
        }
        print(
            f"{name}: {len(partition.device_ids)} devices, {len(partition.features)} windows",
            flush=True,
        )
        dataset = TensorDataset(
            torch.from_numpy(partition.features), torch.from_numpy(partition.targets)
        )
        loaders[name] = DataLoader(dataset, batch_size=settings.batch_size, shuffle=name == "train")

    autoencoder = SequenceAutoencoder().to(device)
    ae_history = _fit(
        autoencoder, "AE", loaders["train"], loaders["validation"], reconstruction_loss,
        settings.autoencoder_epochs, settings.autoencoder_learning_rate,
        output / "best_autoencoder.pth", device, settings.gradient_clip_norm,
    )
    ae_test_mae = _epoch_mae(autoencoder, loaders["test"], reconstruction_loss, device)

    model = AECNNLSTM(autoencoder, dropout=settings.dropout).to(device)
    regression_history = _fit(
        model, "Regression", loaders["train"], loaders["validation"], regression_loss,
        settings.regression_epochs, settings.regression_learning_rate,
        output / "best_ae_cnn_lstm.pth", device, settings.gradient_clip_norm,
    )
    metrics, predictions_ah, targets_ah = _evaluate_regressor(
        model, loaders["test"], device, capacity_scale_ah
    )
    np.savez_compressed(
        output / "held_out_predictions.npz", predictions_ah=predictions_ah, targets_ah=targets_ah
    )
    _save_json(output / "training_history.json", {
        "autoencoder": asdict(ae_history),
        "regression": asdict(regression_history),
    })
    _save_json(output / "training_summary.json", {
        "application": application,
        "compute_device": str(device),
        "sequence_length": sequence_length,
        "input_features": INPUT_FEATURES,
        "reconstruction_targets": [INPUT_FEATURES[index] for index in RECONSTRUCTION_CHANNELS],
        "loss": "MAE",
        "optimizer": "Adam",
        "early_stopping": False,
        "settings": asdict(settings),
        "target_device_split": [0.8, 0.1, 0.1],
        "device_split": split,
        "normalization_fit_scope": "training devices only",
        "capacity_scale_ah": capacity_scale_ah,
        "model_parameters": {
            "total": sum(parameter.numel() for parameter in model.parameters()),
            "trainable": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
        },
        "best_ae_epoch": ae_history.best_epoch,
        "best_regression_epoch": regression_history.best_epoch,
        "ae_validation_mae_normalized_percent": 100 * ae_history.best_validation_mae,
        "ae_test_mae_normalized_percent": 100 * ae_test_mae,
        "regression_test": metrics,
    })
    print(f"Held-out regression MAE: {metrics['mae_ah']:.6f} Ah", flush=True)
    print(f"Training files saved to {output}", flush=True)

if __name__ == "__main__":
    main()
