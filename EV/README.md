# Electric Vehicles (EV)

## Overview

The EV project estimates the charge ΔQ a cell can still accept from a partial charging sequence. Its three entry points are Python scripts that prepare features, fit the model, and evaluate it on external validation cases.

## Data

| Data | Location | Contents |
|---|---|---|
| Raw training sources | [Training source index](data/raw/training/sources.csv) | 334 healthy candidates from QAS_1–QAS_5 |
| Raw validation sources | [Validation source index](data/raw/validation/sources.csv) | vehicle 8 (normal) and vehicle 358 (fault) |
| Prepared training data | [Training archive](data/training_data.zip) | Feature windows, ΔQ targets, and device groups |
| Prepared validation data | [Validation archive](data/validation_data.zip) | Complete pack windows and available ΔQ references |

Raw logs are referenced by their paths relative to the original-data root. For the original project, choose `动力电池/原始数据` with QAS_1–QAS_5 below it as `--raw-root`. The archives contain prepared data. [The data manifest](data_manifest.csv) records archived paths and checksums.

## Method

The first sample at which the pack median cell voltage reaches 3.31 V anchors the 180-point sequence. The ΔQ label integrates charging current from the final input point until the cell first reaches 3.60 V. The original training extractor uses the common pack temperature for each cell. Validation forecasts are produced for all 110 cells in each complete window. The packaged capacity references are the archived matches to labels with the same ΔQ definition.

The model uses 180 points sampled at 30 s. The autoencoder reconstructs voltage and current. Its trained encoder is frozen while the CNN-LSTM with attention is fitted to ΔQ. Both stages use MAE. The device-level training, internal validation, and internal test split targets 80/10/10. Voltage and temperature ranges are fitted on the training subset and reused by the external validation script.

## Installation

Use Python 3.12 from this directory.

```bash
python -m pip install -r requirements.txt
```

## Running the pipeline

### 1. Feature extraction

[feature_extraction.py](feature_extraction.py) reads the raw indexes and exports training windows or external validation cases. Replace `<raw-data-root>` with the original-data directory described above.

```bash
python feature_extraction.py --raw-root "<raw-data-root>" --subset training --output-dir artifacts/extracted_training
python feature_extraction.py --raw-root "<raw-data-root>" --subset validation --output-dir artifacts/extracted_validation
```

Specify a fresh output directory for each extraction. Use the separate `--training-dir` and `--data-dir` arguments below to pass these results to the next stages. Fresh extraction follows the included screening logic. The saved validation archives preserve the earlier selection of valid cycles.

### 2. Model training

For a run from the supplied data, extract the training archive and start [train_model.py](train_model.py).

```bash
python -m zipfile -e data/training_data.zip .
python train_model.py --output-dir artifacts/model
```

To train on regenerated data, add `--training-dir artifacts/extracted_training`. For a quick pipeline check, add `--ae-epochs 1 --regression-epochs 1`. The defaults are 300 AE epochs and 100 regression epochs using Adam, a batch size of 64, and seed 42.

### 3. External validation

Extract the validation archive and run [validate.py](validate.py). This reads the selected model and the normalization file from the same training run.

```bash
python -m zipfile -e data/validation_data.zip .
python validate.py --model-dir artifacts/model --output-dir artifacts/external_validation
```

To validate regenerated cases, add `--data-dir artifacts/extracted_validation`. Use `--case normal` or `--case fault` to select one case. The default RCC and CUSUM thresholds are 2.75 Ah and 15 Ah. The script reports ΔQ errors for the available capacity references and exports RCC, one-sided CUSUM, and joint alarms by cell and cycle. EV window times in regenerated validation files are seconds from the start of the raw vehicle record.

## Data partitions and outputs

The training archive contains 32,125 prepared windows, with 31,941 retained for modeling.

| Internal train devices / windows | Internal validation devices / windows | Internal test devices / windows |
|---:|---:|---:|
| 131 / 26,183 | 16 / 2,378 | 16 / 3,380 |

| External case | Held-out device | Valid cycles | Available ΔQ references |
|---|---|---:|---:|
| Normal | Vehicle 8 | 16 | 358 |
| Fault | Vehicle 358 | 58 | 400 |

Training creates `best_ae_cnn_lstm.pth`, `normalization_stats.json`, and `training_summary.json` in the selected run directory. External validation writes `validation_summary.json` and per-case prediction archives. Metrics and alarm counts reflect the checkpoint supplied to the validation script.

## Citation

Deng, Z., Nie, W., Zheng, W., Wang, Z., Zhou, J., and Zheng, M. [Online self-discharge diagnosis of LiFePO4 batteries via hybrid deep learning under dynamic conditions](https://doi.org/10.1016/j.est.2026.126280). *Journal of Energy Storage*, 187, 126280, 2027.

## License

See the [MIT License](LICENSE).
