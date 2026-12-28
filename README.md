# 🔋 Online Self-Discharge Diagnosis of LiFePO₄ Batteries via Hybrid Deep Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)

This repository accompanies Deng, Nie, et al., [Online self-discharge diagnosis of LiFePO4 batteries via hybrid deep learning under dynamic conditions](https://doi.org/10.1016/j.est.2026.126280), published in the *Journal of Energy Storage*.

## Overview

The method estimates how much charge each cell can still accept, ΔQ, from a short charging sequence. The estimates are used to calculate remaining charge capacity (RCC) relative to the other cells in the pack. A two-stage warning uses RCC and its cumulative sum to identify persistent deviations. Separate Python workflows cover electric vehicles (EVs) and energy storage systems (ESSs).

## 🚀 Key Features

- Scenario-specific input windows for EV charging and ESS current switching.
- Autoencoder-based feature extraction and CNN-LSTM regression with attention.
- Train, validation, and test partitions assigned by device, with normalization fitted on the training subset.
- Separate training and external validation archives for each application.

| Project | Python scripts | Prepared data |
|---|---|---|
| [EV](EV/README.md) | [Feature extraction](EV/feature_extraction.py), [training](EV/train_model.py), [validation](EV/validate.py) | [Training archive](EV/data/training_data.zip), [validation archive](EV/data/validation_data.zip) |
| [ESS](ESS/README.md) | [Feature extraction](ESS/feature_extraction.py), [training](ESS/train_model.py), [validation](ESS/validate.py) | [Training archive](ESS/data/training_data.zip), [validation archive](ESS/data/validation_data.zip) |

## 📊 Method

1. **Feature extraction.** An EV window starts when the median cell voltage reaches 3.31 V. An ESS window spans the current switch, with 45 points before it and 15 points starting at the switch. The model uses voltage, temperature, and pack current.
2. **Capacity labels.** The EV ΔQ label integrates current from the last input point until the cell first reaches 3.60 V. The ESS extractor selects training cells that exceed 3.57 V during a qualified cycle and integrates the post-window current to the end of the cycle.
3. **Model training.** The autoencoder reconstructs voltage and current. Its trained encoder is frozen before fitting a CNN-LSTM regressor with temporal attention. Both stages minimize mean absolute error (MAE).
4. **External validation.** The validation script subtracts the smallest estimated ΔQ in each cycle to obtain cell-wise RCC. It updates a one-sided CUSUM and records an alarm when RCC and CUSUM both exceed their respective thresholds.

The archives contain prepared samples. Separate original-record indexes are provided for [EV training](EV/data/raw/training/sources.csv), [EV validation](EV/data/raw/validation/sources.csv), [ESS training](ESS/data/raw/training/sources.csv), and [ESS validation](ESS/data/raw/validation/sources.csv).

## 📋 Installation

Clone the repository and use Python 3.12. Run the sequence inside the project directory you want to train.

```bash
git clone https://github.com/BatICM/LFP-RCC-SelfDischarge-Diagnosis.git
cd LFP-RCC-SelfDischarge-Diagnosis
cd EV  # Use cd ESS for the energy storage project
python -m pip install -r requirements.txt
python -m zipfile -e data/training_data.zip .
python -m zipfile -e data/validation_data.zip .
python train_model.py --output-dir artifacts/model
python validate.py --model-dir artifacts/model --output-dir artifacts/external_validation
```

Choose fresh output directories for repeat runs. Add `--ae-epochs 1 --regression-epochs 1` to the training command for a quick check. The [EV instructions](EV/README.md) and [ESS instructions](ESS/README.md) give the commands for extracting samples from original records.

## Parameters

| Setting | EV | ESS |
|---|---:|---:|
| Input window | 180 points at 30 s | 60 points at 18 s |
| AE / regression epochs | 300 / 100 | 300 / 200 |
| AE / regression learning rate | 0.0001 / 0.0005 | 0.0001 / 0.0005 |
| Batch size | 64 | 64 |
| AE encoding dimension | 32 | 32 |
| Convolution kernel sizes | 5 and 3 | 5 and 3 |
| Regression dropout | 0.3 | 0.3 |
| Random seed | 42 | 42 |
| RCC threshold and CUSUM reference | 2.75 Ah | 9.27 Ah |
| CUSUM alarm threshold | 15 Ah | 6 Ah |

Both stages use Adam and save the checkpoint with the lowest validation MAE.

## Results

The external validation archives cover the following devices and charging cycles. The number of ΔQ references is the number of cell windows with a corresponding capacity target.

| Project | Validation case | Valid charging cycles | ΔQ references |
|---|---|---:|---:|
| EV | Normal vehicle 8 | 16 | 358 |
| EV | Fault vehicle 358 | 58 | 400 |
| ESS | Normal unit 1-18 | 110 | 45,760 |
| ESS | Fault unit 11-2 | 46 | 19,136 |

For each run, `training_summary.json` reports the device split and held-out capacity error. `validation_summary.json` reports capacity error wherever reference labels are available and lists the first alarm cycle for each flagged cell. The prediction files contain the per-cycle ΔQ, RCC, CUSUM, and alarm arrays. Reported errors and alarms depend on the checkpoint supplied to the script.

## Citation

```bibtex
@article{deng2027selfdischarge,
  author  = {Deng, Zhongwei and Nie, Wenhao and Zheng, Wenjing and Wang, Zhenya and Zhou, Jingjing and Zheng, Meng},
  title   = {Online self-discharge diagnosis of {LiFePO4} batteries via hybrid deep learning under dynamic conditions},
  journal = {Journal of Energy Storage},
  volume  = {187},
  pages   = {126280},
  year    = {2027},
  doi     = {10.1016/j.est.2026.126280}
}
```

## License

See the [MIT License](LICENSE).

## Acknowledgments

This research received support from the National Natural Science Foundation of China (52102420 and 52472401) and the Sichuan Science and Technology Program (2024NSFSC0938).

## Contact

For code questions, open a [GitHub issue](https://github.com/BatICM/LFP-RCC-SelfDischarge-Diagnosis/issues). For questions about the paper, contact Zhongwei Deng at [dengzw1127@uestc.edu.cn](mailto:dengzw1127@uestc.edu.cn).
