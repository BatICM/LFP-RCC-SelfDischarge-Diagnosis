# Online Self-Discharge Diagnosis of LiFePO₄ Batteries via Hybrid Deep Learning

This repository provides two independent Python workflows for training and evaluating a remaining charge capacity estimator.

| Project | Window | Feature extraction | Model training | External validation |
|---|---|---|---|---|
| [EV](EV/README.md) | 180 points at 30 s | [feature_extraction.py](EV/feature_extraction.py) | [train_model.py](EV/train_model.py) | [validate.py](EV/validate.py) |
| [ESS](ESS/README.md) | 60 points at 18 s | [feature_extraction.py](ESS/feature_extraction.py) | [train_model.py](ESS/train_model.py) | [validate.py](ESS/validate.py) |

Within each project, `data/raw/training` and `data/raw/validation` contain separate indexes for the original logs. The prepared training and validation data are provided as separate archives under `data/`. Each project README describes how to run its three stages and use the original records.

## Citation

Deng, Z., Nie, W., Zheng, W., Wang, Z., Zhou, J., and Zheng, M. [Online self-discharge diagnosis of LiFePO4 batteries via hybrid deep learning under dynamic conditions](https://doi.org/10.1016/j.est.2026.126280). *Journal of Energy Storage*, 187, 126280, 2027.

## License

See the [MIT License](LICENSE).

## Acknowledgments

This research received support from the National Natural Science Foundation of China (52102420 and 52472401) and the Sichuan Science and Technology Program (2024NSFSC0938).

## Contact

For code questions, open a [GitHub issue](https://github.com/BatICM/LFP-RCC-SelfDischarge-Diagnosis/issues). For questions about the paper, contact Zhongwei Deng at [dengzw1127@uestc.edu.cn](mailto:dengzw1127@uestc.edu.cn).
