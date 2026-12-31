# AdaFRMNet

**A Hierarchical Adaptive Fuzzy Rule-Memory Network for Urban Traffic Trend Cognition**

## Quick start

Use Python 3.10 or later and PyTorch 2.x. No GPU, external data or model checkpoint is needed.

```bash
python -m pip install torch
python example.py
```

The script generates traffic flows for a target cell and four neighbors. It computes elliptical location weights, updates rule memory, fits fuzzy linear consequents on earlier windows and estimates the next 12 steps on held-out windows. It checks that historical weights recover the memory readout. The printed history index and location weights describe the memory and geometry, respectively.

This minimal demonstration uses a single flow channel, fixed geometry, a simple gate and a ridge fit. The full hierarchical model, Mamba training pipeline and trained weights are not distributed here. Synthetic errors are for checking the program only.

## Key settings from the paper

All datasets use half-hour intervals and a 12-step horizon. The model uses nine lower groups per flow direction, nine upper groups, three memory states per group and nine neighboring flow combinations per upper group. The Mamba width and state dimension are 96 and 16. The optimizer is AdamW with a learning rate of 0.001, batch size 256 and seed 20260907.

| Dataset and access instructions | Spatial units | History (steps) | Test period |
|---|---|---:|---|
| [TaxiBJ](https://github.com/TolicWang/DeepST/blob/master/data/TaxiBJ/README.md) | 32 × 32 cells | 672 | Last 28 available dates |
| [TaxiCQ](https://github.com/CQRhinoZ/TaxiCQ) | 20 × 25 cells | 672 | Last 28 available dates |
| [NYC-Bike via UrbanGPT](https://huggingface.co/datasets/bjdwh/UrbanGPT_ori_stdata/tree/497309065bbf114393c2898aec7517961ddc1798) | 80 regions | 12 | December 2021 |

Use the respective providers' access instructions and citation terms. The supplementary material reports the training stages and evaluation protocol.
