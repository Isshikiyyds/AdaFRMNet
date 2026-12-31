# AdaFRMNet

**A Hierarchical Adaptive Fuzzy Rule-Memory Network for Urban Traffic Trend Cognition**

This repository provides selected code examples, key experimental settings and data references for AdaFRMNet. It does not include the complete training pipeline, model weights or datasets.

## Run the example

With Python 3.10+ and PyTorch 2.x installed, run `python example.py`. A CPU is sufficient. The example uses synthetic tensors and checks two operations:

- **Selective memory.** For each rule group, the recurrence retains part of the previous activation sum and adds the current activation weighted by its write gate. Dividing by the accumulated mass gives a weighted mean. The example checks this update against explicit historical weights.
- **Elliptical neighborhood.** The location score decreases from the center to the boundary of an ellipse. The example normalizes the scores of four candidate cells. These weights describe location alone, not the final contributions to a forecast.

The example supplies the controls and geometry directly. Its output illustrates the operations and does not reproduce the paper's evaluation scores.

## Key settings

All datasets use half-hour intervals and a 12-step horizon. The model uses nine lower groups per flow direction, nine upper groups, three memory states per group and nine neighboring flow combinations per upper group. The Mamba width and state dimension are 96 and 16. The optimizer is AdamW with a learning rate of 0.001, batch size 256 and seed 20260907.

| Dataset and access instructions | Spatial units | History (steps) | Test period |
|---|---|---:|---|
| [TaxiBJ](https://github.com/TolicWang/DeepST/blob/master/data/TaxiBJ/README.md) | 32 × 32 cells | 672 | Last 28 available dates |
| [TaxiCQ](https://github.com/CQRhinoZ/TaxiCQ) | 20 × 25 cells | 672 | Last 28 available dates |
| [NYC-Bike via UrbanGPT](https://huggingface.co/datasets/bjdwh/UrbanGPT_ori_stdata/tree/497309065bbf114393c2898aec7517961ddc1798) | 80 regions | 12 | December 2021 |

Use the respective providers' access instructions and citation terms. The supplementary material reports the training stages and evaluation protocol.
