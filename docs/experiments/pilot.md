# Pilot

The pilot sets the two values that must be fixed before the main study:

- the number of epochs and
- the target accuracy for the learning speed.

This page documents the decision for the pre-registration
([#22](https://github.com/lorinsteiner/bms-idpa/issues/22)).

## Decision

Decided on 28 December 2026, before the main study. Both values apply to all configurations, K0 to K11.

| Setting         | Value                    |
| --------------- | ------------------------ |
| Epochs          | 20                       |
| Target accuracy | 88 % validation accuracy |

[`settings.py`](../../src/idpa/experiments/shared/settings.py) defines both values in code.

## Setup

We trained the baseline K0 with the [five seeds](./experiments.md#seeds) for 30 epochs each.
We ran the pilot on the CPU of a M5 Pro chip:

```sh
uv run idpa pilot
```

The pilot uses only the training and validation sets.
It never evaluates a model on the test set, so it writes no `summary.csv`.

The results are being generated in `output/experiments/pilot/`. Git ignores this folder, but the same command recreates the results:

- one epoch CSV, one batch CSV and the model weights per seed
- `K0_learning_curves` and `K0_most_changed_batches` as SVG and PNG, each with all five seeds in one diagram

## Results

The table shows the mean of the five seeds, and the lowest and highest validation accuracy among them:

| Epoch | Validation accuracy |  Lowest | Highest | Validation loss | Training accuracy |
| ----: | ------------------: | ------: | ------: | --------------: | ----------------: |
|     1 |             85.37 % | 85.01 % | 85.62 % |           0.401 |           82.00 % |
|     5 |             87.61 % | 87.08 % | 88.38 % |           0.339 |           88.92 % |
|    10 |             88.38 % | 87.89 % | 88.79 % |           0.333 |           90.94 % |
|    15 |             89.06 % | 88.89 % | 89.32 % |           0.339 |           92.31 % |
|    20 |             88.86 % | 88.54 % | 89.09 % |           0.367 |           93.36 % |
|    25 |             89.02 % | 88.73 % | 89.38 % |           0.385 |           94.21 % |
|    30 |             89.07 % | 88.91 % | 89.45 % |           0.435 |           94.91 % |

This table shows the first epoch in which each seed reaches a possible target accuracy:

| Seed                   | 87 % | 87.5 % | 88 % | 88.5 % | 89 % |
| ---------------------- | ---: | -----: | ---: | -----: | ---: |
| `6137782349153105191`  |    3 |      4 |    4 |     12 |   13 |
| `8105000158124317790`  |    4 |      4 |    8 |      8 |   12 |
| `13092188962221559300` |    4 |      5 |    5 |      7 |   14 |
| `762690118448033575`   |    3 |      5 |    6 |      8 |   19 |
| `1815694167437614983`  |    5 |      6 |    6 |      9 |   15 |

## Reasons

### 20 epochs

- The mean validation accuracy rises until about epoch 15. From epoch 15 to epoch 30 it stays between 88.6 % and 89.1 %.
- The mean validation loss is lowest in epoch 7 and clearly rises after epoch 15, while the training accuracy keeps rising. K0 overfits roughly after epoch 15, so more epochs don't improve it.
- 20 epochs are 5 more than K0 needs. This leaves some room for configurations that learn more slowly.

### Target accuracy of 88 %

- All five seeds reach 88 %, between epoch 4 and epoch 8. This is well before epoch 20, so a slower configuration may still reach the target.
- 88 % is about one percentage point below the level that K0 reaches in the end. At 89 %, the seeds need between 12 and 19 epochs, and random variation between epochs decides when a run reaches the target.
- At 87 %, K0 reaches the target after 3 to 5 epochs. This leaves less room to show that a configuration learns faster.

88 % is therefore a compromise: low enough that slower configurations have a chance to reach it within 20 epochs, and high
enough that faster configurations can stand out from K0.

## Limitations

- The pilot covers only K0. We don't know whether 20 epochs are enough for slower configurations, for example Sigmoid (K2, K3) or SGD (K10, K11). Their results describe the state after 20 epochs, not the best result they could reach.
- A configuration may never reach 88 %. Its `epochs_to_target_validation` then stays empty, and we report how many of its runs reached the target.
- We chose both values by looking at the curves, not with a rule that we fixed before the pilot.
