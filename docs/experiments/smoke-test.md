# Smoke test

The smoke test shows that the whole pipeline works before we start long experiments. It trains the baseline K0 once, with one seed, for 10 epochs. It is not part of the main study, and we used none of its results to choose a setting.

```sh
uv run idpa smoke-test
```

The command trains the model, measures it during the training on the training and validation set and at the end also on the test set, aggregates the results and draws the learning curves. It saves everything in `output/experiments/smoke-test/`, which Git ignores.

## Results

All runs used K0 with the seed `6137782349153105191`:

| Epochs | Device          | Validation accuracy, last epoch | Test accuracy |
| -----: | --------------- | ------------------------------: | ------------: |
|     10 | CPU             |                         87.89 % |       88.10 % |
|     10 | Apple GPU (MPS) |                         88.38 % |       88.43 % |
|    100 | CPU             |                         88.95 % |       89.56 % |

This shows, that the model is capable of learning and the pipeline does work.

**We saw test results before the main study.** The [pre-registration](./preregistration.md#what-we-already-know) discloses this.

## Same seed, same device, same result

Two runs with the same seed on the CPU give identical weights and measurements, except for the training time. [`test_smoke_test.py`](../../src/idpa/tests/test_smoke_test.py) checks this automatically.

The CPU and the MPS device give different results with the same seed, as the table shows. We therefore have to run the whole main study on one device. The pilot ran on the CPU, which is also the default.
