# Experiments

This document describes the configurations of our ablation study, the settings that stay fixed and the values we
measure. [about.md](../about.md) describes the research goal. [`variants.py`](../../src/idpa/experiments/shared/variants.py)
defines the configurations in code.

## Overview

We start from a baseline model, K0, and change one factor at a time. We make two deliberate exceptions:

- We test activation and initialization in all six combinations, K0 to K5, because the two factors interact.
- K10 and K11 change the optimizer and its learning rate together. The section on limitations explains why.

This gives 12 configurations. We train each configuration with 5 seeds, so the main study has 60 runs.

## Configurations

| ID  | Factor                        | Changed setting                                | Trainable parameters |
| --- | ----------------------------- | ---------------------------------------------- | -------------------: |
| K0  | Baseline, ReLU with He        | None                                           |              118,282 |
| K1  | Activation and initialization | ReLU with Xavier initialization                |              118,282 |
| K2  | Activation and initialization | Sigmoid with He initialization                 |              118,282 |
| K3  | Activation and initialization | Sigmoid with Xavier initialization             |              118,282 |
| K4  | Activation and initialization | Tanh with He initialization                    |              118,282 |
| K5  | Activation and initialization | Tanh with Xavier initialization                |              118,282 |
| K6  | Network depth                 | 1 hidden layer                                 |              101,770 |
| K7  | Network depth                 | 4 hidden layers                                |              151,306 |
| K8  | Network width                 | 32 neurons per hidden layer                    |               26,506 |
| K9  | Network width                 | 512 neurons per hidden layer                   |              669,706 |
| K10 | Optimizer                     | SGD, $\eta = 0.01$                             |              118,282 |
| K11 | Optimizer                     | SGD with momentum, $\mu = 0.9$, $\eta = 0.001$ |              118,282 |

A network with layer sizes $d_0, \dots, d_{L+1}$ has $\sum_{i=0}^{L} (d_i \cdot d_{i+1} + d_{i+1})$ trainable
parameters. The sum counts the weights and the biases of every layer. `src/idpa/tests/test_neuralnetwork.py` checks the
counts in the table.

### Activation and initialization in K0 to K5

We combine ReLU, Sigmoid and Tanh with He and Xavier initialization. This separates the effect of the activation
function from its interaction with the initialization.

- Sigmoid tests whether the learning difficulties from the theory part appear in our small model. These difficulties are
  saturation and vanishing gradients.
- Tanh is a related activation function that also produces negative values.

### Network depth and width in K6 to K9

- K6 has 1 hidden layer and K7 has 4. The baseline has 2. All three keep 128 neurons per hidden layer.
- K8 and K9 keep 2 hidden layers. K8 uses 32 neurons per layer and K9 uses 512. The baseline uses 128.

A change in depth or width also changes the number of trainable parameters. We report the number for every configuration
and treat it as a confounding factor in the analysis.

### Optimizer in K10 and K11

K10 and K11 use the baseline architecture. K10 replaces Adam with SGD. K11 replaces Adam with SGD with momentum. Adam
and SGD use their standard learning rates. K11 derives its learning rate from K10:

| Optimizer              | Learning rate $\eta$ | Source                                       |
| ---------------------- | -------------------- | -------------------------------------------- |
| Adam, K0 to K9         | 0.001                | Kingma & Ba (2015)                           |
| SGD, K10               | 0.01                 | Bengio (2012, p. 9)                          |
| SGD with momentum, K11 | 0.001, $\mu = 0.9$   | Derived from K10 with Bishop & Bishop (2024) |

Momentum raises the effective learning rate from $\eta$ to $\frac{\eta}{1-\mu}$ (Bishop & Bishop, 2024, pp. 220-221).
With $\mu = 0.9$, K11 has an effective learning rate of $\frac{0.001}{1-0.9} = 0.01$. This is the learning rate of K10.

The effective learning rate only holds once momentum has built up over many steps with a similar gradient. The first
step of K11 is one tenth the size of a step of K10. In the long run, the steps of K10 and K11 have the same size.

## Fixed settings

Every configuration uses these settings, except where the configuration table lists a change.

| Setting               | Value                                                                                                | Defined in                                                                       |
| --------------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| Dataset               | Fashion-MNIST, 28 × 28 grayscale images, 10 classes                                                  | [about.md](../about.md#dataset)                                                  |
| Data split            | 50,000 training, 10,000 validation and 10,000 test images, stratified by class                       | [`split.py`](../../src/idpa/experiments/shared/dataset/split.py)                 |
| Images per class      | 5,000 in the training set, 1,000 in the validation set, 1,000 in the test set                        | [`split.py`](../../src/idpa/experiments/shared/dataset/split.py)                 |
| Split seed            | `20261221`, set once and separate from the run seeds                                                 | [`split.py`](../../src/idpa/experiments/shared/dataset/split.py)                 |
| Preprocessing         | Pixels scaled to $[0, 1]$ and flattened to 784 values                                                | [`fashion_mnist.py`](../../src/idpa/experiments/shared/dataset/fashion_mnist.py) |
| Input layer           | 784 neurons                                                                                          | [`variants.py`](../../src/idpa/experiments/shared/variants.py)                   |
| Output layer          | 10 neurons                                                                                           | [`variants.py`](../../src/idpa/experiments/shared/variants.py)                   |
| Hidden layers of K0   | 2 layers with 128 neurons each, ReLU                                                                 | [`variants.py`](../../src/idpa/experiments/shared/variants.py)                   |
| Loss function         | Cross-entropy. The loss applies the softmax itself.                                                  | [`loss.py`](../../src/idpa/lib/ai/neuralnetwork/loss.py)                         |
| Optimizer of K0 to K9 | Adam, $\eta = 0.001$                                                                                 | [`variants.py`](../../src/idpa/experiments/shared/variants.py)                   |
| Batch size            | 32                                                                                                   | [`loaders.py`](../../src/idpa/experiments/shared/dataset/loaders.py)             |
| Shuffling             | The run seed reshuffles the training set every epoch. The validation and test sets keep their order. | [`loaders.py`](../../src/idpa/experiments/shared/dataset/loaders.py)             |
| Biases                | 0 at the start                                                                                       | [`initialization.py`](../../src/idpa/lib/ai/neuralnetwork/initialization.py)     |
| Epochs                | 20 for every configuration, chosen in the [pilot](./pilot.md)                                        | [`settings.py`](../../src/idpa/experiments/shared/settings.py)                   |
| Target accuracy       | Validation accuracy of 88 %, chosen in the [pilot](./pilot.md)                                       | [`settings.py`](../../src/idpa/experiments/shared/settings.py)                   |

### Weight initialization

Both initializations draw the weights from a normal distribution with mean 0. With one distribution for both, the shape
of the distribution is not a second changing factor. The theory often shows Xavier initialization with a uniform
distribution instead.

In the formulas, $n_{in}$ is the number of inputs of a layer and $n_{out}$ is its number of outputs:

| Initialization | Variance                     | Standard deviation                  |
| -------------- | ---------------------------- | ----------------------------------- |
| He             | $\frac{2}{n_{in}}$           | $\sqrt{\frac{2}{n_{in}}}$           |
| Xavier         | $\frac{2}{n_{in} + n_{out}}$ | $\sqrt{\frac{2}{n_{in} + n_{out}}}$ |

### Seeds

We train every configuration once with each of these five seeds. [`random.py`](../../src/idpa/experiments/shared/random.py)
defines them.

```text
6137782349153105191
8105000158124317790
13092188962221559300
762690118448033575
1815694167437614983
```

The seed sets the initial weights and the order of the training batches. A run with the same configuration and seed
gives identical results.

## Measurements

### Per epoch

We record one `EpochResult` row after every epoch:

| Column                | Meaning                                                                                         |
| --------------------- | ----------------------------------------------------------------------------------------------- |
| `train_loss`          | Mean cross-entropy on the training set, as a running average over the epoch                     |
| `train_accuracy`      | Share of correctly classified training images, from 0 to 1, as a running average over the epoch |
| `validation_loss`     | Mean cross-entropy on the validation set after the epoch                                        |
| `validation_accuracy` | Share of correctly classified validation images, from 0 to 1, after the epoch                   |
| `time_s`              | Training time of the epoch in seconds, without the validation                                   |

For the running average, each batch counts with the predictions the model made before that batch's weight update. The
training values therefore describe the model during the epoch, not the model at its end. In epoch 1 the training accuracy can be lower than the validation accuracy.

### Per batch

We record one `BatchResult` row for every training batch and save the rows in a separate file per run, for example
`K0_seed-6137782349153105191_batches.csv`. An epoch has 1,563 batches. The last one has 16 images instead of 32.

| Column           | Meaning                                                          |
| ---------------- | ---------------------------------------------------------------- |
| `epoch_index`    | Epoch of the batch, starting at 1                                |
| `batch_index`    | Position of the batch in its epoch, starting at 1 in every epoch |
| `train_loss`     | Mean cross-entropy of the batch, before its weight update        |
| `train_accuracy` | Share of correctly classified images in the batch, from 0 to 1   |

These values show how a model learns within an epoch. They are raw and noisy, because one image changes the accuracy of
a batch by about 3 percentage points. We smooth them only in the diagrams. No hypothesis test uses them. We measure the
validation set only once per epoch.

### Per run

We record one `RunSummary` row for every run after training:

| Column                        | Meaning                                                                                                                          |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `test_accuracy`, `test_loss`  | Main measure. We evaluate the model from the last epoch once on the test set.                                                    |
| `epochs_to_target_validation` | Learning speed. The first epoch in which the validation accuracy reaches the target accuracy. Empty if the run never reaches it. |
| `best_validation_epoch`       | Additional value. The epoch with the highest validation accuracy. No hypothesis test uses it.                                    |
| `best_validation_accuracy`    | Additional value. The validation accuracy of that epoch.                                                                         |

No training step and no decision uses the test set. We evaluate it exactly once per run, at the end.

## Procedure

1. Pilot, [#21](https://github.com/lorinsteiner/bms-idpa/issues/21). We train K0 with the five seeds and look only at
   the validation set. From the learning curves we set the number of epochs and the target accuracy for all
   configurations. [pilot.md](./pilot.md) documents the results and the decision.
2. Main study, [#23](https://github.com/lorinsteiner/bms-idpa/issues/23). We train all 12 configurations with all 5
   seeds. Every run uses the same data split and the number of epochs from the pilot.
3. Evaluation, [#20](https://github.com/lorinsteiner/bms-idpa/issues/20). We evaluate each trained model on the test set
   and aggregate the results of the 5 seeds per configuration.

## Limitations

- K6 to K9 change the number of trainable parameters together with the depth or width. We compare the architectures
  together with their different sizes.
- K10 and K11 differ from K0 in the optimizer and in the learning rate. A difference between K0 and K10 has two possible
  causes, and we can't separate them. A learning rate search for each optimizer would exceed the time budget of the
  project.
- The results apply only to Fashion-MNIST, this architecture and these
  settings. [about.md](../about.md#scope-and-limitations) describes the scope.
