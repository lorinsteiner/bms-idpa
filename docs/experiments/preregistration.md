# Pre-registration

Date: 29 December 2026

This document fixes our hypotheses and evaluation rules before the main study. We have not trained any of the configurations K1 to K11 for the study yet. [experiments.md](./experiments.md) describes the configurations and measurements in detail.

## What we already know

We already had these results when we wrote this document. All of them come from the baseline K0:

- The [smoke test](./smoke-test.md) checks that the pipeline works. It trained K0 with the seed `6137782349153105191` and measured it on the training, validation and test sets. The test accuracy was 88.10 % (CPU) and 88.43 % (Apple GPU, MPS) after 10 epochs, and 89.56 % after 100 epochs. We used none of these results to choose a setting. Except for the number of epochs and the target accuracy, we chose the settings in [experiments.md](./experiments.md) based on the literature before we ran any experiments.
- The [pilot](./pilot.md) trained K0 with all five seeds and measured it on the validation set. We used it to choose the number of epochs and the target accuracy.

## Hypotheses

The hypotheses come from our paper. We predict a direction only where the literature gives a clear one.
Learning speed is the first epoch in which a run reaches the target accuracy on the validation set.

| ID  | Factor         | Hypothesis                                                                                                   | Measure        | Comparisons                            |
| --- | -------------- | ------------------------------------------------------------------------------------------------------------ | -------------- | -------------------------------------- |
| H1  | Activation     | If Sigmoid replaces ReLU in the baseline, the mean test accuracy drops with both initializations.            | Test accuracy  | K0 higher than K2, K0 higher than K3   |
| H2  | Initialization | If the initialization fits the activation function, the network reaches the target accuracy in fewer epochs. | Learning speed | K0 faster than K1, K5 faster than K4   |
| H3  | Optimizer      | If SGD, with or without momentum, replaces Adam, the network needs more epochs to reach the target accuracy. | Learning speed | K0 faster than K10, K0 faster than K11 |

The reasons for these hypotheses are described in the paper.

## Exploratory questions

We make no prediction for these questions:

- **Depth.** How does the number of hidden layers affect the test accuracy? We compare K6 and K7 with K0.
- **Width.** How does the number of neurons per hidden layer affect the test accuracy? We compare K8 and K9 with K0.
- **Variation.** How much does the test accuracy of a configuration vary between its five runs?

The literature gives no clear direction for depth and width. A larger capacity also doesn't guarantee that training finds better parameters.

Any other comparison that we report is exploratory too, for example the effect of the initialization on the test accuracy.

The reasons for these exploratory questions are described in the paper.

## Settings from the pilot

| Setting         | Value                    |
| --------------- | ------------------------ |
| Epochs          | 20                       |
| Target accuracy | 88 % validation accuracy |

Both values apply to all configurations, K0 to K11. [pilot.md](./pilot.md) gives the reasons and
[`settings.py`](../../src/idpa/experiments/shared/settings.py) defines the values.

## Test rule

- We measure every run once on the test set, with the model from the last epoch, epoch 20. This gives the test accuracy that we use for the hypotheses.
- We also report the epoch with the highest validation accuracy and that accuracy, as extra information.
- We don't change a setting because of a test result.

## Decision rules

The same rule from chapter 2.3 of our paper applies to all comparisons, including the exploratory ones:

- A difference is **clear** if the ranges of the five runs of the two configurations don't overlap. A range goes from the lowest to the highest value. If the ranges share a value, they overlap.
- A comparison supports its hypothesis if the difference is clear and the mean lies in the predicted direction.
- A hypothesis is **supported** only if both of its comparisons support it.

For the learning speed, a run may never reach the target accuracy. We count such a run as slower than every run that reaches the target. One configuration is clearly faster only if each of its runs is faster than every run of the other configuration. If both configurations have runs that never reach the target, the difference is not clear. We also report how many of the five runs reach the target, and the mean number of epochs of those runs.

We report the result of every comparison, including differences that are not clear or go against the prediction. With five runs per configuration, we make no claims about statistical significance.

## Learning rates

Every optimizer has one fixed learning rate. We don't tune it.

| Optimizer              | Configurations | Learning rate $\eta$ | Source                                                    |
| ---------------------- | -------------- | -------------------- | --------------------------------------------------------- |
| Adam                   | K0 to K9       | 0.001                | Kingma & Ba (2015, p. 2)                                  |
| SGD                    | K10            | 0.01                 | Bengio (2012, p. 9)                                       |
| SGD with momentum, 0.9 | K11            | 0.001                | Derived from K10 with Bishop & Bishop (2024, pp. 220-221) |

With momentum $\mu$, the effective learning rate is $\frac{\eta}{1-\mu}$. For K11 this gives $\frac{0.001}{1-0.9} = 0.01$, the learning rate of K10. [experiments.md](./experiments.md#optimizer-in-k10-and-k11) explains the derivation and its limits.

K10 and K11 change the optimizer and the learning rate together. We can't tell which of the two causes a difference from K0. We can only tell that they together make a difference.

## Seeds

We train every configuration once with each of these five seeds, which gives 60 runs:

```text
6137782349153105191
8105000158124317790
13092188962221559300
762690118448033575
1815694167437614983
```

[`random.py`](../../src/idpa/experiments/shared/random.py) defines them. The seed sets the initial weights and the order of
the training batches. We don't replace a seed because of its result. If a run stops because of a technical error, we
repeat it with the same seed.

## Changes after this date

We don't edit the sections above once the main study has started. If we have to deviate from them, we add the date, the
change and the reason here.

No changes so far.
