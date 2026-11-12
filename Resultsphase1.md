# Phase 1 — Queen layer: first results and multi-class validation

This file is a simple record of the first phase of the project: building the
Queen layer, showing that it reduces model stealing, and testing whether
attacks that mix classes or spread out can get around it.

## Goal

Build a defence layer ("Queen") that makes it harder for someone to train a
copy of an image classifier by sending it many queries, then check that the
defence still works when the attacker changes strategy.

## Setup

| item | value |
|---|---|
| victim model | CIFAR-10 image classifier |
| victim accuracy | **95%** |
| attack data | CIFAR-100 images (a different dataset from training) |
| defence | Queen layer: query-frequency tracking + clustering |

### What the Queen layer does, in plain words

- Every answer the model gives is a list of probabilities, for example
  "dog 0.80, cat 0.12, car 0.03, ...".
- Queen watches how much **new** information each user collects, per class.
- When a user collects too much for a class, Queen changes the probabilities it
  returns. The changes are made so that a copy trained on those answers learns
  the wrong thing.
- The change is small enough that the top answer (the class name) usually stays
  the same, so normal users still get a usable service.

## Result: the basic attack is strongly reduced

| test | without Queen | with Queen |
|---|---|---|
| normal copying attack | **70%** | **~38%** |

The team's explanation: the defence's "gradient reversal" step changes the
softmax probabilities that the attacker trains on. The attacker still gets
labels that look correct, but the confidence values are distorted, so the copy
learns a distorted model.

This broadly reproduces what the paper reports. The paper used heavier datasets
and a different model, so the numbers are not directly comparable.

## Multi-class attack validation

The instructor asked for a test where the attacker does not use one class only.

- **Three-class test:** images drawn from three CIFAR-100 classes, with roughly
  equal selection probability (about one third each).
- **Distributed test:** the attack traffic was spread out rather than coming as
  one concentrated stream.

**Reported outcome:** Queen handled both. The attacker did not recover its
accuracy when classes were mixed or when the traffic was spread out.

**Conclusion recorded at the end of this phase:** because the layer already
handles mixed-class and distributed querying, the suggested GMM extension was
not needed.

## The GMM idea (considered, not integrated)

- **Idea:** compare the distribution of classes a user asks about with the
  expected balanced distribution across the dataset. If a user asks about only
  a subset of classes, the distributions will not match, which could signal
  misuse.
- **Possible tools:** a Gaussian Mixture Model (GMM) with a closeness
  threshold, or a divergence measure such as KL divergence.
- **Why it was dropped:** the multi-class test showed that mixing classes does
  not break Queen, so there is no obvious mismatch to detect.

Phase 2 later checked this from the other side, and reached the same
conclusion for a different reason: the real weakness is **repeated queries and
budgets split across accounts**, not the class mix. A distribution check would
look at the wrong signal. See `Resultsphase2.md`.

## What phase 1 establishes, and what it does not

**Establishes:**

- A normal copying attack is strongly reduced (70% down to about 38%).
- Mixing three classes did not defeat the layer in these tests.
- Spreading the attack out did not defeat the layer in these tests.

**Does not establish:**

- That the layer holds against an attacker who deliberately exploits the
  defence's own rules (for example, sending near-duplicate images on purpose).
  That is exactly what phase 2 tested.

**Note on the numbers:** the figures in this file are the results reported by
the student team. They were not re-measured inside this repository. Phase 2
used a smaller CPU model (85.3% accuracy), so its numbers should not be
compared directly with the 95% model used here.

## Next

`Resultsphase2.md` — a harder test of the same defence, and what it found.
