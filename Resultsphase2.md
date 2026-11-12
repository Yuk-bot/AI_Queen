# Phase 2 — Testing Queen harder

Phase 1 showed that Queen reduces a normal copying attack, and that mixing
classes or spreading the attack out did not break it. Phase 2 rebuilt Queen
from scratch in a small, fully controlled setup and asked three harder
questions:

1. Does the defence still work when it is rebuilt independently?
2. Can a **careful** attacker get around it?
3. What does the defence cost **normal users**?

This file is the plain-language summary. The full technical log, with every
command and every table, is in `RESULTS.md`.

## Setup, in plain words

| item | value |
|---|---|
| victim model | small CIFAR-10 classifier, **85.3%** accuracy |
| why smaller | phase 2 ran on a CPU only, so a small model was used |
| attacker | trains a copy from 8000 queries |
| shadow models | 3 small models used to build the altered answers |

Two settings control the defence:

- **`t` (the limit).** How much new information a user may collect per class
  before the defence starts fighting back. Set to 0.2.
- **`r` (the repeat radius).** How close two queries must be before the second
  one counts as "the same" and adds no new information. The paper's fixed value
  of 0.005 never triggers on this model, so `r` was set as a fraction of the
  model's natural distance scale; 0.05 is the smallest value that works here.

The numbers below are not comparable with phase 1's 95% model.

## Result 1 — the basic defence works

| | copy accuracy |
|---|---|
| no defence | 71.7% |
| with Queen | **52.1%** |

That is a 19.6-point drop, the same direction as phase 1 (70% to 38%), but a
smaller effect because the model, dataset and attack are different.

## Result 2 — a careful attacker still wins

This is the main finding of phase 2.

An attacker who plans how many queries it can afford, and stays just under the
limit, reaches **64.7%** — about **90% of the no-defence accuracy**.

The strongest trick is even simpler. Queen's rule says: *a query that adds no
new information gets a normal answer.* So the attacker sends near-duplicate
images on purpose. Result:

| attacker | distinct images | normal answers | copy accuracy |
|---|---|---|---|
| no defence | 2251 | — | 57.8% |
| careful, near-duplicate trick | 2251 | **100%** | **59.1%** |

The trick does not just match no-defence accuracy on the same images — it is
slightly **better**, because the repeated queries add free training data.

Two supporting checks:

- **Same information, no benefit.** When the attacker was given the same number
  of distinct images (4400), Queen scored 64.2% against 64.65% with no defence.
  In other words, at equal coverage the defence does essentially nothing. Its
  whole effect is that it limits how many *distinct* images can be queried.
- **Why phase 1's three-class test did not catch this.** The three-class test
  still asked for new information from each class. It never used the
  "no new information, normal answer" rule, so it did not test this weakness.

## Result 3 — the two settings decide almost everything

With `t = 0.2`, changing `r`:

| `r` fraction | copy accuracy | what happens |
|---|---|---|
| 0.01 or 0.02 | ~65% | `r` is too small to ever trigger; defence is off |
| **0.05** | **53%** | the smallest value that actually works |
| 0.10 | 34% | strong, but normal users lose about 33 accuracy points |

Changing `t` (with `r` at 0.05):

| `t` | copy accuracy | note |
|---|---|---|
| 0.05 | 26% | very strong, very expensive for normal users |
| 0.10 | 36% | strong, expensive |
| **0.20** | **53%** | the paper's value |
| 0.30 | 63% | much cheaper, much weaker |
| 0.40 and above | ~65% | the data cannot reach this limit, so the defence never fires |

So the defence is not a smooth dial. It is on or off depending on `r`, and `t`
only helps up to the point the traffic can reach.

## Result 4 — protection is uneven across classes

In an 8000-query attack, only **7 of 10 classes** were flagged. The other three
were learned for free (they still lost some accuracy, but were not protected).

This is the real reason class choice matters: an attacker does not need to mix
classes, it needs to **find and use the classes that are not protected**.

## Result 5 — smarter attackers

- **The attacker can measure `t`.** By watching when a repeated query's answer
  changes, the attacker recovered the limit almost exactly
  (0.0501, 0.0999, 0.2002) in 200–800 queries, without being told what it was.
- **More honest answers does not mean safer.** A 4000-query attack got 57.1%
  with about 2238 normal answers. An 8000-query attack got 52.2% with about
  3500 normal answers. More normal answers, **lower** accuracy — because the
  extra ones arrive together with corrupted answers that poison the copy.
- **The literature's "strong" selector was weaker here.** pBayes, which picks
  the most uncertain inputs, reached 60.3% with no defence against 63.6% for
  the simple attacker, and 56.8% against 57.1% with Queen.
- **Splitting the attack across accounts defeats the per-user limit.** Four
  accounts each stay under the limit, so all answers are normal and the copy
  reaches 65.7%, exactly the no-defence result. If the service pools the budget
  across accounts, the defence is restored exactly (48.0%).

## Result 6 — what the defence costs normal users

The cost depends on **how many images a normal user sends**, not on any
per-query ratio.

| normal user sends | answers altered | accuracy loss |
|---|---|---|
| 100 images per class | 39% | **0.0 points** (85.0% vs 85.0%) |
| 300 per class | 41% | −1.7 points |
| 1000 per class (the whole test set) | 62% | **−27.7 points** |

So a normal user who labels 100 images per class pays almost nothing, but a
user who evaluates the full test set is treated like an attacker and loses
about 28 accuracy points.

Speed (CPU):

| response | time per query |
|---|---|
| normal answer | 1.07 ms |
| altered answer | 1.73 ms |
| "reversed" answer (the strongest) | 9.31 ms |

Sending 32 queries at once gives **no speed-up** (1.00×), because the defence
processes them one at a time.

## Result 7 — a one-line alternative matches Queen

If the model returns only the top class and hides the probabilities, the copy
reaches **57.1%** with no defence at all. Queen's defended result is **57.05%**.

So at this query budget, simply hiding the probability values does as much as
the whole defence, and costs normal users nothing.

One caveat: this was a single run, and the two values are within normal run-to-run
noise (about ±1.5 points). The fair claim is "no better than a hard label", not
"exactly equal".

## Result 8 — price at a fixed detection rate

If the service wants to catch a given share of attack queries, this is what
normal users pay at the same setting:

| attack queries caught | normal-user false positives |
|---|---|
| 50% | 40% |
| 75% | 54% |
| 90% | 77% |

These false-positive numbers are measured on shorter benign streams, so they
are a lower bound; the 1000-per-class numbers in Result 6 are the realistic
long-run cost.

## The fix — what can actually be changed

There are two measured fixes and one untested idea.

**Fix 1: do not answer repeated queries normally.**
Treat a near-duplicate query as sensitive and alter its answer too.

- Measured effect: careful attacker falls from **59.1% to 48.9%**.
- Cost: normal users' altered answers rise from 41% to **70%** (about twice the
  confidence drift).

**Fix 2: pool the query budget across accounts.**
One budget per real user, not one per account.

- Measured effect: four-account attack falls from **65.7% to 48.0%**, exactly
  restoring the single-account defence.
- Cost: none in accuracy. The service must be able to link accounts (API key,
  payment identity, device), which is a policy decision.

**Fix 3 (not tested): a per-class honest-answer quota.**
Allow a fixed number of normal answers per class, then stop being normal.
This would limit the leak directly and make the honest-user cost predictable.
It needs one experiment before it can be recommended.

**The honest limit.** Even with Fixes 1 and 2, the careful attacker still keeps
about **68%** of the no-defence accuracy. The defence slows copying down; it
does not stop it. Stopping it completely would mean refusing or corrupting
almost every answer, and then normal users cannot use the model.

## Why GMM is not the fix

- A GMM or distribution check would look at **which classes** a user asks
  about.
- Phase 1's tests (three-class, distributed) and phase 2's tests both show that
  mixing classes is not the weakness.
- The measured weaknesses are **repeated queries** and **budgets split across
  accounts**.
- So a distribution check would look at the wrong signal and would not catch
  the failure we actually found.

## Bottom line for the report

- Queen clearly reduces a normal copying attack: **71.7% down to 52.1%**.
- A careful attacker still keeps **~90%** of the no-defence accuracy, by using
  the "repeat gets a normal answer" rule.
- That attacker can be pushed to **68%** by two rule changes; one of them
  (altering repeats) is expensive for normal users.
- The cost to normal users depends on volume: **free at 100 per class**,
  **−27.7 points at 1000 per class**.
- Hiding the probabilities alone matches Queen at this budget, at zero cost.
- The failure is **not** class mixing, so a GMM extension would not address it.

## Honest limits of phase 2

- Small CPU model (85.3%), not phase 1's 95% model. Numbers are not comparable.
- Main numbers use CIFAR-10; CIFAR-100 was used only as an out-of-distribution
  auxiliary check.
- No ResNet-18 experiments.
- Several published baselines (ModelGuard, PRADA, MAD, randomized smoothing,
  activation minimization) were not implemented, so they are not compared.
- Some results use one seed; run-to-run noise is about ±1.5 accuracy points.
- The three-class and distributed tests from phase 1 were not re-run against
  the deliberate near-duplicate attacker. That combination is the most
  important thing still untested.
