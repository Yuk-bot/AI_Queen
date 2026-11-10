# QUEEN reimplementation — results log

All numbers below come from the `cpu` profile (SmallConvNet, 20 epochs, 3 shadow
models) unless stated otherwise. The `full` profile (ResNet-18, 200 epochs,
10 shadows) is the setting for final numbers and has not been run yet.

Reproduce any command with `$env:QUEEN_PROFILE='cpu'` set first.

---

## 0. Setup

| item | value |
|---|---|
| victim | SmallConvNet, 20 epochs, CIFAR-10 |
| victim test accuracy | **85.30%** |
| shadow models | 3, trained on 16,666 samples each, final train acc 32.8% |
| mapping net | 128-d features → 2-D, 30 epochs |
| 2-D center spread | std = [2.49, 3.73] |
| mean `avg_dist_2d` | **1.3697** |

The victim is 7 points weaker than the paper's 92.74%, and the shadows are much
weaker than the paper's (they are deliberately trained on a fraction of the
data, per the "incomplete piracy model" assumption). Absolute attack numbers
will therefore not match the paper; the *relative* effect of the defence is the
thing to read.

### `r` is scale-dependent

`r` is a radius in the 2-D feature space, so an absolute value like the paper's
`0.005` means something different for every mapping network. All sweeps here use

```
r = r_frac * mean(avg_dist_2d)
```

so `r_frac = 0.05` gives `r = 0.0685`. Results are reported in `r_frac` terms.

### Response ordering (a decision the paper leaves ambiguous)

The paper's Sec. IV-A states the rule directly: *"If the CQS of the predicted
class of the query does not exceed the threshold, the defender will perturb the
query in the feature space... If the CQS exceeds the threshold, the defender
launches gradient reverse."* Its four-condition list (Cond. A–D) enumerates
every combination of (in region, overlap, over threshold) **except** one:
in-region, not overlapping, over threshold. Grouping Cond. A and B as
"perturbed" means the threshold test dominates, so it is checked first: once a
class is flagged, every further query for that class is reversed, including
out-of-region ones.

This matters numerically — an earlier build that checked "out of region" first
produced 45 reversals on the balanced stream instead of 65, and understated the
utility cost. Only the threshold-first build is reported here.

---

## 1. E5 — false positives on benign users

Three benign query patterns, 3000 queries each, `t = 0.2`, `r_frac = 0.05`:

| stream | FPR | honest | perturb | reverse | utility | utility (undefended) | mean L1 drift | first crossing | p50 ms | p99 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| balanced | 0.408 | 1776 | 1159 | 65 | 0.840 | 0.857 | 0.303 | 2456 | 1.2 | 10.3 |
| random | 0.422 | 1735 | 1150 | 115 | 0.818 | 0.849 | 0.325 | 2093 | 1.2 | 10.1 |
| active | 0.628 | 1117 | 1883 | 0 | 0.602 | 0.602 | 0.182 | never | 1.7 | 2.5 |

`utility` is accuracy of the *returned* argmax against the true label.
`utility (undefended)` is the same for the clean victim answer on the same
queries. `FPR = 1 - honest/n`.

### What the FPR is actually made of

| stream | out of region (Cond. A) | in region | of which overlapping | distinct (adds coverage) |
|---|---|---|---|---|
| balanced | 1179 (39.3%) | 1821 | 905 (49.7%) | 916 |
| random | 1200 (40.0%) | 1800 | 879 (48.8%) | 921 |
| active | 1883 (62.8%) | 1117 | 389 (34.8%) | 728 |

Three separate mechanisms, three separate causes:

1. **Out-of-region (Cond. A).** The query's 2-D feature sits farther from its
   class center than that class's average distance. QUEEN answers it with
   feature perturbation. This fraction is a property of the *data
   distribution*, not of `t` or `r`: sweeping `r_frac` from 0.005 to 0.05 left
   the balanced FPR at 0.388–0.408. **No threshold tuning removes it.**
2. **Overlap.** Inside the sensitive region but within `r` of an earlier query
   for the same class → treated as a repeat. Below the threshold the paper
   returns the normal output (Cond. D). This is the only part of the FPR that
   `r` controls, and it moves in the counter-intuitive direction: larger `r` →
   more overlaps → *lower* FPR.
3. **Gradient reverse.** Only fires after a class's CQS crosses `t`, i.e. after
   enough *distinct* in-region queries. This is the part the paper's Theorem 2
   is about.

### Reading the utility column

- balanced / random: utility drops 1.7 and 3.1 points. This is gradient reverse
  changing the argmax on ~2–4% of queries. Real, small, and it grows with the
  number of queries and with how concentrated the queries are per class (random
  crosses two classes, balanced one).
- active: utility is *identical* to undefended (0.602). Feature perturbation
  stops just before the argmax flips, so the label is preserved — the cost shows
  up as confidence drift (mean L1 0.18) instead of accuracy. An active-learning
  user therefore pays in *calibration*, not in labels.

### Latency by action (balanced stream)

| action | n | p50 | p95 | p99 | max |
|---|---|---|---|---|---|
| clean | 1776 | 1.11 | 1.47 | 1.81 | 4.64 |
| feature_perturb | 1159 | 1.80 | 2.29 | 2.83 | 3.46 |
| gradient_reverse | 65 | 10.23 | 11.65 | 12.17 | 12.17 |

Gradient reverse is **~9× the clean path** (30 projected-gradient iterations
plus 5 shadow forwards). Here it is also the rarest response, so it shows up
mostly in the tail: the overall mean is 1.46 ms/query, but p99 is 10.3 ms. That
is a property of *this* mix, not of the path — 44% of this attacker's queries
were still answered clean. For a user whose class is already flagged it becomes
the median response (p50 9.6 ms at `t = 0.05`, section 4). A benign user who
never crosses `t` never pays it; one who labels a lot of a single class does.

For reference the paper reports 4.28 s per 1000 queries (4.28 ms/query). We are
faster here, but on a 0.3M-parameter model on CPU versus their ResNet-18 on GPU,
so the two numbers are not comparable.

---

## 2. Ablation — should no-coverage queries be answered honestly?

The paper returns the normal output for overlapping queries below the threshold
(Cond. D). But the mapping collapses 128 dims to 2, so ~50% of in-region benign
queries already land within `r` of an earlier one. That makes overlap a
potential **free channel**: an attacker who clusters inputs in 2-D space could
harvest honest answers. `--overlap-action perturb` tests the strict alternative.

Balanced stream, 3000 queries, `t = 0.2`, `r_frac = 0.05`:

| overlap action | FPR | honest | perturb | reverse | utility | mean L1 drift |
|---|---|---|---|---|---|---|
| honest (paper, default) | 0.408 | 1776 | 1159 | 65 | 0.840 | 0.303 |
| perturb (strict) | 0.698 | 907 | 2028 | 65 | 0.840 | 0.570 |

Perturbing no-coverage queries costs the benign user **29 points of FPR and
roughly double the confidence drift, for zero accuracy benefit**. Whether it
buys any security is an empirical question for the attack experiment — if the
strict setting does not lower attack accuracy, the paper's choice is justified
and the "free channel" concern is not exploitable in practice.

---

## 3. Attack baseline

Knockoff-Nets, 8000 queries, 25 clone epochs, CIFAR-10 test split into 8000
query images + 2000 held-out eval images (disjoint from each other and from the
victim's training set), `t = 0.2`, `r_frac = 0.05`.

| defense | attack_acc | agreement | fidelity | η | perturbed | reversed |
|---|---|---|---|---|---|---|
| none | **0.7165** | 0.7485 | 0.839 | — | — | — |
| QUEEN (paper, overlap honest) | **0.5210** | 0.5470 | 0.610 | 3500 | 2418 | 2082 |
| QUEEN (overlap perturb) | **0.4825** | 0.5090 | 0.565 | 1422 | 4496 | 2082 |

`fidelity = attack_acc / victim_acc`, with the victim at 0.854 on the eval
split. Token accuracy is 71.7% → 52.1%, a **19.6-point drop (−27% relative)**;
fidelity falls from 0.839 to 0.610. 7 of 10 classes were flagged, first
reversal at query 2072 of 8000.

### The trade-off, side by side

Same `t` and `r`; benign numbers from section 2 (balanced stream).

| overlap action | attack_acc | η | benign FPR | benign utility | benign drift |
|---|---|---|---|---|---|
| honest (paper) | 0.521 | 3500 | 0.408 | 0.840 | 0.303 |
| perturb (strict) | 0.483 | 1422 | 0.698 | 0.840 | 0.570 |

So the "free channel" **is** real but expensive to close: the strict rule buys
3.9 attack points and a 59% reduction in η, at a cost of 29 points of benign
FPR and double the confidence drift. That is a bad trade for a benign-heavy
deployment and a defensible one for a query-heavy API, which is exactly the
kind of trade-off the paper does not quantify.

### Why the earlier CIFAR-100 run showed nothing

With CIFAR-100 as the auxiliary set the undefended clone only reached 50.5%,
and QUEEN moved it to 50.3% — a 0.2-point change, i.e. noise. That is not a
failure of the defence, it is a failure of the attacker: the victim's mean
max-probability on CIFAR-100 images is 0.515 with 53.5% of queries below 0.5, so
the soft labels it returns are close to uniform and there is almost nothing to
extract. **A defence can only be measured against an attack that works**, so the
in-distribution split is the setting that matters. Keep the CIFAR-100 number as
a hard-transfer reference.


---

## 4. `t` × `r` sweep: where the knobs actually bite

The paper fixes `t = 0.2` and `r = 0.005` and says nothing about either choice,
and nothing about what the choice costs benign users. This is a **cross through
their operating point**, not a full grid, so each knob is isolated:

- `r` sweep: `t = 0.2` fixed, `r_frac ∈ {0.01, 0.02, 0.05, 0.10}`
- `t` sweep: `r_frac = 0.05` fixed, `t ∈ {0.05, 0.10, 0.20, 0.40}`

7 unique points. Every point measures **both sides**: 3000 balanced benign
queries and a full 8000-query Knockoff run, same 25-epoch clone and eval split
as section 3.

```powershell
python evals/sweep_tr.py --budget 8000 --epochs 25      # 17.5 min
python evals/plot_sweep.py --baseline 0.7165            # -> logs/sweep_tr.png
```

| t | r_frac | r | benign FPR | benign util | drift | 1st crossing | attack acc | fidelity | η | reversed | classes | 1st rev |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.20 | 0.01 | 0.0137 | 0.393 | 0.857 | 0.271 | — | 0.6485 | 0.759 | 4752 | 0 | 0 | — |
| 0.20 | 0.02 | 0.0274 | 0.393 | 0.857 | 0.271 | — | 0.6535 | 0.765 | 4752 | 0 | 0 | — |
| **0.20** | **0.05** | **0.0685** | **0.408** | **0.840** | **0.303** | **2456** | **0.5330** | **0.624** | **3500** | **2082** | **7** | **2072** |
| 0.20 | 0.10 | 0.1370 | 0.679 | 0.505 | 0.879 | 516 | 0.3445 | 0.403 | 1170 | 6018 | 10 | 547 |
| 0.05 | 0.05 | 0.0685 | 0.842 | 0.289 | 1.237 | 266 | 0.2595 | 0.304 | 479 | 7191 | 10 | 163 |
| 0.10 | 0.05 | 0.0685 | 0.595 | 0.613 | 0.690 | 516 | 0.3580 | 0.419 | 1296 | 5832 | 10 | 635 |
| 0.40 | 0.05 | 0.0685 | 0.393 | 0.857 | 0.271 | — | 0.6600 | 0.773 | 4752 | 0 | 0 | — |

Undefended reference: `attack_acc = 0.7165`, `fidelity = 0.839`.

![sweep](logs/sweep_tr.png)

### `r` is a gain, not a radius

This is the mechanism behind the knee, and it is not what the prose suggests.
`QuerySession.add_sqs` adds

```
CQS += (r² / dbar²) · sqs²
```

so `r` **multiplies every query's contribution**. It also prunes duplicate
queries, and the two effects partly cancel — benign max CQS goes
0.0248 → 0.0789 → 0.2281 → 0.401 as `r_frac` goes 0.01 → 0.02 → 0.05 → 0.10,
i.e. only mildly super-linear even though the per-query gain is `r²`.

The consequence is that reaching `t` requires roughly **`1/r²` queries**:

| r_frac | attack max CQS (8000 q) | distinct queries to reach t = 0.2 |
|---|---|---|
| 0.01 | 0.0514 | ≈ 18k distinct (≈ 31k total) — *estimate* |
| 0.02 | 0.1404 | ≈ 6.8k distinct (≈ 11k total) — *estimate* |
| 0.05 | 0.3412 | crossed at query 2072 |
| 0.10 | 0.5556 | crossed at query 547 |

So at `r_frac ≤ 0.02` the defence **never fires within 8000 queries**: ζ stays
below `t`, `reversed = 0`, and the response collapses to feature perturbation
only. That is why attack accuracy is flat at 0.6485 / 0.6535 — those two rows
differ only by seed.

**"`r = 0.01` is safe" would be the wrong reading.** It is "0.01 does not cross
within this budget". The estimates above say a patient attacker with ~30k
queries trips it anyway. `(t, r, budget)` is really two free parameters, and the
paper fixes all three without saying so.

### The knee at `r_frac = 0.05` is real

All of the defence lives in a narrow window:

| step | attack acc | benign util | benign FPR |
|---|---|---|---|
| 0.02 → 0.05 | 0.6535 → 0.5330 (−12.1) | 0.857 → 0.840 (−1.7) | 0.393 → 0.408 |
| 0.05 → 0.10 | 0.5330 → 0.3445 (−18.8) | 0.840 → 0.505 (−33.5) | 0.408 → 0.679 |

Going **below** 0.05 buys the benign user 1.7 utility points and gives back
12 attack points — the defence switches off. Going **above** 0.05 buys 18.8
attack points for 33.5 utility points and a 27-point FPR increase — it
over-defends. `r_frac = 0.05` is the smallest radius that reaches `t` at all,
which is what makes the boundary sharp.

### `t` is monotone, and 0.2 is a *local* knee

At `r_frac = 0.05`:

| t | attack acc | benign util | benign FPR | reversed |
|---|---|---|---|---|
| 0.05 | 0.2595 | 0.289 | 0.842 | 7191 / 8000 |
| 0.10 | 0.3580 | 0.613 | 0.595 | 5832 |
| **0.20** | **0.5330** | **0.840** | **0.408** | 2082 |
| 0.40 | 0.6600 | 0.857 | 0.393 | 0 |

The exchange rates invert around the paper's value:

- **0.20 → 0.40**: the attacker gains 12.7 points, the benign user gains 1.7
  utility points. Reversal drops to **zero** — at `t = 0.40` the defence never
  fires on this traffic and behaves as perturbation-only. Bad trade.
- **0.20 → 0.10**: the attacker loses 17.5 points, the benign user loses 22.7
  utility points and 18.7 FPR points. Expensive on both sides.

So `t = 0.2` marks where the slope changes, which retroactively justifies the
paper's choice — but only locally, and only for this query budget.

### Feature perturbation carries a third of the effect

The three never-crossed rows are three independent seeds of the *same* regime
(`reversed = 0`, pure Cond. A perturbation): 0.6485, 0.6535, 0.6600 →
**0.654 ± 0.006**. Against the undefended 0.7165 that is **−6.2 points from
feature perturbation alone**, with benign utility untouched (0.857, identical to
undefended) and FPR 0.393.

Total defence effect is 0.7165 → 0.527 (−19.0). So:

| component | attack points removed |
|---|---|
| feature perturbation (Cond. A) | ≈ 6.2 |
| gradient reversal (on top) | ≈ 12.8 |
| total at `t=0.2, r_frac=0.05` | ≈ 19.0 |

The paper's framing attributes the effect to gradient reversal; a third of it
comes from the cheaper, label-preserving branch.

### Noise floor

Two independent estimates, both ≈ 1–1.5 attack points:

- **Same defence, different clone RNG**: section 3 reports 0.5210, this sweep
  reports 0.5330 for the *same* setting with **identical** `η = 3500` and
  `reversed = 2082`. The defence itself is deterministic; only clone
  initialisation/schedule varies.
- **Three seeds of the no-reversal regime**: 0.6485 / 0.6535 / 0.6600,
  sd = 0.006.

So read differences below ~1.5 points as noise. The 6.2-point perturbation
effect is ~5× the floor; the 19-point total is ~13× it.

### Latency: reversal is a median cost, not just a tail cost

Benign p50 is 1.16–1.18 ms whenever reversal is rare or absent, and **9.61 ms**
at `t = 0.05`, where 73% of benign queries are reversed and 84% get some
non-clean response. Once a user is flagged, gradient reverse is not a tail event
for them — it is the typical response. (This corrects the "only shows up in the
tail" reading in section 1, which described the attacker's mix, where 44% of
queries were still clean.)

---

## 5. Open questions this exposed

- **The overlap rule is a real but expensive free channel.** Closing it costs 29
  points of benign FPR for 3.9 attack points. The next experiment should be a
  *clustering* attacker (deliberately packing queries within `r` in 2-D space)
  to measure the upper bound on what that channel is worth, rather than relying
  on whatever clustering CIFAR happens to produce.
- **η is not reported by the paper, and our definition is broader than
  Theorem 2's.** We count every honestly answered query for a class, including
  Cond. D overlaps that add no coverage; the theorem's η is about honestly
  answered *sensitive* queries. η = 3500 here is therefore an upper bound, and
  the gap to the theorem's ~185 (ε=0.1, δ=0.05) is partly definitional. Worth
  making precise before quoting either number.
- **`r` is a gain, so the paper's `r = 0.005` does not transfer.** `CQS` adds
  `(r²/dbar²)·sqs²` per new query, so reaching `t` needs roughly `1/r²` queries
  and the knee sits wherever `r` first becomes large enough to cross within the
  budget (section 4). The open question is not "what is the best `r`" but "how
  should `r` be set from the mapping network's scale", since every retrained
  mapping moves `dbar` and therefore moves the effective threshold.
- **Feature perturbation is worth more than the paper's framing implies.** It
  preserves each query's argmax but corrupts the *confidence vector*, and the
  Knockoff clone trains on a KL objective over exactly that vector — measured at
  ≈ 6.2 of the ~19 attack points removed (section 4). An attacker trained with
  hard labels instead would see a much smaller effect. Any evaluation that
  reports only label agreement will understate this branch.
- **Only 7 of 10 classes were flagged in 8000 queries.** The three that never
  crossed are the ones the clone learned for free. Reporting *per-class* attack
  accuracy would show whether QUEEN's protection is uniform or concentrated.

