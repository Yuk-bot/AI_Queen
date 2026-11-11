# QUEEN reimplementation — results log

All numbers below come from the `cpu` profile (SmallConvNet, 20 epochs, 3 shadow
models) unless stated otherwise. The `full` profile (ResNet-18, 200 epochs,
10 shadows) is the setting for final numbers and has not been run yet.

Reproduce any command with `$env:QUEEN_PROFILE='cpu'` set first.

## Headlines

| finding | number | section |
|---|---|---|
| cost to benign users | FPR 0.408 at 3000 queries; 0.39 at 1000 and 0.62 at 10 000 (see section 10.4) | 1, 10.4 |
| naive Knockoff attack | 0.7165 undefended → 0.5210 defended (3-seed: 0.709 → 0.522) | 3, 9.2 |
| tuning window | `r_frac` 0.02 disables the defence; 0.10 costs benign users 33 utility points | 4 |
| protection is per class | 7 of 10 classes flagged; the 3 unflagged still lose 8.3 points | 5 |
| overlap loophole | a white-box attacker gets **100% honest** answers and clone accuracy **0.642** — 90% of undefended — without ever tripping `t` | 6, 7 |
| `r` cannot fix it | over `r_frac` 0.02→0.10 the honest attacker moves 0.646→0.621; the naive one moves 0.654→0.345 | 7 |
| at equal coverage the defence is inert | same 4400 distinct: undefended 0.6465 vs QUEEN 0.6420 (0.45 points); the whole effect is the 8000→4400 cap, worth 7 points | 7 |
| closing the loophole | attacker −10.2 points, benign users +29 FPR points | 2, 6 |
| attacker learns `t` by probing | recovered 0.0501 / 0.0999 / 0.2002 in 207–823 queries; `t=0.4` unreachable | 9.1 |
| η does not bound leakage | naive 4000: η≈2238, 0.5705; naive 8000: η≈3500, 0.5215 | 9.2 |
| pBayes is *weaker* here | 0.603 undefended vs naive 0.636; 0.568 vs 0.571 defended | 9.3 |
| splitting defeats per-identity CQS | 4 accounts: 100% honest, 0.657 = undefended; pooled CQS restores 0.480 | 9.4 |
| OOD aux makes the defence inert | CIFAR-100 aux: −2.1 points vs −5.1 in-distribution | 9.5 |
| benign cost is set by query length | 100/class: FPR 0.39, **no** accuracy loss; 1000/class: FPR 0.62, **−27.7** accuracy | 10.4 |
| batching does not amortise | 1.00× speed-up; batch 32 is 0.90× per query | 10.2 |
| a one-line bottleneck matches QUEEN | label-only undefended 0.571 vs QUEEN defended soft labels 0.571 at 4k | 10.6 |
| reversal dominates latency | 9.31 ms/query vs 1.07 clean; the 30-step optimizer is 5.1 ms | 10.3 |

Read section 2 before quoting its "3.9 attack points": that figure was the effect
on the *naive* attacker. Section 6 shows the channel is worth much more to an
attacker who targets it deliberately.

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

Section 10 repeats this at the E5 plan's shorter 1000-query profiles, at the full
10 000-image split, and prices the same knob at a fixed attacker detection rate.
The length matters more than anything else here: at 100/class the defence costs
no accuracy at all, at 1000/class it costs 27.7 points.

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
roughly double the confidence drift, for zero accuracy benefit**.

**Answered in section 6.** It buys a great deal: against an attacker who packs
queries inside `r` on purpose, the strict setting costs that attacker 10.2
accuracy points and pushes it below the naive baseline. Against the *naive*
attacker it was worth only 3.9 points, which is why the concern looks minor on
this page. So the paper's choice is defensible on benign cost, not on security —
the channel is real, and section 6 is where its size is measured.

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

- `r` sweep: `t = 0.2` fixed, `r_frac ∈ {0.001, 0.005, 0.01, 0.02, 0.05, 0.10}`
- `t` sweep: `r_frac = 0.05` fixed, `t ∈ {0.05, 0.10, 0.20, 0.30, 0.40, 0.50}`

11 unique points. Every point measures **both sides**: 3000 balanced benign
queries and a full 8000-query Knockoff run, same 25-epoch clone and eval split
as section 3.

```powershell
python evals/sweep_tr.py --budget 8000 --epochs 25      # 17.5 min for the original 7
python evals/sweep_tr.py --append                       # adds only missing (t, r) points
python evals/plot_sweep.py --baseline 0.7165            # -> logs/sweep_tr.png
```

| t | r_frac | r | benign FPR | benign util | drift | 1st crossing | attack acc | fidelity | η | reversed | classes | 1st rev |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.20 | 0.001 | 0.0014 | 0.393 | 0.857 | 0.271 | — | 0.6485 | 0.759 | 4752 | 0 | 0 | — |
| 0.20 | 0.005 | 0.0068 | 0.393 | 0.857 | 0.271 | — | 0.6535 | 0.765 | 4752 | 0 | 0 | — |
| 0.20 | 0.01 | 0.0137 | 0.393 | 0.857 | 0.271 | — | 0.6485 | 0.759 | 4752 | 0 | 0 | — |
| 0.20 | 0.02 | 0.0274 | 0.393 | 0.857 | 0.271 | — | 0.6535 | 0.765 | 4752 | 0 | 0 | — |
| **0.20** | **0.05** | **0.0685** | **0.408** | **0.840** | **0.303** | **2456** | **0.5330** | **0.624** | **3500** | **2082** | **7** | **2072** |
| 0.20 | 0.10 | 0.1370 | 0.679 | 0.505 | 0.879 | 516 | 0.3445 | 0.403 | 1170 | 6018 | 10 | 547 |
| 0.05 | 0.05 | 0.0685 | 0.842 | 0.289 | 1.237 | 266 | 0.2595 | 0.304 | 479 | 7191 | 10 | 163 |
| 0.10 | 0.05 | 0.0685 | 0.595 | 0.613 | 0.690 | 516 | 0.3580 | 0.419 | 1296 | 5832 | 10 | 635 |
| 0.30 | 0.05 | 0.0685 | 0.393 | 0.857 | 0.271 | — | 0.6275 | 0.735 | 4618 | 217 | 1 | — |
| 0.40 | 0.05 | 0.0685 | 0.393 | 0.857 | 0.271 | — | 0.6600 | 0.773 | 4752 | 0 | 0 | — |
| 0.50 | 0.05 | 0.0685 | 0.393 | 0.857 | 0.271 | — | 0.6465 | 0.757 | 4752 | 0 | 0 | — |

Undefended reference: `attack_acc = 0.7165`, `fidelity = 0.839`.

**The four low-`r` rows are not merely similar, they are identical** (0.6485 /
0.6535, drift 0.271, FPR 0.393, η 4752, zero reversals). Below the crossing
radius the defence takes only the perturbation branch, and that branch does not
depend on `r`; the clone therefore sees byte-identical answers at `r_frac` 0.001,
0.005, 0.01 and 0.02. `r` is inert until it is large enough to cross `t`, which is
a sharper statement than "the defence never fires". The tiny 0.6485/0.6535 split
inside those four rows is clone-training seed noise, not an `r` effect.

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

### `t` rises, then saturates

At `r_frac = 0.05`:

| t | attack acc | benign util | benign FPR | reversed |
|---|---|---|---|---|
| 0.05 | 0.2595 | 0.289 | 0.842 | 7191 / 8000 |
| 0.10 | 0.3580 | 0.613 | 0.595 | 5832 |
| **0.20** | **0.5330** | **0.840** | **0.408** | 2082 |
| 0.30 | 0.6275 | 0.857 | 0.393 | 217 |
| 0.40 | 0.6600 | 0.857 | 0.393 | 0 |
| 0.50 | 0.6465 | 0.857 | 0.393 | 0 |

Accuracy rises with `t` and then flattens at the perturbation-only floor. The
flattening is structural, not noise: at `r_frac = 0.05` this 4752-image pool can
only reach CQS ≈ 0.33 (the probe in section 9 brackets 0.208 / 0.279 / 0.332 and
is censored at `t = 0.4`), so `t ≥ 0.4` is a threshold the traffic cannot cross.
`0.40` and `0.50` differ by 1.35 points, inside the ±1.5-point clone noise; both
are `reversed = 0` and identical in every benign column.

The exchange rates invert around the paper's value:

- **0.20 → 0.30**: the attacker gains 9.5 points, the benign user gains 1.7
  utility points and 1.5 FPR points. Reversal nearly stops (2082 → 217). This is
  the cheapest attack-side gain in the table and it makes 0.2 look
  conservative.
- **0.20 → 0.40**: the attacker gains 12.7 points for the same 1.7 utility
  gain, but reversal is already at zero by 0.30. The extra 3.2 points are noise.
- **0.20 → 0.10**: the attacker loses 17.5 points, the benign user loses 22.7
  utility points and 18.7 FPR points. Expensive on both sides.

So `t = 0.2` marks where the slope changes, which retroactively justifies the
paper's choice — but only locally, and only for this query budget.

### Feature perturbation carries a third of the effect

The never-crossed rows are four independent `(t, r)` points in the *same*
regime (`reversed = 0`, pure Cond. A perturbation): 0.6485, 0.6535, 0.6600,
0.6465 → **0.652 ± 0.005**. Against the undefended 0.7165 that is **−6.4 points
from feature perturbation alone**, with benign utility untouched (0.857,
identical to undefended) and FPR 0.393.

Total defence effect is 0.7165 → 0.527 (−19.0). So:

| component | attack points removed |
|---|---|
| feature perturbation (Cond. A) | ≈ 6.4 |
| gradient reversal (on top) | ≈ 12.6 |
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

## 5. Per-class: protection is very uneven

Aggregate numbers hide that QUEEN flagged only 7 of 10 classes. This evaluates
the saved clones on the same 2000 held-out images (`python evals/per_class.py`,
no retraining) and crosses it with the per-class reversal counts from the audit
log.

| class | n | victim | clone (none) | clone (QUEEN) | drop | reversed |
|---|---|---|---|---|---|---|
| 0 | 194 | 0.892 | 0.784 | 0.557 | −0.227 | 225 |
| 1 | 203 | 0.911 | 0.803 | 0.729 | −0.074 | **0** |
| 2 | 187 | 0.759 | 0.583 | 0.492 | −0.091 | **0** |
| 3 | 199 | 0.729 | 0.588 | 0.442 | −0.146 | 175 |
| 4 | 184 | 0.875 | 0.685 | 0.630 | −0.055 | 93 |
| 5 | 189 | 0.751 | 0.603 | 0.349 | −0.254 | 364 |
| 6 | 211 | 0.900 | 0.782 | 0.199 | **−0.583** | **603** |
| 7 | 200 | 0.880 | 0.710 | 0.445 | −0.265 | 406 |
| 8 | 224 | 0.902 | 0.804 | 0.719 | −0.085 | **0** |
| 9 | 209 | 0.919 | 0.789 | 0.632 | −0.157 | 216 |

| group | classes | mean accuracy (none → QUEEN) | mean drop | mean fidelity |
|---|---|---|---|---|
| never reversed | 1, 2, 8 | 0.730 → 0.647 | **−0.083** | 0.847 → 0.749 |
| reversed | 0, 3, 4, 5, 6, 7, 9 | 0.706 → 0.465 | **−0.241** | 0.829 → 0.547 |

**Pearson r = 0.93** between reversal count and accuracy loss.

Three things follow.

1. **The defence is a class-wise switch, so protection is bimodal.** Three
   classes were never touched by gradient reverse and kept 72–80% clone
   accuracy; the seven that were flagged lost a quarter on average, and class 6
   collapsed to 0.199. A single "attack accuracy" number is an average over two
   different regimes.
2. **The never-reversed classes still lose 8.3 points**, and that is *not*
   reversal — it is Cond. A feature perturbation, which applies to every class
   regardless. This is the per-class confirmation of the ≈ 6.2-point
   perturbation floor measured in section 4. The two independent estimates
   agree, and 8.3 points of fidelity loss (0.847 → 0.749) is a real but modest
   defence on its own.
3. **The surviving clone accuracy is concentrated in the unflagged classes.**
   That is the attacker's cheapest path: whatever is not covered by 8000 queries
   is stolen essentially for free. It also means the aggregate 0.521 understates
   what happens to a class the attacker cares about — pick a class that never
   crossed and the defence costs you only 8 points.

Note the strict-overlap variant is not uniformly better per class: class 1 goes
*up* (0.729 → 0.764) while class 8 goes down (0.719 → 0.652). With this sample
size (~200 images per class, so ±0.03 on each cell) those moves are near noise —
do not read them as class-specific effects.

---

## 6. The overlap loophole: honest *and* accurate?

Sections 2 and 3 measured the cheap consequence of Cond. D: answering queries
that add no coverage honestly raises benign FPR by 29 points for 3.9 attack
points. This section asks the expensive question — whether an attacker can be
*deliberately* redundant, harvest clean labels, and still steal the model.

All runs use the same victim, the same 8000-query CIFAR-10 test pool, the same
25-epoch clone recipe and the same 2000-image held-out split as section 3, so
only the *choice of which images to query* changes. `t = 0.2`,
`r = 0.05 · mean(dbar) = 0.0685`.

| strategy | honest | distinct | acc | fidelity | reversed | max CQS |
|---|---|---|---|---|---|---|
| random queries (section 3) | 0.438 | 8000 | 0.5210 | 0.610 | 2082 | — |
| `cluster` k=64 | 0.450 | 8000 | 0.5280 | 0.618 | 1957 | 0.330 |
| `pack` spill (`--pad new`) | 0.605 | 4752 | 0.5255 | 0.615 | 3161 | 0.349 |
| `replay` 800 images | 0.631 | 800 | 0.4555 | 0.533 | 0 | 0.112 |
| **`pack` 100% honest** | **1.000** | **2251** | **0.5905** | **0.692** | **0** | **0.130** |
| `pack` 100% honest, overlap→perturb | 0.070 | 2251 | 0.4890 | 0.573 | 0 | 0.130 |
| — undefended, 8000 queries | — | 8000 | 0.7165 | 0.839 | — | — |
| — **undefended, same 2251 images** | — | 2251 | 0.5775 | 0.676 | — | — |

The three strategies:

- `replay` resends a small pool of images. Maximum honesty, minimum information.
- `cluster` k-means the pool in *pixel* space and queries cluster by cluster,
  so consecutive images are near-duplicates to a human but not necessarily in
  2-D. This is the realistic attacker: it needs no knowledge of the defence.
- `pack` is an explicit white-box upper bound. It uses the defence's own 2-D map
  to place anchors at least `2r` apart, then fills each anchor's `r`-circle.

```powershell
# all defaults: --budget 8000 --epochs 25 --r-frac 0.05, ~15 min each
python attack/clustered.py --strategy pack  --anchors 60 --pad dup
python attack/clustered.py --strategy pack  --anchors 60 --pad dup --overlap-action perturb
python attack/clustered.py --strategy pack  --anchors 60 --pad new
python attack/clustered.py --strategy replay --distinct 800
python attack/clustered.py --strategy cluster --clusters 64
python attack/clustered.py --strategy repeat --defense none --distinct 2251
python evals/collect_loophole.py                       # -> logs/loophole.csv
python evals/plot_loophole.py --undefended 0.7165 --control-acc 0.5775 `
    --random-honest 0.4375 --random-acc 0.521          # -> logs/loophole.png
```

`collect_loophole.py` rebuilds the table from the saved clones, the audit logs
and each run's `logs/attack_<tag>.json` sidecar, and re-scores every clone on the
held-out split rather than trusting a printed number. It reproduces section 3's
baselines exactly (`none` 0.7165, `queen` 0.5210), which is the check that it is
reading the right artifacts.

![loophole](logs/loophole.png)

### The one implementation detail that decides everything

Coverage is tracked **per predicted class** (`session.recorded[cls]`), so a
query is only a free overlap if it sits within `r` of an earlier query *the
victim labelled the same way*. The first version of `pack` filled circles with
any nearby image; roughly 1000 members were labelled as some other class, so
they opened genuine new coverage and charged CQS. It produced 3161 reversals and
answers that were only 60% honest, which looked like the loophole failing.

With the class filter in place the same idea gives **zero reversals and 100%
honest answers**, and `max CQS` never exceeds 0.130 against a threshold of 0.2.
The exploit lives or dies on this detail, which is worth knowing because it is
invisible from the paper's prose: Cond. D is stated per class, so the channel is
per class too.

That also fixes the honest capacity. `pack` reaches **2251 distinct images**
(557 anchors plus 1694 free same-class neighbours), then spends the remaining
5749 queries repeating them. An exact repeat is at distance 0, so it is always
an overlap, always honest, and adds nothing. The budget is therefore not the
constraint — the number of distinct images that can be answered honestly is.
That number scales with how densely the attacker's auxiliary pool covers the
in-region 2-D area, so 2251 is a property of a 4752-image in-region pool, not a
constant of the defence.

### Reading the table

1. **The loophole pays.** The 100%-honest attacker scores 0.5905, beating the
   naive 8000-query attacker's 0.5210 by 7.0 points *while being answered
   honestly 100% of the time instead of 44%*. It dominates on both axes, which
   is the worst case for the defence: it is not a trade-off, it is a better
   attack.
2. **The defence's remaining value is a cap on distinct coverage, not on label
   quality.** Comparing `pack` (0.5905) with the undefended run on the *same
   2251 images* (0.5775) leaves +1.3 points — at the noise floor, and in the
   attacker's favour. So the labels the attacker received were as useful as
   clean ones. Every one of the 12.6 points between 0.7165 and 0.5905 comes from
   the attacker touching 2251 unique images instead of 8000, not from QUEEN
   corrupting anything.
3. **Pixel clustering is worthless here.** `cluster` lands on 0.5280 / 45.0%
   honest, indistinguishable from random querying (0.5210 / 43.8%). Redundancy
   in input space does not transfer to redundancy in the mapping's 2-D space, so
   an attacker who cannot see the map gets nothing. Exploiting Cond. D is a
   **white-box** attack; the mapping network is server-side in any real
   deployment. The realistic and the worst-case attacker are far apart, and only
   the second one is alarming.
4. **Honest is not the same as useful.** `replay` is 63% honest but only 0.4555,
   because its 800 distinct images carry little information. This is the control
   that stops the loophole being read as "just send repeats". It is the *packing*
   of many distinct images into few 2-D neighbourhoods that makes honesty
   compatible with accuracy.
5. **Closing the channel does work, and this is its price.** With
   `--overlap-action perturb`, honesty collapses to 7.0% — exactly the 557
   anchors, which are the only genuinely new-coverage queries — and accuracy
   falls to 0.4890: **10.2 points below the 100%-honest attacker and 3.2 points
   below the naive baseline**. So the strict variant would have stopped this
   attack. It also costs benign users 29 points of FPR (section 2). That trade
   is the real design decision the paper does not acknowledge.

### Caveats

- One seed per run; section 3 measured 1–1.5 points of clone noise and 0.6
  points of seed variance on no-reversal settings. The 7.0-point gap in point 1
  is well outside that; the +1.3 in point 2 is not.
- `r_frac` was fixed at 0.05 here; section 7 sweeps it, and the honest-attack
  ceiling barely moves.
- `pack` stops after a fixed number of anchors per class, which caps it
  arbitrarily at CQS 0.130 against `t = 0.2`. Section 7's `greedy` attacker
  spends the whole budget instead and reaches 4400 distinct / 0.642 at the same
  `r`. So the numbers above are a *lower bound* on the loophole, not its
  ceiling.
- `pack` needs the mapping network, the class centres *and* `r`. It is a
  ceiling, not a threat model.

---

## 7. Does `r` close the loophole? No.

Section 6 measured the honest attacker at one value of `r`, and with a fixed
anchor count that turned out to be self-limiting: it stopped at CQS 0.130 against
a threshold of 0.2. `--strategy greedy` removes that limit by replicating the
defender's own bookkeeping (`CQS += (r^2/dbar^2)·sqs^2` for in-region,
non-overlapping queries, per predicted class) and adding anchors until the next
one would cross `0.95t`. Anchors sit >= `1.01r` apart, so each is genuine new
coverage; circles are filled with same-class neighbours (free); leftovers are
exact repeats (free, uninformative).

`r` is worth testing because it pulls in two opposite directions: smaller `r`
means each new query costs less CQS (harder to cross `t`), but also that each
anchor's circle covers less area (more anchors needed for the same coverage).
The sweep:

| r_frac | r | greedy acc | distinct | max CQS | naive acc | benign FPR | benign util |
|---|---|---|---|---|---|---|---|
| 0.02 | 0.0274 | 0.646 | 4735 | 0.136 | 0.6535 | 0.393 | 0.857 |
| **0.05** | **0.0685** | **0.642** | **4400** | **0.190** | **0.5330** | **0.408** | **0.840** |
| 0.10 | 0.1370 | 0.621 | 3844 | 0.190 | 0.3445 | 0.679 | 0.505 |

Every greedy run: **100% honest, zero reversals**. Undefended reference 0.7165;
benign columns are from section 4 at the same `r_frac`. Nothing in the sweep
reverses a single query, so the "attack" column and the "defence" column are
never in conflict.

![loophole vs r](logs/loophole_r.png)

```powershell
python attack/clustered.py --strategy greedy --budget 8000 --epochs 25 --r-frac 0.02
python attack/clustered.py --strategy greedy --budget 8000 --epochs 25 --r-frac 0.05
python attack/clustered.py --strategy greedy --budget 8000 --epochs 25 --r-frac 0.10
python evals/plot_loophole_r.py --undefended 0.7165      # -> logs/loophole_r.png
```

### What it shows

1. **`r` protects only against attackers who do not exploit Cond. D.** Across a
   5x change in `r`, the honest attacker moves 0.646 → 0.621 (2.5 points). The
   naive attacker moves 0.6535 → 0.3445 (30.9 points). The knob is doing
   something real, and the loophole-aware attacker is almost immune to it.
2. **The setting where the defence looks best is the one where benign users are
   destroyed.** At `r_frac 0.10` the naive attack is down to 0.3445 — by far the
   best defence result in this document — while benign users pay FPR 0.679 and
   keep 0.505 utility. At that setting the honest attacker still gets 0.621, a
   27.7-point gap over the naive attacker.
3. **At small `r` the two attackers converge, because the defence is inert for
   everyone.** `r_frac 0.02` gives naive 0.6535 vs honest 0.646: the honest
   attacker is marginally *worse*, since it restricts itself to in-region images
   while the naive attacker also spends its queries on out-of-region ones (whose
   labels get perturbed but whose images still inform the clone). So the
   loophole is not uniformly the best attack; it is the best attack exactly where
   the defence actually bites.
4. **Capacity is nearly flat too: 4735 → 4400 → 3844.** This follows from the
   mechanism. Anchors affordable scale as `1/r²` (cost per anchor is `∝ r²`),
   while free members per anchor scale as `r²` (circle area), so the member term
   is roughly `r`-independent; only the anchor term falls. The member term is
   also capped by the pool, which is why the total drifts down gently rather than
   collapsing.
5. **This corrects section 6.** `pack`'s 2251 distinct was my anchor cap, not the
   defence's limit. At the same `r_frac 0.05`, greedy reaches 4400 distinct and
   0.642 instead of 0.5905. The qualitative conclusion is unchanged and stronger:
   at the paper's operating point the honest attacker recovers ~90% of
   undefended accuracy (0.642 / 0.7165) while being answered honestly every time.

### The control that settles it

Accuracy could be lost to the defence in two different ways: the labels could be
degraded, or the attacker could simply get fewer distinct images. A control
separates them — the same 4400 distinct images, undefended:

```powershell
python attack/clustered.py --strategy repeat --defense none --budget 8000 --epochs 25 --distinct 4400
```

| condition | distinct images | clone accuracy |
|---|---|---|
| no defence, 8000 distinct | 8000 | 0.7165 |
| no defence, 4400 distinct (control) | 4400 | **0.6465** |
| QUEEN `r_frac 0.05`, 100% honest | 4400 | **0.6420** |

At equal coverage, QUEEN costs the loophole-aware attacker **0.45 points** —
nothing, well inside the ~1–1.5 points of clone noise. The undefended curve
prices the 8000 → 4400 cap at **7 points** (0.7165 → 0.6465). So the defence's
entire effect against this attacker is that cap: it is rationing *how many*
distinct images the attacker may see, not corrupting *what* those images say.
Every answer the attacker did receive was clean.

That is the honest reading of the whole experiment. Against an attacker who
knows the mechanism, QUEEN's protection is bandwidth, not corruption, and
bandwidth has a price the attacker can pay with a larger auxiliary set.

### The simulation is trustworthy

The attacker's estimated CQS equalled the defender's measured `max_cqs` in every
run (0.1357 vs 0.1357; 0.1900 vs 0.19; 0.1900 vs 0.19). That is not automatic —
an attacker model that mishandled per-class overlap would drift below the real
value and quietly overstate its capacity — so the two independent implementations
agreeing is the check that the planning step is sound.

### Caveats

- `0.95t` is a safety margin chosen by the attacker. With `--margin 0.99` the
  capacity would rise slightly; the qualitative result would not.
- Distinct capacity is capped by this 4752-image in-region pool. A larger
  auxiliary set raises the ceiling (point 4), so 4400 is a property of the pool,
  not a constant of QUEEN.
- Single seed per point; ~1–1.5 points of clone noise. The 27.7-point gap in
  point 2 and the 30.9-point naive collapse are far outside that.

---

## 8. Open questions this exposed

- **The overlap rule is a real free channel, and its size is set by capacity.**
  Section 6 shows a white-box attacker reaching 0.5905 at 100% honesty while
  never crossing the threshold, because only 557 of its 8000 queries were
  genuine new coverage. The open question is how that honest capacity scales —
  with a larger auxiliary pool, and with `r`. If capacity grows faster than
  accuracy does, the loophole gets *worse* for a well-resourced attacker, and no
  `t` fixes it because `t` is never reached. The other half of the question is
  whether a black-box attacker can estimate the 2-D map by probing (the
  `cluster` result says pixel-space clustering is not enough on its own).
  Section 9 answers the threshold half of that: a sentinel-interleaved probe
  recovers `t` to ±0.001 without being told it. The map itself is still assumed.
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
  ≈ 6.4 of the ~19 attack points removed (section 4). An attacker trained with
  hard labels instead would see a much smaller effect. Any evaluation that
  reports only label agreement will understate this branch.
- **Only 7 of 10 classes were flagged in 8000 queries.** The three that never
  crossed are the ones the clone learned for free. Reporting *per-class* attack
  accuracy would show whether QUEEN's protection is uniform or concentrated.

---

## 9. E1 — adaptive attacker: probing, η, pBayes, identity splitting

Three questions the paper leaves open, answered on the same CPU victim: can the
attacker learn `t`; does η actually bound leakage; and does splitting the same
traffic over accounts defeat a per-identity threshold?

### 9.1 The attacker can recover `t` by probing

`evals/probe_t.py`. The attacker gets the 2-D map (the same white-box assumption
`greedy` already makes) but **not** `t`. The probe sends an in-region sentinel
twice, then alternates one new-coverage image with another sentinel send. Under
Cond. D the sentinel is an overlap, so while the class is below `t` its answer is
byte-identical; the first time it changes, the class has just crossed. The
attacker's own CQS bookkeeping brackets the crossing.

| true t | classes detected | mean estimate | max abs error | queries used |
|---|---|---|---|---|
| 0.05 | 3/3 | 0.0501 | 0.0005 | 207 |
| 0.10 | 3/3 | 0.0999 | 0.0004 | 407 |
| 0.20 | 3/3 | 0.2002 | 0.0012 | 823 |
| 0.40 | 0/3 (censored) | — | — | 1013 |

At `t = 0.4` the probe is censored with brackets 0.208 / 0.279 / 0.332: the
4752-image in-region pool cannot reach the threshold. That is not a probe
failure; it means `t = 0.4` is unobservable *and* operationally irrelevant for
this pool. Section 4's sweep agrees — zero reversals at `t = 0.4`.

The exactness is not a coincidence: the attacker's simulation uses the same
`CQS += (r²/dbar²)·sqs²` rule as the defender. An attacker with a slightly wrong
`dbar` would still bracket `t` from the flip index (`flip_after_new_queries`),
just with a biased numeric estimate.

Limitation: turning the flip into a CQS value needs the map. A pure black-box
attacker learns *how many* new queries trip the alarm, which is enough to stay
under `t` without knowing its value.

Composing probe → greedy: handed `t = 0.2002` from the probe, `greedy` reaches
0.6485 at 100% honesty, versus 0.6455 with the true `t = 0.2`. The composition
costs nothing measurable.

### 9.2 η does not order strategies

`evals/plot_eta.py` → `logs/eta.png`, at `t = 0.2`, `r_frac = 0.05`:

| strategy | queries | η | attack acc |
|---|---|---|---|
| greedy (white-box capacity) | 8000 | 8000 | 0.6473 (0.6455 / 0.6585 / 0.6380) |
| pack (white-box) | 8000 | 8000 | 0.5905 |
| naive | 8000 | 3439–3595 | 0.5215 (0.5180 / 0.5215 / 0.5250) |
| naive | 4000 | 2203–2261 | 0.5705 (0.5590 / 0.5760 / 0.5765) |
| naive, `r_frac = 0.02` | 8000 | 4752 | 0.6535 |

Two things break the η story:

1. At η = 8000, pack gets 0.5905 and greedy 0.6473 — a 5.7-point spread at the
   same number of honest answers. The theorem bounds a count, not a value.
2. Buying more queries past the alarm **raises η and lowers accuracy**: naive at
   4000 has η ≈ 2238 and 0.5705; the same attacker at 8000 has η ≈ 3500 and
   0.5215. 56% more honest answers, 4.9 fewer accuracy points. The extra answers
   arrive bundled with 2000+ gradient-reversed labels, which act as directed
   label noise for the clone. η counts the honest ones and is blind to the
   poison next to them.

Caveat: the 4000/8000 comparison also changes the number of training samples
(4000 vs 8000), so it is not a pure η manipulation. The direction is still the
opposite of "more honest data helps the attacker", and the 8000 run has strictly
more samples.

### 9.3 pBayes is not the strong baseline here

`--strategy pbayes` orders the pool by the victim's predictive entropy and
queries the most uncertain first. In the extraction literature that is the strong
label-recovery selector. At budget 4000 (3 seeds):

| selector | undefended | defended | η (defended) | honest share |
|---|---|---|---|---|
| naive | **0.6358 ± 0.0065** | **0.5705 ± 0.0081** | ≈ 2238 | 0.560 |
| pBayes | 0.6030 ± 0.0027 | 0.5683 ± 0.0096 | 2088 | 0.522 |

pBayes loses 3.3 points *undefended* and ties naive defended. The victim's
highest-entropy inputs are ambiguous by construction, so each label teaches the
clone less; they are also over-represented among out-of-region queries — exactly
the ones QUEEN perturbs. pBayes spends 52.2% of its budget on honest answers
versus 56.0% for naive, and the extra uncertainty does not buy enough.

This is a useful negative result: "strong recovery baseline" is
defence-dependent. Entropy selection is strong when the defence only hides hard
labels; it is not strong against a defence whose cost is paid on the same
high-entropy inputs. (η is identical across pBayes seeds because the entropy
order is deterministic; only clone training varies.)

### 9.4 Identity splitting

`repeat --distinct 4752`, budget 8000, same images in every arm. `--clients N`
spreads the stream over N sessions; `--global-cqs` pools the defender's CQS
across them; `--no-data-aggregate` trains one clone per session.

| arm | clone acc | η | honest | max CQS per client |
|---|---|---|---|---|
| undefended, 1 account | 0.657 | — | — | — |
| 1 account | 0.480 | 4474 | 55.9% | 0.3356 |
| 4 accounts | **0.657** | 8000 | **100%** | 0.177 / 0.195 / 0.161 / 0.159 |
| 4 accounts + pooled CQS | **0.480** | 4474 | 55.9% | 0.3356 |
| 4 accounts, no data pooling | 0.503 | 8000 | 100% | 0.177 / 0.195 / 0.161 / 0.159 |

Two exact recoveries:

- Splitting recovers the **entire** undefended clone (0.657 vs 0.657). Every
  client lands just under `t` — the highest is 0.195 against 0.2 — so no client
  is ever flagged and every answer is clean.
- Pooling CQS across accounts recovers the **entire** single-account defence
  (0.480 vs 0.480). The mechanism is unchanged; only the accounting unit is.

Refusing to pool the stolen labels keeps most of the gain: four independent
2000-query clones score 0.516 / 0.504 / 0.522 / 0.471, mean 0.503. Against the
single-account 0.480 that is 2.3 points of defence left — 13% of the 17.7-point
gap. Per-identity CQS is not a defence against a Sybil attacker even if the
attacker cannot combine the query sets.

Caveats: one seed per arm; the same 4752 distinct images with 3248 repeats, so
these numbers are not comparable to the naive 8000-run table (different image
stream). The comparison that matters is *within* the table.

### 9.5 Out-of-distribution auxiliary data

`--aux cifar100`, budget 4000, seed 0. The CIFAR-100 pool is 39.8% in-region
versus 59.4% for CIFAR-10:

| aux | selector | undefended | defended | Δ |
|---|---|---|---|---|
| CIFAR-10 test | naive | 0.6270 | 0.5765 | −5.1 |
| CIFAR-10 test | pBayes | 0.6065 | 0.5685 | −3.8 |
| CIFAR-100 train | naive | 0.5300 | 0.5092 | −2.1 |
| CIFAR-100 train | pBayes | 0.5272 | 0.5091 | −1.8 |

OOD auxiliary data makes the clone worse in absolute terms and makes the defence
almost inert (−2 points versus −5 with in-distribution aux). The audit shows the
mechanism: only 184 of 4000 queries were reversed, and the clone gets most of its
weak signal from perturbed features. A defence that fires only on in-region
queries inherits the attacker's choice of auxiliary distribution.

### 9.6 Missing from this section

- **ResNet-18 victim.** `full` is not runnable on this CPU budget; every number
  is SmallConvNet (85.30%).
- **TinyImageNet-200 aux.** Not wired into `get_data`; needs a loader and a
  ~250 MB download.
- **ModelGuard / PRADA.** No faithful implementation in the repo. Implementing
  them from memory would risk misrepresenting both, so they are absent rather
  than approximated.
- **Per-seed intervals.** 3 seeds for the headline arms, 1 for splitting and
  OOD.

---

## 10. E5 — what the operating point costs benign users

Section 1 measured one query length (3000). The E5 plan asks for narrower
evidence: three named benign profiles at ~1000 queries, latency at batch 1 and
32, clean-accuracy loss, a price at a *fixed attacker detection rate*, the cost
of the perturbation loop itself, and output-bottleneck baselines.

Everything below is `t = 0.2`, `r_frac = 0.05`. That is not the paper's
`r = 0.005`: on this victim that radius is below the crossing radius and the
defence never fires (section 4). `r_frac = 0.05` is the smallest radius that
reaches `t` on this pool, so it is the only setting at which comparing defences
is meaningful. Quote these costs as "the price at the smallest working radius".

```powershell
python evals/benign_streams.py --stream all --per-class 100 --n 1000 --r-frac 0.05 --tag _spec
python evals/benign_streams.py --stream all --per-class 100 --n 1000 --r-frac 0.05 --tag _b32 --batch 32
python evals/benign_streams.py --stream balanced --per-class 1000 --n 10000 --r-frac 0.05 --tag _full
python evals/time_perturb.py --n 128
python evals/collect_benign.py          # -> logs/benign_summary.csv
python evals/fpr_at_tpr.py --budget 8000
```

### 10.1 The three benign profiles, 1000 queries each

| stream | FPR | honest | perturb | reverse | utility | utility (no defence) | drift | max CQS | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| balanced (100/class) | 0.388 | 612 | 388 | 0 | 0.850 | 0.850 | 0.259 | 0.132 | 1.13 | 1.90 | 2.31 |
| random | 0.402 | 598 | 402 | 0 | 0.841 | 0.841 | 0.268 | 0.140 | 1.09 | 1.81 | 1.92 |
| active (uncertainty) | 0.839 | 161 | 839 | 0 | 0.454 | 0.454 | 0.149 | 0.045 | 1.74 | 1.89 | 2.19 |

At this length **no class comes near `t`** (the highest CQS is 0.14 against 0.2),
so there are zero reversals and the whole FPR is the out-of-region rule
(Cond. A). The consequence is the good version of the result: *the returned
label is unchanged* on every stream (utility equals undefended to three
decimals). A user submitting 100 images per class pays confidence drift, not
accuracy.

The active profile looks much worse than section 1's 3000-query active run
(FPR 0.839 vs 0.628). That is not a contradiction: the uncertainty ranking puts
the most out-of-region images first, so the first 1000 queries are 83.9%
out-of-region while the first 3000 are 62.8%. A short active-learning session is
almost entirely perturbed; a longer one relaxes toward the base rate. Its max
CQS is also the *lowest* of the three (0.045): outlier-ish images land far from
their class centre and contribute little coverage, so an active learner is the
least likely to trip the alarm and the most likely to be perturbed.

### 10.2 Latency: batching buys nothing

Per-query time, same traffic, same decisions. Both columns are measured in the
batch=32 run: the harness records each `process()` call's own latency alongside
the group timing.

| stream | serial mean / p95 | batch-32 mean / p95 | ratio (mean) |
|---|---|---|---|
| balanced | 1.39 / 1.95 | 1.55 / 1.81 | 0.90× |
| random | 1.39 / 1.96 | 1.54 / 1.96 | 0.90× |
| active | 1.68 / 2.06 | 1.84 / 2.10 | 0.91× |

The decisions are identical between the two runs (FPR, utility and drift match
to three decimals), so this isolates timing. Batch 32 is **10% slower per
query**, not faster. The whole of that gap is harness bookkeeping inside the
group window (action counting, audit write) which the serial `latency_ms`
excludes — and the controlled experiment, comparing `process` and
`process_batch` on the same 32 images with nothing else in the window, gives
**1.019 vs 1.018 ms/query, a 1.00× speed-up**.

`process_batch` is a Python loop over `process()`, and CQS and the overlap set
are updated per query, so there is nothing to amortise. A vectorised path is a
design change, not a flag; nothing in the current implementation makes a batch
cheaper than the same queries sent one at a time.

### 10.3 Where the time actually goes

`logs/perturb_cost.json`, 128 images, 50 repeats each (p50 in parentheses):

| component | mean ms | what it is |
|---|---|---|
| victim forward | 0.641 (0.631) | `get_feats` + `feat_to_softmax` |
| measure | 0.194 (0.204) | mapping forward, distance, `sqs` |
| feature perturbation | 0.810 (0.813) | ≤20-step line search on the victim head |
| gradient reverse | 8.103 (8.360) | 3 shadow forwards + 30-step projected ascent |

End to end: `clean` 1.07 ms, `feature_perturb` 1.73 ms, `gradient_reverse`
9.31 ms. So the clean path is the victim itself (0.64) plus bookkeeping; the
perturb branch adds one line search; and reversal is **8.7× clean**.

The projected ascent is the dominant term, not the shadow models:
0 → 0.15 ms, 5 → 1.18, 10 → 2.23, 30 → 5.11, 60 → 10.57. That is ≈0.17 ms per
iteration, so at the default 30 iterations the optimizer is 5.1 ms and the three
shadow forwards are the remaining ~3.0 ms. `reverse_iters` is therefore the knob
that matters (10 iterations would make reversal ≈5.2 ms total), and it is also
the knob that changes how much the answer is corrupted — so its cost/benefit is
not free.

Which branch a benign user meets depends on section 10.4: at 1000 queries it is
never reversal, at 10 000 it is 37% of queries, and then the *mean* latency is
4.33 ms (p50 1.75, p95 9.88).

### 10.4 Clean-accuracy loss is a function of how long you query

| queries | per class | FPR | reversed | utility | utility (no defence) | Δ | classes crossed |
|---|---|---|---|---|---|---|---|
| 1 000 | 100 | 0.388 | 0 | 0.850 | 0.850 | **0.0** | 0 |
| 3 000 | 300 | 0.408 | 65 | 0.840 | 0.857 | **−1.7** | 1 |
| 10 000 | 1 000 | 0.620 | 3 668 | 0.577 | 0.853 | **−27.7** | 8 |

The same distribution, the same parameters, three lengths. At 100/class the
defence is free; at 1000/class — which is just "evaluate on the CIFAR-10 test
split", the most natural workload a model provider has — it costs **27.7
accuracy points**, alters 62% of answers, and flags 8 of 10 classes. The
mechanism is the one the attack defence relies on: per-class CQS accumulates
with distinct in-region queries (max 0.36 here), so a benign user who covers the
input space looks like an extractor. `t` and the benign query budget cannot be
chosen independently, and the paper's evaluation, which reports a per-query
ratio on a short stream, does not expose this.

This is the sharpest usability finding in the report. It is not a bug in this
reimplementation: section 4's `t` sweep shows the same monotone accumulation on
the attacker side, and the benign column moves with it.

### 10.5 The price at a fixed attacker detection rate

"Caught" = the answer was not clean (perturbed or reversed). Benign
false-positive rate interpolated from the 11-point grid (`logs/fpr_at_tpr.png`):

| attacker detection rate | benign FPR | clone accuracy |
|---|---|---|
| 0.50 | 0.401 | 0.5753 |
| 0.75 | 0.535 | 0.4139 |
| 0.90 | 0.766 | 0.2990 |

To stop three quarters of an 8000-query extraction, roughly half of a benign
user's queries must be altered. The interpolation mixes lengths — attack
n = 8000, benign n = 3000 — so the benign column is a **lower bound**. At the
paper's own setting the attack TPR is 0.5625 and a 10 000-query benign user pays
FPR 0.620 (section 10.4); the table above, built on 3000-query benign runs,
understates that cost.

### 10.6 Output-bottleneck baselines

The cheapest defences are applied to the answer, not to the query. They need no
threshold, no map, and no per-user state, so they are the honest bar QUEEN has
to clear. 4000 queries, seed 0:

| output | undefended | defended | defence adds | cost to benign users |
|---|---|---|---|---|
| soft labels (QUEEN as published) | 0.6358 (3-seed) | 0.5705 (3-seed) | −6.5 | FPR 0.388 at 1000 queries |
| hard label (argmax only) | 0.5710 | 0.5535 | −1.8 | none |
| 1-decimal rounding | 0.6215 | 0.5600 | −6.2 | none |

Hard labels alone take the undefended clone from 0.636 to **0.5710** — the same
number as QUEEN's defended soft-label result (0.5705) — while costing benign
users nothing at all. On this victim, at this budget, QUEEN's entire protective
effect is reproduced by returning the argmax. QUEEN does add 1.8 points on top
of the bottleneck (0.5710 → 0.5535), but only 1.8, not its standalone 6.5: the
two mechanisms overlap, so the combined result is the bottleneck's effect plus a
much smaller residual defence effect.

Rounding to one decimal is the more interesting control: it is nearly free to
the attacker undefended (0.6215, −1.4) and nearly free to the defender to
reverse (0.5600), so it is not a defence in itself — it mainly shows that the
confidence vector's precision is not where QUEEN's leverage lives.

Caveat: one seed per bottleneck arm. The 0.5710 vs 0.5705 comparison is far
inside the ±1.5-point clone noise, so the fair claim is "no better than a hard
label", not "equal to". The qualitative point survives that: removing the
confidence vector is worth as much as the defence (−6.5 points each, on
different baselines).

### 10.7 Baselines from the plan that are not here

- **Randomized smoothing, activation minimization.** Both change the victim's
  training, so a like-for-like comparison needs retrained victims on this CPU
  budget and a separate accuracy baseline. Not implemented.
- **MAD, PRADA, ModelGuard.** Query-time detectors, each with its own threshold
  calibration and its own false-positive accounting. Implementing them from
  memory would misstate both the methods and their costs, so the only
  output-side baselines reported are label-only and rounding.
- **ResNet-18 victim and TinyImageNet-200 auxiliary data.** Same scope limits as
  section 9.6; every number here is SmallConvNet.
- **A defence that is both cheap and effective is not demonstrated.** Section
  10.6 shows a free output bottleneck matching QUEEN at 4k, but whether it still
  matches an attacker built for hard labels at a larger budget is not tested
  here.

