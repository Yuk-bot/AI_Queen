# QUEEN reimplementation — results log

All numbers below come from the `cpu` profile (SmallConvNet, 20 epochs, 3 shadow
models) unless stated otherwise. The `full` profile (ResNet-18, 200 epochs,
10 shadows) is the setting for final numbers and has not been run yet.

Reproduce any command with `$env:QUEEN_PROFILE='cpu'` set first.

## Headlines

| finding | number | section |
|---|---|---|
| cost to benign users | FPR 0.408, utility 0.840, drift 0.303 | 1 |
| naive Knockoff attack | 0.7165 undefended → 0.5210 defended | 3 |
| tuning window | `r_frac` 0.02 disables the defence; 0.10 costs benign users 33 utility points | 4 |
| protection is per class | 7 of 10 classes flagged; the 3 unflagged still lose 8.3 points | 5 |
| overlap loophole | a white-box attacker gets **100% honest** answers and clone accuracy **0.642** — 90% of undefended — without ever tripping `t` | 6, 7 |
| `r` cannot fix it | over `r_frac` 0.02→0.10 the honest attacker moves 0.646→0.621; the naive one moves 0.654→0.345 | 7 |
| at equal coverage the defence is inert | same 4400 distinct: undefended 0.6465 vs QUEEN 0.6420 (0.45 points); the whole effect is the 8000→4400 cap, worth 7 points | 7 |
| closing the loophole | attacker −10.2 points, benign users +29 FPR points | 2, 6 |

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

