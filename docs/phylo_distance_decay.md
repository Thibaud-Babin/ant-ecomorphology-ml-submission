# Generalization decay across evolutionary distance

> **Exploratory write-up (Dec 12).** This first version pooled random and genus folds and used 20
> all-species tree axes. The figure and numbers in the report come from the revised analysis in
> `experiments/e18_report_figures.py` (25 train-only axes, fold-averaged AUC, plus a genus-folds-only
> check), with outputs `experiments/outputs/exp18_distance*.csv`. The conclusions are the same.

Branch `exp/phylo-distance-decay` (from `fix/prep-and-diagnostics`).
Script: `src/exploratory/decay_experiment.py`; outputs: `results/decay/` (gitignored).
Protocol: `tune=False`, registered models dummy/lda/logreg/rf/svm/knn, features
`ratio`, `phylo:20`, `ratio+phylo:20`, 4 tasks, seeds 0–2. Threshold-free
macro-AUC/AP throughout.

**Unit:** Myr = million years. The distance between two species is the total
branch length walked along the tree from one up to their common ancestor and
down to the other. Same-genus species are ~5–15 Myr apart; different
subfamilies ~100+ Myr; the whole tree is ~118 Myr deep.

## The idea in one picture

We do NOT retrain anything per distance. We take honest CV predictions and
afterwards sort the test species by "how far was my nearest training relative":

```mermaid
flowchart LR
    subgraph CV["One CV fold"]
        TR["Training species"] --> M["Model fitted<br/>on train only"]
        TE["Test species"] --> DIST["Distance to nearest<br/>training species (Myr,<br/>read off the tree)"]
    end
    M --> PRED["Prediction per<br/>test species"]
    PRED --> ROW["Row: prediction +<br/>truth + distance"]
    DIST --> ROW
    ROW --> BUCKETS["Pool all folds/seeds,<br/>sort into 20-Myr buckets"]
    BUCKETS --> CURVE["AUC per bucket<br/>= decay curve"]
```

The buckets are a *lens*, not a *split*: no model is trained per bucket.

## Error vs distance to nearest training species

Every out-of-fold test species (random + genus CV pooled) is tagged with its
patristic distance to the nearest training species and binned in 20-Myr steps.
Random CV fills the 0–40 Myr bins (~650 obs/bin), genus CV the 60–100+ bins
(~350–470 obs/bin). All bins ≥30 observations; none dropped.

**Caveat:** pooling schemes conflates scheme with distance (random≈near,
genus≈far):

```mermaid
flowchart LR
    R["Random CV:<br/>relatives usually in train"] -->|"nearest train ~5-20 Myr"| NEAR["fills 0-40 Myr buckets"]
    G["Genus CV:<br/>whole genus hidden"] -->|"nearest train ~60-100 Myr"| FAR["fills 60-100+ Myr buckets"]
```

Mitigation: a within-genus-CV-only gradient (40–70 / 70–90 /
90–200 Myr) is computed separately (`a2_within_genus.csv`) and shows the same
qualitative pattern, so the decay is not purely a scheme artifact.

### Second confound found and fixed: the label set changed per bin

The first version scored each bin on "labels with both classes present *in that
bin*". Verified consequence (`n_labels` column of the old `a2_scores.csv`):

| bin | diet | foraging | nesting | habitat |
|---|---|---|---|---|
| 0–20 … 40–60 | 6 | 6 | 5 | 10 |
| 60–80 | 6 | **5** | 5 | 10 |
| 80–100 | 6 | 6 | 5 | 10 |
| 100+ | **5** | **3** | 5 | 10 |

So foraging's dramatic 100+ "rebound" (phylo logreg 0.713 → 0.816) was computed on
**3 of 6 labels**, and its 60–80 "tank" on 5 — the rare clade-confined labels
(AA, FG, GH) drop out because their species sit in one clade. The curve was
comparing *different tasks* at different distances.

**Fix:** `fixed_label_set()` keeps only labels with both classes present in
**every** bin, and `_macro_ranking(..., cols=keep)` scores every bin on that
constant set. The scored/dropped labels are logged per task in
`a2_label_sets.csv`, and each panel title states the fixed label count.

**Also annotated:** every bin now shows `n` (rows) and `%r` (share of random-CV
rows) on the plot, so composition shifts are visible instead of being read as
biology.

**Verified fixed label sets** (`a2_label_sets.csv`):

| task | scored in every bin | dropped |
|---|---|---|
| diet | 5: ApEx, Gr, Om, Pr, Sc | Fg (fungus-growing) |
| foraging | 3: HT, MR, SF | AA, FG, GH |
| nesting | 5: CAN, GRO, LIT, TAL, UND | — |
| habitat | 10: all | — |

Consequences, now measured:
- **nesting and habitat are unchanged** (they already had constant label sets) —
  their decay/plateau and chance-level behaviour stand exactly as reported.
- **diet** changes only mildly (Fg removed): logreg `ratio` 0.681→0.666 near,
  0.583→0.602 at 80–100. The 100+ rebound **survives** (0.717).
- **foraging** changes substantially (3 of 6 labels): the near-bin advantage
  shrinks (logreg `ratio` 0.708→0.627) and the 60–80 "tank" **softens**
  (0.454→0.523, i.e. from below chance to ≈chance). The 100+ rebound survives
  (0.618) but is now measured on the same 3 labels everywhere, so it is a real
  distance effect on those 3 prevalent behaviours — not label survivorship.
- Sub-0.5 values are not automatically "anti-signal": the dummy itself reads
  0.456–0.520 across bins, so sampling noise alone spans that range.

**Important scope limit:** foraging conclusions now apply only to HT/MR/SF
(homopteran-tending, mass-recruiting, solitary-foraging). The clade-confined
behaviours AA/FG/GH cannot be evaluated across the full distance range at all —
they have no both-class presence in the far bins.

### Findings per task (logreg, fixed label sets; svm/rf/lda/knn agree qualitatively)

| task | phylo:20 AUC near→far (0–20 → 80–100) | ratio AUC near→far | verdict |
|---|---|---|---|
| diet (5 labels) | 0.792 → 0.595 | 0.666 → 0.602 | **decay confirmed**; phylogeny starts above morphology, both decline, gap closes and slightly reverses at 80–100 |
| nesting (5) | 0.686 → 0.425 | 0.665 → 0.579 | **crossover**: phylogeny falls below chance beyond ~70 Myr while morphology plateaus ~0.58–0.63 — morphology takes over |
| foraging (3) | 0.826 → 0.666 | 0.627 → 0.580 | phylogeny decays but stays above morphology everywhere; no takeover |
| habitat (10) | 0.628 → 0.448 | 0.549 → 0.461 | everything ≈ chance beyond ~60 Myr; nothing to decay |

Within-genus-CV gradient (no scheme confound), diet: phylo 0.768 → 0.715 →
0.566 vs ratio 0.659 → 0.592 → 0.566 — the two converge at large distance.
Nesting: phylo 0.595 → 0.475 → 0.446 vs ratio 0.624 → 0.584 → 0.577 — clean
takeover. This is the report's "when does morphology take over" figure.

**Answer to the biological question:** for nesting, morphology carries signal
that survives beyond ~70 Myr of separation while phylogeny decays to chance —
consistent with convergent nesting syndromes. For diet, phylogeny dominates at
all distances but its advantage shrinks with distance. For foraging, ancestry
dominates throughout. Habitat has no signal at any distance.

This matches the genus-CV sweep, where nesting morphology already beats
phylogeny (mean AUC 0.593 vs 0.504, every model individually); the decay curves
locate *where* along the distance axis the crossover happens (~70 Myr). Note
`ratio+phylo` (genus mean 0.557) is worse than `ratio` alone for nesting —
adding phylogeny hurts there.

### Which model is most robust to distance?

Far-bin (80–100 / 100+ Myr) morphology-only macro-AUC, fixed label sets:

| task | svm | logreg | lda | rf | knn |
|---|---|---|---|---|---|
| diet (5) | **0.609 / 0.763** | 0.602 / 0.717 | 0.598 / 0.720 | 0.612 / 0.735 | 0.586 / 0.690 |
| nesting (5) | **0.589 / 0.701** | 0.579 / 0.631 | 0.574 / 0.648 | 0.526 / 0.618 | 0.528 / 0.634 |
| foraging (3) | 0.618 / 0.713 | 0.580 / 0.618 | 0.569 / 0.625 | **0.571 / 0.729** | 0.584 / 0.570 |
| habitat (10) | 0.533 / 0.602 | 0.461 / 0.479 | 0.446 / 0.480 | 0.523 / 0.561 | 0.538 / 0.498 |

- **SVM is the most robust on nesting** (highest far-bin AUC, flattest decay —
  balanced-margin RBF = smooth, low-variance shape boundary). On diet the models
  are effectively tied at 80–100 (0.586–0.612); svm leads again at 100+.
- **rf is most robust on foraging at 100+ but least on nesting** — it copies
  clade-level foraging styles but cannot capture convergent nesting shape.
- lda/logreg degrade gracefully but plateau lower than svm; knn (pure
  shape-neighbour) plateaus lower still, so the convergent signal is not purely
  local-neighbour.
- habitat far-bin "wins" are at/below chance (fragile 100+ bin), not signal.

## Why macro-AUC / macro-AP rather than accuracy or F1

Both are computed per label from predicted probabilities, then averaged with
equal weight across labels (macro: rare lifestyles count as much as common ones).

- **ROC-AUC**: probability that a random true-positive species ranks above a
  random true-negative. 0.5 = chance. Measures whether the ranking carries signal.
- **AP**: mean precision at each true positive down the ranked list. A random
  ranker's AP ≈ label prevalence, so AP must be read against the dummy baseline,
  not against 0.5. Measures whether positives concentrate near the top.

Threshold-based alternatives all require the fixed `THRESHOLD = 0.5`:
`mean_label_accuracy` is dominated by true negatives (predicting "no" everywhere
scores ~87% at 13% prevalence); `subset_accuracy` demands every label exactly
right and is near 0 for all models; `samples_f1` / `macro_f1` mix signal with
calibration, and models are calibrated differently here (rf leaves ~20% of
species with an empty prediction at 0.5, logreg ~25%, svm over-predicts).
Because this experiment compares decay across distance bins, a model-specific
threshold artifact would appear as a biological effect. AUC/AP avoid that and
require no per-label threshold tuning (never implemented).

Caveat: threshold-free ≠ leakage-free. Under random CV both still benefit from
relatives in training — which the distance axis and genus-level CIs quantify.

## Alternative metrics (`src/exploratory/decay_metrics.py`)

Macro-AUC over a task hides three things. Each was checked on the same saved OOF
observations (no re-fit): per-label curves, macro-AP, and genus-level bootstrap.

### 1. Per-label: the signal is lifestyle-specific, not task-wide

`ratio`, logreg, AUC by bin (0–20 → 80–100 → 100+):

| task | label | near | 80–100 | 100+ | reading |
|---|---|---|---|---|---|
| nesting | **CAN** (canopy) | 0.704 | 0.629 | 0.705 | transferable |
| nesting | **LIT** (leaf litter) | 0.674 | 0.623 | 0.703 | transferable |
| nesting | **UND** (underground) | 0.700 | 0.594 | 0.628 | transferable |
| nesting | GRO (ground) | 0.640 | 0.508 | 0.578 | ≈ chance far out |
| nesting | TAL (twigs/logs) | 0.606 | 0.540 | 0.540 | ≈ chance far out |
| diet | **Pr** (predator) | 0.650 | 0.658 | 0.848 | transferable |
| diet | **Sc** (scavenger) | 0.605 | 0.530 | 0.813 | rises far out |
| diet | Om (omnivore) | 0.701 | 0.578 | 0.772 | mixed |
| diet | Gr (granivore) | 0.684 | 0.627 | 0.526 | fades to chance |
| diet | ApEx (liquid feeders) | 0.688 | 0.615 | 0.628 | weak |
| foraging | MR (mass recruiter) | 0.679 | 0.649 | 0.768 | only label that holds |
| foraging | HT / SF | 0.64 / 0.56 | 0.52 / 0.57 | 0.51 / 0.57 | ≈ chance |

**The claim "nesting morphology is convergent" is really "canopy, leaf-litter and
underground nesting are convergent"** — i.e. the arboreal↔subterranean axis that
eye size and leg length are known to track. "Ground" and "twigs" are broad,
overlapping categories with little transferable signal. Likewise diet's far-bin
strength is predation/scavenging (mandible shape), not granivory.

Habitat per-label curves are wildly erratic (e.g. TDF 0.450 → 0.143, CO 0.857 at
40–60 then 0.389) — consistent with no real signal plus small per-label samples.

### 2. Macro-AP: the same story, prevalence-aware

`ratio`, logreg vs dummy (dummy AP ≈ mean prevalence):

| task | near (model / dummy) | 80–100 | 100+ |
|---|---|---|---|
| diet | 0.499 / 0.362 | 0.442 / 0.356 | 0.608 / 0.385 |
| nesting | 0.415 / 0.300 | 0.350 / 0.308 | 0.429 / 0.323 |
| foraging | 0.419 / 0.353 | 0.410 / 0.376 | 0.518 / 0.390 |
| habitat | 0.278 / 0.237 | **0.235 / 0.237** | 0.235 / 0.200 |

AP confirms nesting/diet stay above baseline at all distances, and shows habitat
at 80–100 is **at or below the dummy** — no retrieval value whatsoever.

### 3. Genus-level bootstrap: most far-bin differences are NOT significant

Rows in a bin are not independent: the 100+ bin has 118 rows but only **38 species
from 13 genera**; 40–60 has 18 genera. Resampling genera (400 draws) gives:

| task | bin | macro-AUC | 95% CI | genera |
|---|---|---|---|---|
| nesting | 0–20 | 0.665 | 0.601–0.713 | 41 |
| nesting | 80–100 | 0.579 | **0.513–0.634** | 40 |
| nesting | 100+ | 0.631 | **0.552–0.734** | 13 |
| diet | 80–100 | 0.602 | 0.535–0.671 | 40 |
| diet | 100+ | 0.717 | **0.595–0.878** | 13 |
| foraging | 60–80 | 0.523 | **0.440–0.655** | 29 |
| foraging | 100+ | 0.618 | **0.491–0.788** | 13 |
| habitat | 80–100 | 0.461 | 0.414–0.512 | 40 |

Consequences — this **weakens several earlier claims**:
- The nesting "plateau then rebound" is within CI overlap; the *level* (~0.58–0.63,
  above chance) is solid, but the **shape** of the far curve is not established.
- Foraging's 60–80 dip CI **includes 0.5**, so "tanks below chance" is not supported.
- The 100+ rebounds have CIs ~0.28 wide — direction plausible, magnitude unknown.
- Model spreads of 0.05–0.10 quoted earlier are **smaller than these CIs**; only the
  largest (nesting `ratio+phylo` at 100+, spread 0.199) is suggestive, and it rests
  on 13 genera.
- Habitat at 80–100 (0.414–0.512) is the one far-bin interval that clearly excludes
  meaningful signal.

**Revised headline:** morphology retains a modest but real advantage over chance
for specific lifestyles (canopy/litter/underground nesting; predation/scavenging)
even at large evolutionary distance. The precise decay *shape*, the far-bin
rebounds, and most between-model differences are **not resolved** at this sample
size.

## What this adds to the project

1. A continuous, biologically meaningful generalization axis replacing the
   binary random/genus choice — directly answerable to the lab.
2. Evidence that **specific nesting lifestyles are convergent** (canopy,
   leaf-litter, underground — the arboreal↔subterranean axis), while ground/twig
   nesting and most foraging behaviours are not. Matches the Sosiak / Galbán
   emphasis on nesting syndromes, but sharpens it to particular labels.
3. A methodological lesson: macro-averaging hid the label-specific result, and
   row-level intuition overstated certainty. Genus-level resampling is the
   appropriate uncertainty unit for phylogenetically structured data.

## Reproducing

```
python src/exploratory/decay_experiment.py   # OOF fits -> results/decay/ (~3 min)
python src/exploratory/decay_metrics.py      # alternative metrics, reuses observations (~1 min)
```

Outputs: `a2_scores.csv` (per-bin scores + n + %random), `a2_label_sets.csv`
(which labels are scored in every bin, which were dropped), `macro_auc_curves.png`
(12 panels: task x feature set, models compared, bins annotated),
`a2_observations.csv` (raw per-species rows), `a2_within_genus.csv`;
`per_label_scores.csv` + `per_label_curves.png`, `macro_ap_curves.png`,
`genus_bootstrap.csv` + `bootstrap_curves.png`.
