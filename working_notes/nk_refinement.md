# NK refinement (reviewer comments R1.3, R3.3, R4.8)

Workflow 1 (label refinement) was shown only qualitatively (NK cells in Imstat). The reviewers ask for a quantitative
before / after comparison: how many labels changed (R3.3), class-wise / macro F1 before and after (R1.3), and whether
the refinement only trims outliers or biases models toward typical phenotypes (R4.8, also asks for an independent
reference).

There is no ground truth: neither gating is the truth. What we can show is **consistency**: whether a gating is
reproduced better by classifiers trained on other donors, and how much the refinement changes what models learn.
There is no independent third reference (e.g. a second operator); the old gating is what the refinement corrects, so
it is not independent either. The text should say so.

## Setup
- Script `nk_refinement.py` (env `fx_flagx_cpu`, sequential, local CPU server). Data `imstat_nk`: Imstat samples
  with two binary labels, `_y_old` (original gating) and `_y_new` (re-gating), 1 = NK.
- RF, HGB, MLP (top performers of step 7), SOM (continuity); Imstat outer splits (5), 3 seeds; overall best config,
  SOM 100 epochs. Model and join seeds do not depend on the training labels (paired old / new atoms).
- Every model is evaluated against both label vectors → conditions (train / eval): **OO, ON, NO, NN**
  (e.g. NO = trained on new, evaluated against old).
- Label changes (all 125 samples): 143,502 old NK events; 3,803 NK → other, 2,263 other → NK (4.2 % of the old NK
  events changed, NK total −1 %). Per sample (median / 90th pct / max): lost 2.0 / 9.0 / 39 % of the old NK events,
  gained 0.7 / 3.0 / 15 %; changed events 0.1 / 0.3 / 0.8 % of all events. 117 of 125 samples gained NK events, so
  the refinement is not only a trim to a core population.

## Comparisons
Δ = a − b, paired per test sample, after averaging over the seeds. Metrics: precision, recall, F1 of NK (and macro
F1 of the two classes, R1.3).

| # | Δ | held fixed | what it measures | in the figure |
|---|---|---|---|---|
| 1 | **NN − OO** | nothing: each model judged against its own labels | Self-consistency: is the refined gating more reproducible on held-out donors? The headline. | **yes** |
| 2 | **NO − OO** | reference = old labels | Train effect: what training on refined labels costs, judged by the original gating. The recall part addresses R4.8 (atypical phenotypes). Expected slightly < 0, partly by design. | **yes** |
| 3 | **NN − NO** | model = trained on new | Eval effect: how much the change of reference alone moves the score of the same predictions. | **yes** |
| 4 | **ON − OO** | model = trained on old | Eval effect for the old-trained model: does a model that never saw the new labels agree better with them than with its own training labels? Positive = the re-gating moved labels toward what models learn from the old gating (no retraining involved). | **yes** |
| 5 | NN − ON | reference = new labels | Train effect judged on the new labels; close to trivial (a model scores better on its own training labels). | no |
| 6 | ON − NO | nothing | Different models judged against different references; no clear question. | no |

Primary: 1–4, shown in the order NN − OO, NO − OO, NN − NO, ON − OO: the headline first, then its two parts, which
add up exactly, NN − OO = (NO − OO) + (NN − NO) for the mean and for every sample ("total = train effect + eval
effect"), then ON − OO as the check without retraining. The eval computes all six pairs (`delta_summary.csv`, `primary` column); the figure's
comparisons are a constant of the plot script. (4 and 5 give the other exact decomposition, NN − OO = (ON − OO) +
(NN − ON).)

## Interpretation of the plotted comparisons

NN − OO: total (each model scored against its own labels)
- Two different models, each scored against the labels it was trained on: the model trained on the new labels against the new labels (NN), the model trained on the old labels against the old labels (OO).
- Δ > 0 means the refined gating is reproduced better by a classifier trained on other donors than the original gating: the refined labels are more learnable, i.e. more consistent across samples.
- This is the headline, but on its own it is confounded: a gating that is simpler by construction (e.g. a trimmed core population) is also easier to learn. The other comparisons show where the gain comes from; the label changes (panel D) show that events were also added, not only removed.
- It splits exactly into the next two: NN − OO = (NO − OO) + (NN − NO), for the mean and for every sample.

NO − OO: train effect (judged by the old labels)
- Two different models, both scored against the old labels: the model trained on the new labels (NO) and the model trained on the old labels (OO).
- Δ < 0 means training on the refined labels costs agreement with the original gating; Δ ≈ 0 means the models barely change.
- Expected slightly negative, by design: the old labels are what the refinement corrects, so they are not an independent reference. The recall part is the answer to R4.8 (bias toward typical phenotypes): it is the share of old-NK events that the model trained on refined labels no longer calls NK.

NN − NO: the model trained on the new labels
- The same predictions are scored once against the new labels (NN) and once against the old labels (NO).
- Δ > 0 means the model trained on refined labels agrees better with the refined labels than with the old ones.
- That's expected, because it was trained on them. Its main use is as the second part of the total: NN − OO = (NO − OO) + (NN − NO). The total effect splits into "what changes when you train on the new labels" plus "what changes when you also score against them".

ON − OO: the model trained on the old labels
- The same predictions are scored once against the new labels (ON) and once against the old labels it was trained on (OO).
- Δ > 0 means this model agrees better with the refined labels, which it has never seen, than with its own training labels.
- That isn't expected. A model should match the labels it learned from best. So the re-gating moved labels in the direction a model infers from the old gating anyway. The model learns the consistent structure of the old gating and doesn't learn its inconsistencies (noise), and the re-gating corrected exactly those inconsistencies.
- That's the strongest consistency argument we have, because no retraining is involved.

## Findings

If NO − OO ≈ 0 and NN − OO ≈ NN − NO, the whole effect comes from changing the reference, not from retraining.

1. Retraining on refined labels barely changes the models. The models trained on old and on new labels make almost the same predictions. NO − OO ≈ 0 says they agree equally well with the old labels, and ON − OO ≈ NN − NO says they agree about equally well with the new labels. Changing 4 % of the NK labels (0.1 % of the events in a typical sample) is too little for RF, HGB, MLP or SOM to learn anything different. The models are robust to label noise of this size.
2. The refinement changed the labels, not the models. Every model agrees better with the new labels, whichever labels it was trained on. So the refined events were mostly ones the models had already classified "the other way": models trained on the old gating didn't reproduce those labels, because the labels didn't fit the structure of the rest of the data. The re-gating moved labels to where the models already put them.
3. The refinement improves the reference, not the classifier. Its value is a cleaner reference for evaluation, and for anything that counts populations directly (e.g. NK frequencies per sample). It is not a better training set. That is a fair, modest claim: the refined labels are more consistent with the structure models learn across donors.

## Statistics
- Sample value = mean over the seeds (NaN-skipping, e.g. precision without NK predictions).
- Summary per method × metric × comparison: mean / sd of both conditions and of Δ, median / quartiles of Δ, counts
  of Δ > 0 / < 0 / = 0, 95 % percentile bootstrap CI of the mean Δ. Bootstrap over **donors** (26, cluster bootstrap:
  resample donors, mean over all their samples), 10,000 resamples shared by all rows.
- Box = median / IQR (distribution over samples), mean marker + CI bar = inference (mean, as elsewhere in the paper).
  They will differ: most samples barely changed (Δ ≈ 0), the mean is driven by the few strongly re-gated samples.

## Figure (`plot_nk_refinement.py`, env `fx_plot`)
2 × 2 panels: A precision Δ, B recall Δ, C F1 Δ (x = the 4 primary comparisons, hue = method, box + strip, zero line, optional mean
+ 95 % CI marker via `SHOW_MEAN_CI`), D label changes per sample (diverging bars: gained up, lost down, % of the old NK
events, samples sorted by total change). Shared y-range for A–C.

## Outputs (`results/nk_refinement/`)
`scores.csv` (per atom × test sample × eval labels), `label_changes.csv` (per sample), `deltas.csv` (per method ×
metric × comparison × sample), `delta_summary.csv` (per method × metric × comparison). Command:
`python nk_refinement.py eval`.
