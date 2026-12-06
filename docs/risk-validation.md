# Task #20: Risk validation + sensitivity analysis

**Status:** done on the 102 official test contracts. The scorer fixes it found are merged
into the Task #17 scorer (`src/risk.py`, issue #25), and the Task #19 triage results were
regenerated with them.

## What the reference is (read this first)

The plan was to compare the scorer with **advisor-ranked clauses** (Task #16 / #24). Those
rankings were never requested, so there are no human risk labels. This task uses the best
available stand-in:

> **Reference = the same rubric applied to CUAD's expert-annotated gold clause spans.**
> **Compared = the full pipeline** (Legal-BERT detection → Task #18 excerpt → rubric scorer).

So the agreement numbers measure **how faithfully the end-to-end pipeline reproduces what the
rubric says about the real clauses**. They do **not** show that the rubric agrees with a lawyer.
That question still needs advisor labels. The validation code takes any reference, so advisor
labels can be dropped in later (see [Next steps](#next-steps)).

To check the rules themselves, every red-flag hit in both sources (22 gold, 24 model), the 27 unflagged gold
Termination For Convenience clauses and every gold auto-renewal clause were **read by hand**
against rubric section 2. That review drove the fixes below.

## Run it

```bash
uv run --locked python -B -m scripts.triage_pipeline   # ~4 min, writes the clause registers
uv run --locked python -B -m scripts.risk_validation   # ~3 min, re-scores + validates
```

`risk_validation` re-scores the saved registers with the **current** `src.risk`, so a scorer
change shows up without rebuilding the model register. Before computing anything, it checks
that its fast re-scorer reproduces every pipeline clause score and contract triage score
exactly.

## Results

### Headline (fixed scorer, 95% intervals from 1,000 contract-level bootstrap resamples)

| Metric | Before fixes | **After fixes** | 95% CI (after) |
|---|---:|---:|---|
| Spearman, contract triage score | 0.887 | **0.911** | 0.857 – 0.951 |
| Clause bucket agreement, detected clauses (640 pairs) | 98.3% | **99.4%** | 98.6 – 100 |
| Cohen's κ, detected clauses | 0.967 | **0.988** | 0.972 – 1.000 |
| Clause bucket agreement, end to end (807, incl. missed / extra) | 77.9% | **78.8%** | 74.9 – 82.9 |
| Cohen's κ, end to end (None/Low/Medium/High) | 0.637 | **0.648** | 0.590 – 0.711 |
| Contract worst-level agreement | 84.3% | **89.2%** | 82.4 – 94.1 |
| Cohen's κ, contract worst level | 0.703 | **0.785** | 0.648 – 0.891 |

**Reading it:** once the model finds a clause, it scores it the same as the gold span 99.4%
of the time (κ 0.99). The end-to-end κ of 0.65 ("substantial") is held down almost entirely by
**detection**: 91 gold clauses the model never finds, and 76 model clauses with no gold span.
That is a Task #13/#18 limit, not a scoring one.

### Triage metrics: High risk

| | Before fixes | **After fixes** | 95% CI (after) |
|---|---:|---:|---|
| **Clause High-risk recall** (gold High clauses the model also calls High) | 11/16 = 0.69 | **11/16 = 0.69** | 0.39 – 1.00 |
| **Clause High-risk precision** (model High clauses that are gold High) | 10/19 = 0.53 | **10/12 = 0.83** | 0.63 – 1.00 |
| Clause High F1 | 0.60 | **0.75** | 0.53 – 0.93 |
| **Contract High-risk recall** (contracts with a gold High clause) | 10/13 = 0.77 | **10/13 = 0.77** | 0.50 – 1.00 |
| **Contract High-risk precision** | 10/16 = 0.63 | **10/11 = 0.91** | 0.70 – 1.00 |
| Contract High F1 | 0.69 | **0.83** | 0.63 – 0.96 |
| Gold-High contracts in the model's top 10 / top 20 | 54% / 85% | **62% / 85%** | |

The fixes removed **7 false High clauses** and **5 false High contracts** without losing a
true one. The intervals are wide because there are only 16 gold High clauses in 13 contracts.

**The misses that remain are detection, not scoring:**
- **Recall (5 missed High clauses):** all five are Uncapped Liability clauses that the model
  never detected (PACIRA ×3, PaxMedica, Vapotherm). The scorer cannot score a clause it never
  receives. Uncapped Liability is the main recall lever for Task #13/#18.
- **Precision (2 false High clauses):** both are model detection false positives. Warranty
  text (Airspan) and arbitration-cost text (Paperexchange) were labelled Uncapped Liability with
  ≥ 0.95 confidence. The contract-level miss is Airspan alone; Paperexchange really has a gold
  High clause elsewhere.

### Confusion matrices (rows = gold-span reference, columns = model pipeline)

Clauses, end to end (`None` = no clause on that side):

| gold \ model | None | Low | Medium | High |
|---|---:|---:|---:|---:|
| **None** | – | 28 | 46 | 2 |
| **Low** | 23 | 312 | 4 | 0 |
| **Medium** | 63 | 0 | 313 | 0 |
| **High** | 5 | 0 | 0 | 11 |

Contracts, worst clause level:

| gold \ model | None | Low | Medium | High |
|---|---:|---:|---:|---:|
| **None** | 12 | 0 | 0 | 0 |
| **Low** | 0 | 5 | 1 | 0 |
| **Medium** | 2 | 4 | 64 | 1 |
| **High** | 0 | 0 | 3 | 10 |

Before the fixes, the clause matrix had **7 Medium → High** errors. All of them were
termination clauses (see the review below).

### Sensitivity: shifting weights and the High/Medium cutoff by 10–20%

Every tunable number was scaled: the 10 base weights, the 6 red-flag weights, the Medium and
High cutoffs, the High level weight in the triage score (1.5), and the missing-cap penalty
(0.5). Two designs were run:

- **One at a time:** each number × 0.8 / 0.9 / 1.1 / 1.2.
- **Joint:** 2,000 draws in which every number gets its own factor, drawn from U[0.9, 1.1]
  or U[0.8, 1.2].

**The first run found a real fragility, now fixed.** The rubric's bands are defined on
whole-number scores (0–1 Low, 2–3 Medium, 4–6 High), but the scorer put its cutoffs
*on the band edges* (≥ 2, ≥ 4). Five categories have a base score exactly on an edge:
Uncapped Liability = 4, and Anti-Assignment, Change Of Control, Exclusivity and Non-Compete = 2.
So **any** decrease in one of those weights, however small, or any increase in a cutoff, moved
every clause of that category at once. −10% and −20% gave identical results.

The fix moves the cutoffs to the **band midpoints (≥ 1.5 Medium, ≥ 3.5 High)**. That gives
**the same level for every score the rubric can produce** (tested), but each band now has a
0.5-point margin.

Clauses changing bucket, gold spans (731 clauses), one parameter at a time:

| Parameter | × 0.8 | × 0.9 | × 1.1 | × 1.2 | Edge cutoffs (before) × 0.9 / × 1.1 |
|---|---:|---:|---:|---:|---|
| High cutoff | 24 | **0** | **0** | 14 | 0 / 14 |
| Medium cutoff | 0 | **0** | **0** | 0 | 0 / 352 |
| Uncapped Liability base | 14 | **0** | **0** | 0 | 14 / 0 |
| Anti-Assignment base | 0 | **0** | **0** | 0 | 135 / 0 |
| Exclusivity / Non-Compete / CoC base | 0 | **0** | **0** | 0 | 78 / 57 / 59 down |
| All base weights together | 14 | **0** | **0** | 0 | 366 / 0 |
| Any single red-flag weight | 0 | **0** | **0** | 0 | ≤ 1 |
| Triage High weight, missing-cap penalty | 0 | 0 | 0 | 0 | (do not affect clause buckets) |

The model register shows the same pattern (12 / 21 instead of 14 / 24, out of 497 clauses).

All weights jittered at once (gold spans; model register in brackets):

| | ±10% | ±20% |
|---|---:|---:|
| Clauses changing bucket, mean | **1.1** (0.9) | 21 (15) |
| Draws where no clause changes | **91%** (91%) | 40% (40%) |
| Draws where a clause crosses the Medium/High line | 9% (9%) | 52% (52%) |
| Contracts whose worst level changes, mean | 0.8 (0.8) | 6.1 (5.8) |
| Contract ranking Spearman vs baseline, 5th percentile | **0.991** (0.992) | 0.983 (0.984) |
| Top-10 contracts unchanged, median | 9/10 (10/10) | 9/10 (10/10) |
| Mean contract rank change | 1.6 (1.2) | 2.4 (2.0) |

With the old edge cutoffs, the same ±10% jitter moved **184 clauses on average** (25%) and
changed 27 contracts' worst level.

**Conclusions**
- **The High/Medium boundary is stable to ±10%.** No single weight or cutoff moves a clause
  at ±10% (the tightest single-number margin is 12.5%, on the Uncapped Liability base). With
  every number jittered by ±10% at once, 91% of draws change no clause and the mean is about 1
  of 731.
- **At ±20% the boundary moves**, through exactly two numbers: the Uncapped Liability base and
  the High cutoff. Those two decide whether an uncapped clause with no red flag (score 4) is
  High. This is the one judgment the advisor should confirm.
- **The contract ranking barely moves under any perturbation** (Spearman ≥ 0.98 at the 5th
  percentile, top 10 nearly unchanged). The triage High weight (1.5 → 1.2–1.8) changes ranks
  by under one place on average. The missing-cap penalty only re-orders ties.

## Disagreement review → fixes fed back into #25 (Task #17 scorer)

The hand review of every red-flag hit and of every unflagged termination and auto-renewal
clause found these problems. Each is now a regression test in `tests/test_risk.py`, built from
the actual contract wording.

| # | Problem | Examples (test contracts) | Fix in `src/risk.py` |
|---|---|---|---|
| 1 | **`immediate_termination` (+2) fired on for-cause and event-triggered termination.** All 7 model hits were false and made 7 of the 19 model High clauses. This was the "Termination For Convenience 76% agreement" gap in Task #19. | DrivenDeliveries ("immediately … if Consultant … is in breach"), Harpoon (insolvency), Pandion (breach of §6), Profound ("should Customer not have filed"), Ritter ("in the event of the closing of a Sale Transaction"), Siga ("if MMT does not …") | Rubric §2: *"check … whether an exception, negation, or condition limits it."* The rule is now rejected when its provision (sentence part up to `;`) has a condition or a fault ground: *if, in the event, should, upon the occurrence, for cause, breach, default, insolvency, bankruptcy, fail*. |
| 2 | `immediate_termination` matched an "immediately" that is not about timing. | Waste2Energy: "if in the 12 months period **immediately prior** to such termination" | "immediately" no longer counts before *prior / before / after / following / preceding / thereafter*. |
| 3 | **`active_termination_right` (+1) missed real convenience rights:** adverbs between *may* and *terminate*, "for any **or no** reason", passive voice, and a long qualifier. 5 gold clauses missed. | BioPure ("may, at its option, terminate … without cause"), MeritLife ("for any or no reason"), Ominto ("can be terminated at any time at the discretion of either party"), Siga ("may at any time terminate"), Harpoon ("… on a country-by-country basis, for any or no reason") | Allow *at its option / at any time* after the modal verb, add *for any or no reason / for no reason / at its option or discretion*, add the passive *may be terminated …*, and widen the window from 100 to 150 characters. |
| 4 | `active_termination_right` fired on termination by **mutual agreement** (not a unilateral right). | Vapotherm ("The parties may terminate … at any time by written agreement") | Rejected when the provision says *mutual / by (written) agreement / consent of both parties*, or names a cause condition. |
| 5 | `sole_discretion` (+1) fired on discretion unrelated to assignment, control or termination. | Siga, Anti-Assignment window: "appropriate (as determined by MMT in its sole discretion) **training**" | Now needs *assign / transfer / control / merger / acqui- / terminat-* in the same sentence. |
| 6 | **Cutoffs on band edges** made buckets flip all at once under tiny weight changes (sensitivity above). | All Uncapped Liability, Anti-Assignment, Exclusivity, Non-Compete and Change Of Control clauses | `MEDIUM_CUTOFF = 1.5`, `HIGH_CUTOFF = 3.5`. Same levels for every integer score. |

Also fixed while testing: after rejecting a match, the rule now retries **one character
later** rather than after the end of the rejected match. Otherwise a long lazy match starting
in an earlier for-cause provision could hide a valid convenience provision that follows it.

**Effect of the fixes:** 5 gold and 12 model clauses changed red flag. Every change was checked
by hand, and no correct hit was lost. The 7 model "Medium → High" errors are gone. Gold-vs-model
level agreement on Termination For Convenience went from **76% → 100%**. Task #19's ranking
correlation went from 0.887 to 0.911, and contracts with the same worst level from 84% to 89%.

**Hits reviewed and kept:** all 12 original gold `active_termination_right` hits (plus the 5 new ones), 5 `sole_discretion`
(Harpoon, Ingevity, Profound, FreezeTag, West), 4 `liability_carve_out` (PACIRA's limitation
"shall not apply …", Sucampo "fraud", Waste2Energy "Nothing … shall exclude … fraud") and
Soupman's audit "with or without prior notice". No auto-renewal clause in the test set expressly
bars opting out, so `renewal_no_opt_out` correctly never fires. A few are silent on opting
out, which the rubric does not score.

**Remaining disagreements (not scorer bugs), in [`disagreements.csv`](risk-validation-results/disagreements.csv):**
- 91 gold clauses the model did not detect, and 76 model clauses with no gold span.
  This is detection (Task #13 thresholds / Task #18 register).
- 4 clauses where the model's longer window takes in a carve-out or "without notice"
  sentence that CUAD annotates as a separate span of the same contract: PACIRA ×2, Sucampo
  (Cap On Liability) and Soupman (Audit Rights). The model's level is defensible here, because
  that separate gold span already carries the flag.
- Pandion: the model's excerpt holds only the for-cause provisions, so it rightly gets no flag,
  but it misses the consultant's convenience right that the gold span holds. This is excerpt
  selection (Task #18).

## Limitations

- **No advisor labels.** Gold-span scoring is the rubric's own output on expert spans. It
  checks pipeline fidelity, not legal validity. A rubric weight that is wrong would be wrong on
  both sides and would not show up here.
- **Small High class.** 16 High clauses in 13 contracts, so the High-risk intervals are wide
  (recall 0.39 – 1.00).
- **The scorer still does not check who holds a right or negation** ("may not terminate").
  The new condition check is lexical and scoped to one provision. A condition stated in an
  earlier sentence ("Upon a breach … . In that case Licensor may terminate immediately")
  would not be seen.
- High is reached only through Uncapped Liability (base 4) or a +2 flag on a base-2 category.
  After the fixes, every High clause in the test set is Uncapped Liability.

## Next steps

1. **Advisor labels (recommended, small).** Send the advisor 25–30 clauses: all 16 gold High
   clauses, ~5 Medium clauses with a red flag, ~5 Medium without one, and ~5 Low. Ask for
   Low/Medium/High plus a one-line reason. The main question to settle is **whether every
   Uncapped Liability clause is High** (the ±20% sensitivity hinge). `src.risk_validation`
   already computes κ, confusion and High recall/precision for any reference column.
2. **Detection recall for Uncapped Liability** (Task #13/#18): 5 of the 16 High clauses are
   never detected.
3. **Scorer:** add a "who holds the right" check (rubric §2) and a cross-sentence condition check.

## Files

| File | Contents |
|---|---|
| `src/risk_validation.py` | Clause pairing, agreement / κ / High-risk metrics, contract bootstrap, vectorised re-scorer and sensitivity designs |
| `scripts/risk_validation.py` | Runs everything and writes the results below |
| `docs/risk-validation-results/agreement.csv` | Every headline metric with 95% bootstrap interval |
| `docs/risk-validation-results/confusion_clause_matched.csv`, `confusion_clause_end_to_end.csv`, `confusion_contract_worst_level.csv` | Confusion matrices |
| `docs/risk-validation-results/per_category.csv` | Detection, agreement and High counts by category |
| `docs/risk-validation-results/disagreements.csv` | Every clause where gold and model differ, with cause and red-flag triggers |
| `docs/risk-validation-results/sensitivity_oat.csv` | One at a time: 22 parameters × 4 factors × 2 sources × 2 cutoff placements |
| `docs/risk-validation-results/sensitivity_joint.csv` | Joint jitter summaries (±10%, ±20%) |
| `docs/risk-validation-results/metadata.json` | Point metrics, level and red-flag counts |

## Checks

```bash
uv run --locked python -B -m pytest -q -p no:cacheprovider tests/test_risk_validation.py tests/test_risk.py tests/test_triage.py
uv run --locked ruff check --no-cache src/risk.py src/risk_validation.py scripts/risk_validation.py tests/test_risk_validation.py tests/test_risk.py
```

`tests/test_risk_validation.py` (18 tests) covers clause pairing, κ against a hand
computation, High recall/precision at clause and contract level, the bootstrap, the
disagreement causes, the exact reproduction of scorer and triage scores by the vectorised
re-scorer, and the edge-versus-midpoint cutoff behaviour. `tests/test_risk.py` gained 19
regression tests from the contract wording in the review table above.
