"""Task #20: risk validation + sensitivity analysis. python -m scripts.risk_validation --help

Run ``python -m scripts.triage_pipeline`` first: it writes the gold and model clause
registers (with full evidence) to data/interim/triage/. This script re-scores both registers
with the *current* ``src.risk`` scorer and re-triages them, so a scorer change is picked up
without rebuilding the model register, then writes:

docs/risk-validation-results/
    agreement.csv               headline metrics with contract-bootstrap 95% intervals
    confusion_*.csv             clause (matched / end-to-end) and contract worst-level buckets
    per_category.csv            agreement and High counts by category
    disagreements.csv           every clause where gold-span and model risk differ
    sensitivity_oat.csv         one weight at a time x 0.8 / 0.9 / 1.1 / 1.2
    sensitivity_joint.csv       all weights jittered at once (+-10%, +-20%), summarised
    metadata.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.triage_pipeline import OUT_FULL, RESULTS, frozen_thresholds
from src.clause_register import REGISTER_COLUMNS
from src.risk_validation import (
    BUCKETS,
    EDGE_CUTOFFS,
    LEVELS,
    NONE,
    ClauseSet,
    Weights,
    agreement_metrics,
    bootstrap,
    confusion,
    disagreements,
    end_to_end_pairs,
    joint,
    one_at_a_time,
    pair_clauses,
    per_category_agreement,
    summarize_joint,
)
from src.triage import cap_candidates, score_register, triage

OUT = Path("docs/risk-validation-results")


def rescore(path: Path) -> pd.DataFrame:
    """Clause register saved by the triage pipeline, re-scored with the current scorer."""
    if not path.exists():
        raise SystemExit(f"{path} not found: run `python -m scripts.triage_pipeline` first")
    saved = pd.read_parquet(path).drop(columns="needs_review")  # the scorer's, redone below
    register = saved.rename(columns={"low_confidence": "needs_review",
                                     "register_note": "review_reason"})[REGISTER_COLUMNS]
    return score_register(register)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--full-dir", type=Path, default=OUT_FULL)
    p.add_argument("--predictions", type=Path, default=RESULTS / "test_predictions.parquet")
    p.add_argument("--run", type=Path, default=RESULTS / "test_run.json")
    p.add_argument("--contracts", type=Path,
                   default=Path("docs/triage-results/gold_contract_triage.csv"),
                   help="any table with the 102 test contract names")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--draws", type=int, default=2000)
    args = p.parse_args()

    contracts = pd.read_csv(args.contracts).contract
    gold = rescore(args.full_dir / "gold_clause_risk.parquet")
    model = rescore(args.full_dir / "model_clause_risk.parquet")
    predictions = pd.read_parquet(args.predictions)
    caps = cap_candidates(predictions, frozen_thresholds(args.run))
    gold_rank = triage(gold, contracts)
    model_rank = triage(model, contracts, cap_candidate_contracts=caps)

    # ---- agreement + triage metrics
    gv, mv = pair_clauses(gold, model)
    agree = bootstrap(gv, mv, gold_rank, model_rank, n=args.bootstrap)
    args.out.mkdir(parents=True, exist_ok=True)
    agree.round(4).to_csv(args.out / "agreement.csv", index=False)
    matched = gv[gv.model_level != NONE]
    e2e = end_to_end_pairs(gv, mv)
    ranks = gold_rank.merge(model_rank, on="contract", suffixes=("_gold", "_model"))
    confusion(matched.gold_level, matched.model_level, LEVELS).to_csv(
        args.out / "confusion_clause_matched.csv")
    confusion(e2e.gold_level, e2e.model_level, BUCKETS).to_csv(
        args.out / "confusion_clause_end_to_end.csv")
    confusion(ranks.worst_level_gold, ranks.worst_level_model, BUCKETS).to_csv(
        args.out / "confusion_contract_worst_level.csv")
    per_category_agreement(gv, mv).round(4).to_csv(args.out / "per_category.csv", index=False)
    disagreements(gv, mv).to_csv(args.out / "disagreements.csv", index=False)

    # ---- sensitivity
    sets = {"gold": ClauseSet(gold, gold_rank), "model": ClauseSet(model, model_rank)}
    for name, cs in sets.items():  # the vectorised re-scorer must reproduce the pipeline
        s, lvl = cs.clause_scores(Weights())
        total, *_ = cs.contract_scores(Weights())
        ranked = gold_rank if name == "gold" else model_rank
        expect = ranked.set_index("contract").triage_score.reindex(cs.contracts).to_numpy()
        assert (s == cs.baseline_score).all(), f"{name}: clause scores differ from scorer"
        assert (pd.Series(lvl).map(dict(enumerate(LEVELS))) == cs.baseline_level).all()
        assert (abs(total - expect) < 1e-9).all(), f"{name}: triage scores differ"

    # current cutoffs (band midpoints) and, for comparison, the old band-edge cutoffs;
    # both give the same levels at the rubric weights, only the margins differ
    cutoffs = {"midpoint": Weights(), "edge": EDGE_CUTOFFS}
    oat = pd.concat([one_at_a_time(cs, base=w).assign(source=n, cutoffs=c)
                     for c, w in cutoffs.items() for n, cs in sets.items()],
                    ignore_index=True)
    oat.round(4).to_csv(args.out / "sensitivity_oat.csv", index=False)
    joint_rows = []
    for c, w in cutoffs.items():
        for name, cs in sets.items():
            for spread in (0.1, 0.2):
                joint_rows.append({"cutoffs": c, "source": name, "spread": spread,
                                   **summarize_joint(joint(cs, spread, n=args.draws, base=w))})
    pd.DataFrame(joint_rows).round(4).to_csv(args.out / "sensitivity_joint.csv", index=False)

    point = agreement_metrics(gv, mv, gold_rank, model_rank)
    meta = {
        "task": 20,
        "reference": "rubric applied to CUAD gold spans (advisor rankings were not collected)",
        "bootstrap_resamples": args.bootstrap, "joint_draws": args.draws,
        "agreement": point,
        "clause_levels": {"gold": gold.risk_level.value_counts().to_dict(),
                          "model": model.risk_level.value_counts().to_dict()},
        "adjustments": {"gold": gold.adjustment.value_counts().to_dict(),
                        "model": model.adjustment.value_counts().to_dict()},
    }
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")

    pd.set_option("display.width", 200)
    print(agree.round(3).to_string(index=False))
    print("\nclause buckets, end to end (rows gold, cols model)")
    print(confusion(e2e.gold_level, e2e.model_level, BUCKETS))
    print("\none at a time: clauses changing bucket")
    print(oat.pivot_table(index="param", columns=["cutoffs", "source", "factor"],
                          values="clauses_changed").to_string())
    print(pd.DataFrame(joint_rows).round(3).T.to_string())


if __name__ == "__main__":
    main()
