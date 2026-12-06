"""Tests for Task #20: agreement metrics, High-risk triage metrics and sensitivity analysis."""

import math

import numpy as np
import pandas as pd
import pytest

from src.risk import BASE, level_for
from src.risk_validation import (
    BUCKETS,
    EDGE_CUTOFFS,
    LEVELS,
    NONE,
    ClauseSet,
    Weights,
    agreement_metrics,
    bootstrap,
    compare_to_baseline,
    confusion,
    disagreements,
    end_to_end_pairs,
    high_risk_metrics,
    joint,
    kappa,
    one_at_a_time,
    pair_clauses,
    rank_order,
    summarize_joint,
)
from src.triage import triage

UNCAPPED = "Uncapped Liability"
TFC = "Termination For Convenience"
GOV = "Governing Law"


def clause(contract, category, start, end, text, k=0, source="cuad"):
    """A scored clause row as src.triage.score_register would produce it."""
    from src.risk import score_clause
    r = score_clause(category, text, source=source)
    return {
        "contract": contract, "category": category, "clause_id": f"{contract}|{category}|{k}",
        "start": start, "end": end, "evidence_text": text, "excerpt_text": "",
        "risk_score": r.score, "risk_level": r.level, "adjustment": r.adjustment or "",
        "trigger_text": r.trigger_text, "needs_review": r.needs_review, "rationale": r.rationale,
    }


def scored(rows):
    df = pd.DataFrame(rows)
    df["risk_score"] = df.risk_score.astype("Int64")
    return df


@pytest.fixture
def example():
    gold = scored([
        clause("A", UNCAPPED, 0, 50, "Liability for fraud is not limited."),          # High
        clause("A", GOV, 100, 150, "Laws of New York."),                               # Low
        clause("B", TFC, 0, 80, "Either party may terminate without cause."),        # Medium
        clause("C", UNCAPPED, 0, 50, "Liability for fraud is not limited."),          # High, missed
    ])
    model = scored([
        clause("A", UNCAPPED, 10, 60, "Liability for fraud is not limited.", source="m"),  # High
        clause("A", GOV, 120, 170, "Laws of New York.", source="m"),                      # Low
        clause("B", TFC, 20, 90, "Either party may terminate without cause.", source="m"),
        clause("B", UNCAPPED, 500, 520, "Uncapped.", source="m"),  # High, no gold -> FP
    ])
    contracts = ["A", "B", "C", "D"]
    return gold, model, triage(gold, contracts), triage(model, contracts)


# ------------------------------------------------------------------ pairing + agreement


def test_pair_clauses_matches_overlapping_same_category_clauses(example):
    gold, model, *_ = example
    gv, mv = pair_clauses(gold, model)
    assert list(gv.model_level) == ["High", "Low", "Medium", NONE]  # C's clause missed
    assert list(mv.gold_level) == ["High", "Low", "Medium", NONE]   # B's uncapped is extra
    e2e = end_to_end_pairs(gv, mv)
    assert len(e2e) == 5
    assert ((e2e.gold_level == NONE) & (e2e.model_level == "High")).sum() == 1


def test_high_risk_metrics_clause_and_contract(example):
    gold, model, gr, mr = example
    gv, mv = pair_clauses(gold, model)
    m = high_risk_metrics(gv, mv, gr, mr)
    # clause: gold High = A, C; model High = A, B-extra -> 1 hit each way
    assert (m["clause_high_gold"], m["clause_high_model"]) == (2, 2)
    assert m["clause_high_recall"] == 0.5 and m["clause_high_precision"] == 0.5
    # contract: gold High {A, C}, model High {A, B}
    assert m["contract_high_recall"] == 0.5 and m["contract_high_precision"] == 0.5
    assert m["contract_high_f1"] == pytest.approx(0.5)


def test_agreement_metrics_and_kappa(example):
    gold, model, gr, mr = example
    gv, mv = pair_clauses(gold, model)
    a = agreement_metrics(gv, mv, gr, mr)
    assert a["clause_pairs_matched"] == 3
    assert a["clause_level_agreement_matched"] == 1.0
    assert a["clause_kappa_matched"] == pytest.approx(1.0)
    assert a["clause_level_agreement_end_to_end"] == pytest.approx(3 / 5)
    assert -1 <= a["clause_kappa_end_to_end"] < 1
    assert a["contracts"] == 4


def test_kappa_matches_hand_computation():
    ref = ["Low", "Low", "High", "High"]
    pred = ["Low", "High", "High", "High"]
    # po = 3/4, pe = (2/4 * 1/4) + (2/4 * 3/4) = 1/2 -> kappa = 0.5
    assert kappa(ref, pred, LEVELS) == pytest.approx(0.5)
    assert math.isnan(kappa(["Low"], ["Low"], LEVELS))  # one class only


def test_confusion_keeps_every_bucket():
    t = confusion(["Low", "High"], ["Low", NONE], BUCKETS)
    assert list(t.index) == BUCKETS and list(t.columns) == BUCKETS
    assert t.loc["High", NONE] == 1 and t.to_numpy().sum() == 2


def test_bootstrap_reports_point_value_inside_interval(example):
    gold, model, gr, mr = example
    gv, mv = pair_clauses(gold, model)
    b = bootstrap(gv, mv, gr, mr, n=50).set_index("metric")
    row = b.loc["clause_level_agreement_end_to_end"]
    assert row.value == pytest.approx(0.6)
    assert row.ci_low <= row.ci_high


def test_disagreements_lists_each_cause(example):
    gold, model, *_ = example
    d = disagreements(*pair_clauses(gold, model))
    assert set(d.cause) == {"gold clause not detected by model", "model clause with no gold span"}


# ------------------------------------------------------------------ sensitivity


def test_clause_set_reproduces_scorer_and_triage(example):
    gold, _, gr, _ = example
    cs = ClauseSet(gold, gr)
    s, lvl = cs.clause_scores(Weights())
    assert list(s) == list(cs.baseline_score)
    assert [LEVELS[i] for i in lvl] == list(cs.baseline_level)
    total, n_high, _ = cs.contract_scores(Weights())
    expect = gr.set_index("contract").triage_score.reindex(cs.contracts).to_numpy()
    assert np.allclose(total, expect)
    assert list(rank_order(total, n_high, cs.contracts)) == list(
        gr.set_index("contract")["rank"].reindex(cs.contracts))


def test_weights_scaled_touches_only_the_named_parameter():
    w = Weights().scaled(f"base:{UNCAPPED}", 0.5)
    assert w.base[UNCAPPED] == BASE[UNCAPPED] * 0.5
    assert w.base[GOV] == BASE[GOV]
    assert Weights().scaled("base:*", 2).base[TFC] == 2 * BASE[TFC]
    assert Weights().scaled("cutoff:high", 1.1).high_cut == pytest.approx(3.85)
    assert Weights().scaled("adj:sole_discretion", 2).adj["sole_discretion"] == 2


def test_edge_cutoffs_flip_a_whole_category_on_a_small_cut(example):
    gold, _, gr, _ = example
    cs = ClauseSet(gold, gr)
    # base 4 = edge cutoff: -10% turns every bare Uncapped Liability clause Medium
    edge = compare_to_baseline(cs, EDGE_CUTOFFS.scaled(f"base:{UNCAPPED}", 0.9), EDGE_CUTOFFS)
    assert (edge["clauses_changed"], edge["moved_down"], edge["high_after"]) == (2, 2, 0)
    # midpoint cutoff 3.5: 4 x 0.9 = 3.6 stays High; 4 x 0.8 = 3.2 does not
    assert compare_to_baseline(cs, Weights().scaled(f"base:{UNCAPPED}", 0.9))[
        "clauses_changed"] == 0
    assert compare_to_baseline(cs, Weights().scaled(f"base:{UNCAPPED}", 0.8))[
        "clauses_changed"] == 2


def _level(score, w: Weights) -> str:
    return "High" if score >= w.high_cut else ("Medium" if score >= w.medium_cut else "Low")


@pytest.mark.parametrize("score", range(7))
def test_midpoint_and_edge_cutoffs_agree_at_rubric_weights(score):
    assert _level(score, Weights()) == _level(score, EDGE_CUTOFFS) == level_for(score)


def test_one_at_a_time_and_joint_run(example):
    gold, _, gr, _ = example
    cs = ClauseSet(gold, gr)
    oat = one_at_a_time(cs, factors=(0.9, 1.1))
    assert set(oat.factor) == {0.9, 1.1}
    assert (oat.clauses_changed >= 0).all()
    unchanged = compare_to_baseline(cs, Weights())
    assert unchanged["clauses_changed"] == 0 and unchanged["top10_overlap"] == 1.0
    s = summarize_joint(joint(cs, 0.1, n=20))
    assert s["draws"] == 20 and 0 <= s["share_draws_any_change"] <= 1
