"""Task #20: risk validation and sensitivity analysis.

Reference labels
----------------
The plan was to compare the scorer with the advisor's hand-ranked clauses (Task #16/#24).
Those rankings were never collected, so the reference here is the **same rubric applied to
CUAD's gold clause spans**. That makes the agreement numbers a measure of how faithfully the
end-to-end pipeline (model detection + excerpting + scoring) reproduces what the rubric says
about the expert-annotated clauses. It says nothing about whether the rubric itself matches
legal judgment. That question needs advisor labels and stays open.

Three parts:

1. Agreement (gold-span risk vs model-register risk): Spearman correlation of contract triage
   scores, confusion matrices and Cohen's kappa for clause and contract risk buckets.
2. Triage metrics: High-risk recall and precision, at clause and contract level, with
   contract-level bootstrap intervals.
3. Sensitivity: scale each signal weight (base points, red-flag points), the Medium/High
   cutoffs and the triage weights by 0.8-1.2, one at a time and all at once, and count how
   many clauses change bucket and how much the contract ranking moves.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.risk import ADJUSTMENTS, BASE, HIGH_CUTOFF, MEDIUM_CUTOFF, matching_adjustments
from src.triage import LEVEL_WEIGHT, MISSING_CAP_POINTS, scoring_text

NONE = "None"  # no clause on that side (not detected / not a gold clause)
LEVELS = ["Low", "Medium", "High"]
BUCKETS = [NONE, *LEVELS]  # ordinal order for weighted kappa
CATEGORIES = list(BASE)
ADJ_NAMES = [a.name for a in ADJUSTMENTS]
FACTORS = (0.8, 0.9, 1.1, 1.2)


# ------------------------------------------------------------------ clause pairing


def _scorable(scored: pd.DataFrame) -> pd.DataFrame:
    return scored[scored.risk_score.notna()].reset_index(drop=True)


def _worst_overlap(row, others: dict) -> pd.Series | None:
    """Highest-scoring clause on the other side, same contract + category, overlapping ``row``."""
    g = others.get((row.contract, row.category))
    if g is None:
        return None
    hit = g[(g.start < row.end) & (g.end > row.start)]
    if hit.empty:
        return None
    return hit.loc[hit.risk_score.astype(int).idxmax()]


def _view(side: pd.DataFrame, other: pd.DataFrame, me: str, them: str) -> pd.DataFrame:
    """One row per clause on ``side`` with the worst overlapping clause on ``other``."""
    by = {k: g for k, g in other.groupby(["contract", "category"])}
    rows = []
    for r in side.itertuples(index=False):
        o = _worst_overlap(r, by)
        rows.append({
            "contract": r.contract, "category": r.category,
            f"{me}_clause_id": r.clause_id, f"{me}_start": r.start, f"{me}_end": r.end,
            f"{me}_level": r.risk_level, f"{me}_score": int(r.risk_score),
            f"{me}_adjustment": r.adjustment, f"{me}_trigger": r.trigger_text,
            f"{them}_clause_id": None if o is None else o.clause_id,
            f"{them}_level": NONE if o is None else o.risk_level,
            f"{them}_score": np.nan if o is None else int(o.risk_score),
            f"{them}_adjustment": "" if o is None else o.adjustment,
            f"{them}_trigger": "" if o is None else o.trigger_text,
        })
    return pd.DataFrame(rows)


def pair_clauses(gold: pd.DataFrame, model: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(gold_view, model_view).

    gold_view: one row per gold clause with the worst overlapping same-category model clause
    (``model_level`` = "None" when the model missed it). Used for recall.
    model_view: one row per model clause with the worst overlapping gold clause
    (``gold_level`` = "None" for a model clause with no gold counterpart). Used for precision.
    """
    g, m = _scorable(gold), _scorable(model)
    return _view(g, m, "gold", "model"), _view(m, g, "model", "gold")


def end_to_end_pairs(gold_view: pd.DataFrame, model_view: pd.DataFrame) -> pd.DataFrame:
    """Every gold clause (detected or not) plus every model clause with no gold counterpart."""
    extra = model_view[model_view.gold_level == NONE]
    return pd.concat([
        gold_view[["contract", "category", "gold_level", "model_level"]],
        extra[["contract", "category", "gold_level", "model_level"]],
    ], ignore_index=True)


# ------------------------------------------------------------------ agreement metrics


def confusion(ref, pred, labels) -> pd.DataFrame:
    """Rows = reference (gold-span) bucket, columns = model bucket."""
    t = pd.crosstab(pd.Categorical(ref, labels), pd.Categorical(pred, labels), dropna=False)
    t.index.name, t.columns.name = "gold", "model"
    return t


def kappa(ref, pred, labels, weights=None) -> float:
    ref, pred = list(ref), list(pred)
    if len(set(ref) | set(pred)) < 2:  # degenerate (e.g. tiny bootstrap sample)
        return float("nan")
    return float(cohen_kappa_score(ref, pred, labels=labels, weights=weights))


def _ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def high_risk_metrics(gold_view, model_view, gold_rank, model_rank) -> dict:
    """High-risk recall and precision at clause and contract level (gold spans = reference)."""
    g_high = gold_view.gold_level == "High"
    m_high = model_view.model_level == "High"
    gc = set(gold_rank.loc[gold_rank.n_high > 0, "contract"])
    mc = set(model_rank.loc[model_rank.n_high > 0, "contract"])
    out = {
        "clause_high_gold": int(g_high.sum()),
        "clause_high_model": int(m_high.sum()),
        "clause_high_recall": _ratio(int((g_high & (gold_view.model_level == "High")).sum()),
                                     int(g_high.sum())),
        "clause_high_precision": _ratio(int((m_high & (model_view.gold_level == "High")).sum()),
                                        int(m_high.sum())),
        "contract_high_gold": len(gc),
        "contract_high_model": len(mc),
        "contract_high_recall": _ratio(len(gc & mc), len(gc)),
        "contract_high_precision": _ratio(len(gc & mc), len(mc)),
    }
    for k in (10, 20):  # a reviewer opening the model's top k: how many gold-High contracts?
        top = set(model_rank.nsmallest(k, "rank").contract)
        out[f"contract_high_recall_at_{k}"] = _ratio(len(gc & top), len(gc))
    for name in ("clause", "contract"):
        p, r = out[f"{name}_high_precision"], out[f"{name}_high_recall"]
        out[f"{name}_high_f1"] = 2 * p * r / (p + r) if p + r else float("nan")
    return out


def agreement_metrics(gold_view, model_view, gold_rank, model_rank) -> dict:
    """All headline agreement numbers for one (possibly resampled) set of contracts."""
    matched = gold_view[gold_view.model_level != NONE]
    e2e = end_to_end_pairs(gold_view, model_view)
    ranks = gold_rank[["contract", "triage_score", "worst_level"]].merge(
        model_rank[["contract", "triage_score", "worst_level"]], on="contract",
        suffixes=("_gold", "_model"))
    out = {
        "contracts": len(ranks),
        "spearman_triage_score": float(ranks.triage_score_gold.corr(
            ranks.triage_score_model, method="spearman")),
        "clause_pairs_matched": len(matched),
        "clause_level_agreement_matched": float((matched.gold_level == matched.model_level).mean()),
        "clause_kappa_matched": kappa(matched.gold_level, matched.model_level, LEVELS),
        "clause_kappa_matched_linear": kappa(matched.gold_level, matched.model_level, LEVELS,
                                             "linear"),
        "clause_pairs_end_to_end": len(e2e),
        "clause_level_agreement_end_to_end": float((e2e.gold_level == e2e.model_level).mean()),
        "clause_kappa_end_to_end": kappa(e2e.gold_level, e2e.model_level, BUCKETS),
        "clause_kappa_end_to_end_linear": kappa(e2e.gold_level, e2e.model_level, BUCKETS,
                                                "linear"),
        "contract_worst_level_agreement": float(
            (ranks.worst_level_gold == ranks.worst_level_model).mean()),
        "contract_kappa_worst_level": kappa(ranks.worst_level_gold, ranks.worst_level_model,
                                            BUCKETS),
        "contract_kappa_worst_level_linear": kappa(ranks.worst_level_gold,
                                                   ranks.worst_level_model, BUCKETS, "linear"),
    }
    out.update(high_risk_metrics(gold_view, model_view, gold_rank, model_rank))
    return out


def bootstrap(gold_view, model_view, gold_rank, model_rank, n=1000, seed=0,
              alpha=0.05) -> pd.DataFrame:
    """Percentile intervals from resampling contracts with replacement.

    Clauses of one contract are not independent, so the contract is the resampling unit.
    """
    rng = np.random.default_rng(seed)
    contracts = np.array(sorted(gold_rank.contract))
    frames = {"gv": gold_view.reset_index(drop=True), "mv": model_view.reset_index(drop=True),
              "gr": gold_rank.reset_index(drop=True), "mr": model_rank.reset_index(drop=True)}
    rows_of = {k: df.groupby("contract").indices for k, df in frames.items()}
    no_rows = np.array([], dtype=int)
    point = agreement_metrics(gold_view, model_view, gold_rank, model_rank)
    draws = []
    for _ in range(n):
        sample = rng.choice(len(contracts), size=len(contracts), replace=True)
        dfs = {}
        for key, df in frames.items():
            idx = [rows_of[key].get(contracts[c], no_rows) for c in sample]
            # relabel so a contract drawn twice counts as two contracts
            labels = np.repeat([f"{contracts[c]}#{i}" for i, c in enumerate(sample)],
                               [len(x) for x in idx])
            dfs[key] = df.iloc[np.concatenate(idx)].assign(contract=labels)
        # ranks inside the resample for recall@k
        mr = dfs["mr"].sort_values("rank").reset_index(drop=True)
        mr["rank"] = np.arange(1, len(mr) + 1)
        draws.append(agreement_metrics(dfs["gv"], dfs["mv"], dfs["gr"], mr))
    d = pd.DataFrame(draws)
    rows = []
    for k, v in point.items():
        col = d[k].dropna() if k in d else pd.Series(dtype=float)
        rows.append({"metric": k, "value": v,
                     "ci_low": col.quantile(alpha / 2) if len(col) else np.nan,
                     "ci_high": col.quantile(1 - alpha / 2) if len(col) else np.nan})
    return pd.DataFrame(rows)


def per_category_agreement(gold_view: pd.DataFrame, model_view: pd.DataFrame) -> pd.DataFrame:
    """Recall-side and precision-side agreement by category."""
    rows = []
    for cat in CATEGORIES:
        gv = gold_view[gold_view.category == cat]
        mv = model_view[model_view.category == cat]
        matched = gv[gv.model_level != NONE]
        rows.append({
            "category": cat,
            "gold_clauses": len(gv), "model_clauses": len(mv),
            "detected": len(matched),
            "level_agreement_matched": (matched.gold_level == matched.model_level).mean()
            if len(matched) else np.nan,
            "model_higher": (matched.model_score > matched.gold_score).sum(),
            "model_lower": (matched.model_score < matched.gold_score).sum(),
            "gold_high": int((gv.gold_level == "High").sum()),
            "model_high": int((mv.model_level == "High").sum()),
            "model_high_confirmed": int(((mv.model_level == "High")
                                         & (mv.gold_level == "High")).sum()),
        })
    return pd.DataFrame(rows)


def disagreements(gold_view: pd.DataFrame, model_view: pd.DataFrame) -> pd.DataFrame:
    """Every clause where the two sources disagree, with a cause, for manual review."""
    gv = gold_view
    matched_diff = gv[(gv.model_level != NONE) & (gv.model_level != gv.gold_level)].assign(
        cause=lambda d: np.where(d.model_adjustment != d.gold_adjustment,
                                 "different red flag", "same red flag, different base"))
    missed = gv[gv.model_level == NONE].assign(cause="gold clause not detected by model")
    extra = model_view[model_view.gold_level == NONE].assign(cause="model clause with no gold span")
    cols = ["cause", "contract", "category", "gold_level", "model_level", "gold_adjustment",
            "model_adjustment", "gold_trigger", "model_trigger", "gold_clause_id",
            "model_clause_id"]
    out = pd.concat([matched_diff, missed, extra], ignore_index=True).reindex(columns=cols)
    order = {"High": 0, "Medium": 1, "Low": 2, NONE: 3}
    out["_k"] = np.minimum(out.gold_level.map(order), out.model_level.map(order))
    return out.sort_values(["_k", "cause", "category", "contract"]).drop(columns="_k")


# ------------------------------------------------------------------ sensitivity


@dataclass(frozen=True)
class Weights:
    """Every tunable number in the rubric + triage formula."""

    base: dict = field(default_factory=lambda: dict(BASE))
    adj: dict = field(default_factory=lambda: {a.name: float(a.points) for a in ADJUSTMENTS})
    medium_cut: float = MEDIUM_CUTOFF
    high_cut: float = HIGH_CUTOFF
    high_weight: float = LEVEL_WEIGHT["High"]
    missing_cap: float = MISSING_CAP_POINTS

    def scaled(self, param: str, factor: float) -> Weights:
        kind, _, name = param.partition(":")
        if kind == "base":
            keys = CATEGORIES if name == "*" else [name]
            return replace(self, base={k: v * (factor if k in keys else 1)
                                       for k, v in self.base.items()})
        if kind == "adj":
            keys = ADJ_NAMES if name == "*" else [name]
            return replace(self, adj={k: v * (factor if k in keys else 1)
                                      for k, v in self.adj.items()})
        attr = {"cutoff:medium": "medium_cut", "cutoff:high": "high_cut",
                "triage:high_weight": "high_weight", "triage:missing_cap": "missing_cap"}[param]
        return replace(self, **{attr: getattr(self, attr) * factor})


PARAMS = ([f"base:{c}" for c in CATEGORIES] + [f"adj:{a}" for a in ADJ_NAMES]
          + ["base:*", "adj:*", "cutoff:medium", "cutoff:high",
             "triage:high_weight", "triage:missing_cap"])
JOINT_PARAMS = [p for p in PARAMS if not p.endswith(":*")]


class ClauseSet:
    """Clauses of one source as arrays, re-scorable under any ``Weights`` in microseconds."""

    def __init__(self, scored: pd.DataFrame, ranked: pd.DataFrame):
        s = _scorable(scored)
        self.n = len(s)
        self.cat = np.array([CATEGORIES.index(c) for c in s.category])
        self.flags = np.zeros((self.n, len(ADJ_NAMES)), dtype=bool)
        for i, row in enumerate(s.to_dict("records")):
            for adj, _ in matching_adjustments(row["category"], scoring_text(row)):
                self.flags[i, ADJ_NAMES.index(adj.name)] = True
        self.contracts = np.array(sorted(ranked.contract))
        cidx = {c: i for i, c in enumerate(self.contracts)}
        self.contract = np.array([cidx[c] for c in s.contract], dtype=int)
        self.group = self.contract * len(CATEGORIES) + self.cat  # contract x category
        cap = ranked.set_index("contract").missing_cap_points.reindex(self.contracts)
        self.has_cap_penalty = (cap.to_numpy() > 0).astype(float)
        self.baseline_score = s.risk_score.astype(int).to_numpy()
        self.baseline_level = s.risk_level.to_numpy()

    def clause_scores(self, w: Weights) -> tuple[np.ndarray, np.ndarray]:
        """(score, level index 0=Low 1=Medium 2=High) for every clause."""
        base = np.array([w.base[c] for c in CATEGORIES])[self.cat]
        adj = np.array([w.adj[a] for a in ADJ_NAMES])
        bonus = np.where(self.flags, adj, 0.0).max(axis=1, initial=0.0)
        score = np.round(base + bonus, 9)
        level = np.where(score >= w.high_cut, 2, np.where(score >= w.medium_cut, 1, 0))
        return score, level

    def contract_scores(self, w: Weights, score=None, level=None):
        """(triage score, n_high, worst level index or -1) per contract, as in src.triage."""
        if score is None:
            score, level = self.clause_scores(w)
        lw = np.array([LEVEL_WEIGHT["Low"], LEVEL_WEIGHT["Medium"], w.high_weight])[level]
        per_group = np.full(len(self.contracts) * len(CATEGORIES), 0.0)
        np.maximum.at(per_group, self.group, score * lw)  # worst clause per category
        total = per_group.reshape(len(self.contracts), -1).sum(axis=1)
        total = np.round(total + self.has_cap_penalty * w.missing_cap, 9)
        n_high = np.bincount(self.contract, weights=level == 2,
                             minlength=len(self.contracts)).astype(int)
        worst = np.full(len(self.contracts), -1)
        np.maximum.at(worst, self.contract, level)
        return total, n_high, worst


def rank_order(total: np.ndarray, n_high: np.ndarray, names: np.ndarray) -> np.ndarray:
    """1-based rank per contract: score desc, n_high desc, name asc (as src.triage)."""
    order = np.lexsort((names, -n_high, -total))
    rank = np.empty(len(total), dtype=int)
    rank[order] = np.arange(1, len(total) + 1)
    return rank


def _spearman(a, b) -> float:
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def compare_to_baseline(cs: ClauseSet, w: Weights, base_w: Weights | None = None) -> dict:
    """How much a weight change moves clause buckets and the contract ranking."""
    base_w = base_w or Weights()
    s0, l0 = cs.clause_scores(base_w)
    s1, l1 = cs.clause_scores(w)
    t0, h0, wl0 = cs.contract_scores(base_w, s0, l0)
    t1, h1, wl1 = cs.contract_scores(w, s1, l1)
    r0, r1 = rank_order(t0, h0, cs.contracts), rank_order(t1, h1, cs.contracts)
    k = min(10, len(r0))
    top0, top1 = set(np.argsort(r0)[:k]), set(np.argsort(r1)[:k])
    changed = l0 != l1
    return {
        "clauses": cs.n,
        "clauses_changed": int(changed.sum()),
        "pct_changed": float(changed.mean()),
        "moved_up": int((l1 > l0).sum()),
        "moved_down": int((l1 < l0).sum()),
        "high_before": int((l0 == 2).sum()),
        "high_after": int((l1 == 2).sum()),
        "medium_high_boundary_crossings": int((((l0 == 2) | (l1 == 2)) & changed).sum()),
        "contracts_worst_level_changed": int((wl0 != wl1).sum()),
        "contract_spearman_vs_baseline": _spearman(t0, t1),
        "top10_overlap": len(top0 & top1) / k,
        "mean_abs_rank_change": float(np.abs(r0 - r1).mean()),
    }


EDGE_CUTOFFS = Weights(medium_cut=2.0, high_cut=4.0)  # cutoffs on the band edges (pre Task #20)


def one_at_a_time(cs: ClauseSet, factors=FACTORS, params=PARAMS,
                  base: Weights | None = None) -> pd.DataFrame:
    base = base or Weights()
    rows = []
    for p in params:
        for f in factors:
            rows.append({"param": p, "factor": f,
                         **compare_to_baseline(cs, base.scaled(p, f), base)})
    return pd.DataFrame(rows)


def joint(cs: ClauseSet, spread: float, n=2000, seed=0, params=JOINT_PARAMS,
          base: Weights | None = None) -> pd.DataFrame:
    """Every weight scaled by its own factor ~ U[1 - spread, 1 + spread] in each draw."""
    base = base or Weights()
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        w = base
        for p in params:
            w = w.scaled(p, rng.uniform(1 - spread, 1 + spread))
        rows.append(compare_to_baseline(cs, w, base))
    return pd.DataFrame(rows)


def summarize_joint(draws: pd.DataFrame) -> dict:
    c = draws.clauses_changed
    return {
        "draws": len(draws),
        "clauses_changed_mean": float(c.mean()),
        "clauses_changed_median": float(c.median()),
        "clauses_changed_p95": float(c.quantile(0.95)),
        "clauses_changed_max": int(c.max()),
        "pct_changed_mean": float(draws.pct_changed.mean()),
        "share_draws_any_change": float((c > 0).mean()),
        "share_draws_high_boundary_crossed": float(
            (draws.medium_high_boundary_crossings > 0).mean()),
        "high_boundary_crossings_mean": float(draws.medium_high_boundary_crossings.mean()),
        "contracts_worst_level_changed_mean": float(draws.contracts_worst_level_changed.mean()),
        "spearman_median": float(draws.contract_spearman_vs_baseline.median()),
        "spearman_p05": float(draws.contract_spearman_vs_baseline.quantile(0.05)),
        "top10_overlap_median": float(draws.top10_overlap.median()),
        "top10_overlap_p05": float(draws.top10_overlap.quantile(0.05)),
        "mean_abs_rank_change_mean": float(draws.mean_abs_rank_change.mean()),
    }
