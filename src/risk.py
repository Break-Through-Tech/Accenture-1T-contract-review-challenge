"""Rule-based clause risk scorer for Task #17.

Implements docs/risk-rubric.md: base points by category, plus the single highest
red-flag adjustment found in the evidence, mapped to Low/Medium/High. Model
confidence never changes the score; it only routes clauses to human review.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from src.keyword_baseline import ANY, near

# Section 1 of the rubric: base risk by clause type
BASE = {
    "Cap On Liability": 1,
    "Uncapped Liability": 4,
    "Governing Law": 0,
    "Anti-Assignment": 2,
    "Change Of Control": 2,
    "Termination For Convenience": 2,
    "Exclusivity": 2,
    "Non-Compete": 2,
    "Renewal Term": 1,
    "Audit Rights": 1,
}

# Score -> level (rubric: 0-1 Low, 2-3 Medium, 4-6 High).
# The cutoffs sit midway between bands, not on a band edge. Every integer score the rubric
# can produce lands in the same level either way, but base points 2 and 4 sit exactly on
# the edge cutoffs, so Task #20 found that any small cut in a weight (or rise in a cutoff)
# moved every clause of that category at once. The midpoints give each band a 0.5 margin.
MEDIUM_CUTOFF = 1.5
HIGH_CUTOFF = 3.5


def level_for(score: float) -> str:
    if score >= HIGH_CUTOFF:
        return "High"
    if score >= MEDIUM_CUTOFF:
        return "Medium"
    return "Low"


@dataclass(frozen=True)
class Adjustment:
    name: str
    points: int
    categories: frozenset[str]
    pattern: str
    why: str
    # Rubric section 2: tie the phrase to the operative right in its sentence or provision.
    # ``context`` must match somewhere in the sentence holding the match; ``exclude`` must
    # not match in the provision (sentence part up to ";") holding it.
    context: str = ""
    exclude: str = ""
    regex: re.Pattern = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        for attr in ("pattern", "context", "exclude"):
            src = getattr(self, attr)
            rx = re.compile(src.replace(" ", r"\s+"), re.IGNORECASE) if src else None
            object.__setattr__(self, "regex" if attr == "pattern" else f"_{attr}_rx", rx)

    def find(self, text: str) -> str | None:
        """Trigger text of the first match whose context passes, whitespace-normalised."""
        pos = 0
        while (m := self.regex.search(text, pos)) is not None:
            # a rejected match is retried one character later, not after its end: a lazy
            # match that starts in an earlier provision can hide a valid one inside it
            pos = m.start() + 1
            if self._context_rx and not self._context_rx.search(
                    _around(text, m.start(), m.end(), SENTENCE_END)):
                continue
            if self._exclude_rx and self._exclude_rx.search(
                    _around(text, m.start(), m.end(), PROVISION_END)):
                continue
            return " ".join(m.group(0).split())
        return None


# A sentence ends at . ! ? before a capital, digit or bracket; a provision also at ";"
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-Z0-9])|\n\s*\n")
PROVISION_END = re.compile(SENTENCE_END.pattern + r"|(?<=;)\s+")


def _around(text: str, start: int, end: int, boundary: re.Pattern) -> str:
    """The sentence (or provision) of ``text`` containing ``text[start:end]``."""
    lo, hi = 0, len(text)
    for b in boundary.finditer(text):
        if b.end() <= start:
            lo = b.end()
        elif b.start() >= end:
            hi = b.start()
            break
    return text[lo:hi]


TERMINATE = r"terminat(e|ion|ing)"
MAY = r"(may|can|shall have the right to|is entitled to|reserves the right to)"
# "may, at its option, terminate", "may at any time terminate"
MAY_ADVERB = rf"{MAY},? (at (its|their) (sole )?(option|election|discretion),? |at any time,? )?"
CONVENIENCE = (r"(without cause|for (its |their )?convenience|for any (or no )?reason|for no reason"
               r"|at any time|at (its|their|the) (sole )?(option|discretion|election))")
# "immediately" as timing of the termination, not "in the 12 months immediately prior"
IMMEDIATE = (r"immediately(?! (prior|before|after|following|preceding|thereafter))"
             r"|immediate effect|without (prior |any )?notice")
# A termination that depends on a condition or the other party's fault is not for convenience
FOR_CAUSE = (r"\bif\b|\bin the event\b|\bshould\b|\bupon the occurrence\b|\bin case\b"
             r"|\b(for|with) cause\b")
FOR_CAUSE_BROAD = FOR_CAUSE + r"|\bbreach|\bdefault|\binsolven|\bbankrupt|\bfail(s|ed|ure)?\b"
MUTUAL = (r"\bmutual|\bby (written )?agreement\b|\bagreement of (both|the) parties"
          r"|\bconsent of (both|the) parties")

# Section 2 of the rubric: red flags. Only the highest one that matches counts.
ADJUSTMENTS: tuple[Adjustment, ...] = (
    Adjustment(
        "liability_carve_out", 2,
        frozenset({"Uncapped Liability", "Cap On Liability"}),
        rf"unlimited liability|liability{ANY}{{0,40}}?unlimited"
        rf"|nothing{ANY}{{0,120}}?(shall|will) (limit|exclude|restrict)"
        rf"|shall not apply to{ANY}{{0,80}}?(fraud|gross negligence|willful|indemnif)",
        "Removes a liability limit for a stated claim or makes liability unlimited.",
    ),
    Adjustment(
        "immediate_termination", 2,
        frozenset({"Termination For Convenience"}),
        near(rf"{MAY_ADVERB}{TERMINATE}", IMMEDIATE, 80),
        "Termination for convenience with no notice or immediate effect.",
        exclude=f"{FOR_CAUSE_BROAD}|{MUTUAL}",
    ),
    Adjustment(
        "renewal_no_opt_out", 2,
        frozenset({"Renewal Term"}),
        near(r"automatic(ally)? renew", r"(may not|shall not|cannot|can not) (be )?(cancel|terminat|opt)", 150),
        "Automatic renewal that expressly bars cancelling before renewal.",
    ),
    Adjustment(
        "sole_discretion", 1,
        frozenset({"Anti-Assignment", "Change Of Control", "Termination For Convenience"}),
        r"sole (and absolute )?discretion",
        "A party decides in its sole discretion on assignment, change of control or termination.",
        context=r"assign|transfer|control|merger|acqui|terminat",
    ),
    Adjustment(
        "active_termination_right", 1,
        frozenset({"Termination For Convenience"}),
        rf"{MAY_ADVERB}{TERMINATE}{ANY}{{0,150}}?{CONVENIENCE}"
        rf"|{MAY},? (at any time|at (its|their) (sole )?(option|election|discretion)),? {TERMINATE}"
        rf"|(may|can) be terminated{ANY}{{0,150}}?{CONVENIENCE}",
        "An active right to terminate without cause or for convenience.",
        exclude=f"{FOR_CAUSE}|{MUTUAL}",
    ),
    Adjustment(
        "audit_without_notice", 1,
        frozenset({"Audit Rights"}),
        r"without (prior |advance |any )?notice",
        "Audit access without prior notice.",
    ),
)

# ------------------------------------------------------------------ clause scoring

REVIEW_MARGIN = 0.10  # rubric section 4


@dataclass(frozen=True)
class ClauseRisk:
    """Scorer output for one clause (rubric "Scorer handoff")."""

    category: str
    source: str
    base_points: int | None
    adjustment: str | None
    adjustment_points: int
    trigger_text: str
    score: int | None
    level: str | None
    needs_review: bool
    review_reasons: tuple[str, ...]
    rationale: str


def _finite_unit(x) -> bool:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and 0.0 <= x <= 1.0


def review_boundary(threshold: float) -> float:
    return round(float(threshold) + REVIEW_MARGIN * (1 - float(threshold)), 6)


def matching_adjustments(category: str, text: str) -> list[tuple[Adjustment, str]]:
    """Every red flag for this category that ``text`` supports, with its trigger text.

    Task #20's sensitivity analysis needs all of them, not just the best one, because
    changing the adjustment weights can change which one is highest.
    """
    out = []
    for adj in ADJUSTMENTS:
        if category not in adj.categories:
            continue
        trigger = adj.find(text)
        if trigger is not None:
            out.append((adj, trigger))
    return out


def best_adjustment(category: str, text: str) -> tuple[Adjustment | None, str]:
    """Highest-point red flag for this category that matches ``text`` (ties: rubric order)."""
    best, trigger = None, ""
    for adj, t in matching_adjustments(category, text):
        if best is None or adj.points > best.points:
            best, trigger = adj, t
    return best, trigger


def score_clause(
    category: str,
    evidence: str,
    confidence: float | None = None,
    *,
    threshold: float | None = None,
    source: str = "model",
) -> ClauseRisk:
    """Score one clause with the Task #16 rubric.

    ``source`` is "model" or "cuad". Model clauses need ``confidence`` and the frozen
    category ``threshold`` for the confidence check; CUAD annotations skip it.
    Confidence never changes the score, only whether the clause goes to review.
    """
    reasons: list[str] = []
    text = evidence or ""
    if category not in BASE or not text.strip():
        why = "unknown category" if category not in BASE else "empty evidence"
        return ClauseRisk(category, source, None, None, 0, "", None, None, True, (why,),
                          f"{category}: not scored ({why}); needs human review.")

    base = BASE[category]
    adj, trigger = best_adjustment(category, text)
    points = adj.points if adj else 0
    score = base + points
    level = level_for(score)

    if level == "High":
        reasons.append("High risk")
    if source != "cuad":
        if not (_finite_unit(confidence) and _finite_unit(threshold)):
            reasons.append("missing or invalid confidence/threshold")
        elif float(confidence) < review_boundary(threshold):
            reasons.append(
                f"low confidence ({float(confidence):.3f} < boundary {review_boundary(threshold):.3f})"
            )

    parts = [f"{category} base {base}"]
    if adj:
        parts.append(f'+{points} {adj.name} ("{trigger[:120]}"): {adj.why}')
    else:
        parts.append("no red flag found")
    rationale = f"{'; '.join(parts)}. Total {score} = {level}."
    if reasons:
        rationale += f" Review: {', '.join(reasons)}."
    return ClauseRisk(category, source, base, adj.name if adj else None, points, trigger,
                      score, level, bool(reasons), tuple(reasons), rationale)
