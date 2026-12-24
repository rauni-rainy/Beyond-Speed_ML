"""Descriptive analyses deliberately kept separate from the prediction task."""
import sqlite3
from contextlib import closing

import pandas as pd

from .data import ADULT, DATA, ROOT, RUN, eligible

BANDS = ["zap", "rush", "pace", "crawl", "freeze"]


def duel_tables():
    rows = pd.read_csv(DATA / "duels.csv")
    if rows.duplicated(["duel_id", "side"]).any() or (rows[BANDS] < 0).any().any():
        raise ValueError("Duplicate side or negative count")
    if not rows[BANDS].sum(axis=1).eq(rows.score).all() or (rows.score <= 0).any():
        raise ValueError("Inconsistent score")
    rows["fast_share"] = (rows.zap + rows.rush) / rows.score
    pooled = rows.groupby("side")[BANDS + ["score"]].sum()
    pooled["fast_share"] = (pooled.zap + pooled.rush) / pooled.score
    pairs = rows.pivot(index="duel_id", columns="side", values="fast_share")
    if set(pairs.columns) != {"left", "right"} or pairs.isna().any().any():
        raise ValueError("Incomplete duel")
    return rows, pooled, pairs


def switches(trials):
    """Correct adult pairs that switch study-defined difficulty."""
    x = eligible(trials.loc[trials.study == ADULT]).copy()
    fields = ["source_line", "ordinal", "hard", "error", "ms"]
    prev = x.groupby(RUN)[fields].shift()
    mask = (x.source_line.eq(prev.source_line + 1) & x.ordinal.eq(prev.ordinal + 1)
            & x.hard.ne(prev.hard) & x.error.eq(0) & prev.error.eq(0))
    x["previous_ms"] = prev.ms
    x["gap_ms"] = (x.ms - prev.ms).abs()
    return x.loc[mask, RUN + ["source_line", "previous_ms", "ms", "gap_ms"]]


def post_error(trials):
    query = (ROOT / "sql" / "post_error.sql").read_text(encoding="utf8")
    with closing(sqlite3.connect(":memory:")) as db:
        trials.to_sql("trials", db, index=False)
        db.execute("CREATE INDEX positions ON trials (study,source_file,ordinal)")
        by_run = pd.read_sql_query(query, db)
    # Weight eligible checks equally within each child, then weight children equally.
    weighted = by_run.delta_ms * by_run.matched_checks
    person = weighted.groupby(by_run.subject).sum() / by_run.groupby("subject").matched_checks.sum()
    return by_run, person.rename("delta_ms")


def describe(trials):
    rows, pooled, pairs = duel_tables()
    gaps = switches(trials)
    by_run, delta = post_error(trials)
    both = by_run.pivot(index="subject", columns="run", values="delta_ms").dropna()
    checks = dict(n_adult_pairs=len(gaps), n_adults=gaps.subject.nunique(),
                  children=len(delta), post_error_checks=int(by_run.matched_checks.sum()),
                  ms_change=float(delta.mean()), slower=int((delta > 0).sum()),
                  faster=int((delta < 0).sum()), n_both=len(both),
                  opposite_signs=int((both[1] * both[2] < 0).sum()))
    for threshold in (1, 10, 50, 100):
        counts = gaps[gaps.gap_ms <= threshold].subject.value_counts()
        checks[f"within_{threshold}ms"] = dict(pairs=int(counts.sum()),
                                              people_at_least_twice=int((counts >= 2).sum()))
    return dict(matiks={"pooled": pooled.to_dict("index"),
                        "opponent_led": pairs.index[pairs.right > pairs.left].tolist(),
                        "duels": len(pairs), "correct": int(rows.score.sum())}, checks=checks)
