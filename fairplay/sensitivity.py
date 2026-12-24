"""Human-only diagnostic for how an unusual-speed rule behaves under transfer."""
from math import ceil

import numpy as np
import pandas as pd

from .data import ADULT, SCHOOL
from .evaluation import assign_folds
from .model import design, fit, predict


def upper_rank(values, alpha=0.10):
    """One-sided split-conformal order statistic with a finite-sample correction."""
    if not 0 < alpha < 1 or not len(values):
        raise ValueError("Need calibration people and 0 < alpha < 1")
    rank = ceil((len(values) + 1) * (1 - alpha))
    return float(np.sort(values)[rank - 1]) if rank <= len(values) else float("inf")


def stress_test(trials):
    """Reuse the fold assignments, refitting a separate model on folds 1–3 only."""
    school, adults = design(trials, SCHOOL), design(trials, ADULT)
    folds = assign_folds(school.people)
    train = folds <= 3
    params = fit(school.x[train], school.errors[train], school.times[train])

    def scores(sample, mask):
        expected_ms = predict(sample.x[mask], params)[:, 1]
        residual = np.log(expected_ms / sample.times[mask])
        return pd.Series(residual).groupby(sample.people[mask]).mean()

    calibration = scores(school, folds == 4)
    cutoff = upper_rank(calibration)
    rows = []
    for name, values in [("School holdout", scores(school, folds == 5)),
                         ("Adult transfer", scores(adults, np.ones(len(adults.x), dtype=bool)))]:
        flagged = values > cutoff
        rows.append(dict(cohort=name, people=len(values), outside=int(flagged.sum()),
                         fraction=float(flagged.mean()), cutoff=cutoff))
    return pd.DataFrame(rows)
