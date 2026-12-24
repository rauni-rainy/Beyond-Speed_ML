"""Two supervised tasks with one time-aware feature matrix."""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .data import KEY, MIN_VALID, PREFIX, RUN, adjacent, eligible

FEATURES = (
    "multiplication", "hard", "false_proposal", "mult_hard", "mult_false",
    "hard_false", "mult_hard_false", "prefix_error_log_odds", "log_median_ms",
    "log_time_iqr", "unusable_fraction", "previous_available", "previous_hard",
    "previous_false", "previous_error", "previous_log_relative_ms",
)
WIDTH = {"item": 7, "combined": 11, "sequence": len(FEATURES)}
L2 = 10.0


@dataclass
class Design:
    labels: pd.DataFrame
    x: np.ndarray
    baseline: np.ndarray

    @property
    def people(self):
        return self.labels.subject.to_numpy(dtype=str)

    @property
    def errors(self):
        return self.labels.error.to_numpy(dtype=int)

    @property
    def times(self):
        return self.labels.ms.to_numpy(dtype=float)


def design(trials, study):
    """Sequential one-step forecasts. Never include the current response."""
    rows = eligible(trials.loc[trials.study == study])
    features, baseline, labels = [], [], []
    for _, group in rows.groupby(RUN, sort=False):
        warm = group[group.role == "calibration"]
        if len(warm) < MIN_VALID or warm.ordinal.max() > PREFIX:
            raise ValueError("Invalid calibration window")
        median = float(warm.ms.median())
        log_times = np.log(warm.ms.to_numpy(dtype=float))
        q1, q3 = np.quantile(log_times, [0.25, 0.75])
        n, mistakes = len(warm), int(warm.error.sum())
        log_odds = math.log((mistakes + 0.5) / (n - mistakes + 0.5))
        history = [log_odds, math.log(median), q3 - q1, 1 - n / PREFIX]
        previous = None
        for r in group.itertuples(index=False):
            if r.role == "target":
                if r.ordinal <= PREFIX:
                    raise ValueError("Target overlaps calibration")
                m, h, f = int(r.task == "Mult"), r.hard, r.false_proposal
                item = [m, h, f, m*h, m*f, h*f, m*h*f]
                prior = [0] * 5
                if adjacent(previous, r):
                    prior = [1, previous.hard, previous.false_proposal, previous.error,
                             math.log(previous.ms / median)]
                features.append(item + history + prior)
                baseline.append([(mistakes + 0.5) / (n + 1), median])
                labels.append([getattr(r, k) for k in KEY + ["error", "ms"]])
            previous = r
    return Design(pd.DataFrame(labels, columns=KEY + ["error", "ms"]),
                  np.asarray(features, dtype=float), np.asarray(baseline))


def sigmoid(logits):
    return np.exp(-np.logaddexp(0.0, -logits))


def standardize(x, mean, scale):
    return np.column_stack([np.ones(len(x)), (x - mean) / scale])


def fit(x, errors, times, strength=L2):
    """Fit penalized logistic regression by Newton steps and ridge by linear solve."""
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-10] = 1
    z = standardize(x, mean, scale)
    penalty = strength * np.eye(z.shape[1])
    penalty[0, 0] = 0  # Leave the intercept free in both models.
    beta = np.zeros(z.shape[1])
    for _ in range(60):
        p = sigmoid(z @ beta)
        gradient = z.T @ (p - errors) + penalty @ beta
        hessian = z.T @ ((p * (1 - p))[:, None] * z) + penalty
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    else:
        raise RuntimeError("Logistic fit did not converge")
    theta = np.linalg.solve(z.T @ z + penalty, z.T @ np.log(times))
    return dict(features=list(FEATURES[:x.shape[1]]), mean=mean.tolist(), scale=scale.tolist(),
                logistic=beta.tolist(), ridge=theta.tolist())


def predict(x, weights):
    if list(FEATURES[:x.shape[1]]) != weights["features"]:
        raise ValueError("Unexpected feature order or width")
    z = standardize(x, weights["mean"], weights["scale"])
    return np.column_stack([sigmoid(z @ weights["logistic"]), np.exp(z @ weights["ridge"])])
