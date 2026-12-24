"""Group-aware evaluation, external transfer and paired uncertainty."""
import numpy as np
import pandas as pd

from .data import ADULT, SCHOOL
from .model import WIDTH, design, fit, predict

SEED = 20261224


def assign_folds(people, n=5):
    order = np.random.default_rng(SEED).permutation(np.unique(people))
    mapping = {p: i % n + 1 for i, p in enumerate(order)}
    return np.array([mapping[p] for p in people])


def auroc(y, scores):
    """Probability a random error outranks a correct response, half credit for ties."""
    neg, pos = np.sort(scores[y == 0]), scores[y == 1]
    if not len(pos) or not len(neg):
        raise ValueError("AUROC requires both response classes")
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    return float((lo + hi).mean() / (2 * len(neg)))


def metrics(y, times, predictions):
    p, duration = predictions.T
    return dict(mae_ms=float(np.abs(times - duration).mean()), auroc=auroc(y, p),
                brier=float(np.mean((y - p)**2)), error_rate=float(y.mean()),
                mean_predicted_risk=float(p.mean()))


def paired_interval(differences, people, draws=2000):
    """Resample participants with replacement, retaining all their paired errors."""
    _, index = np.unique(people, return_inverse=True)
    counts = np.bincount(index)
    totals = np.bincount(index, weights=differences)
    n = len(counts)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=draws)
    improvements = (weights @ totals) / (weights @ counts)
    return [float(differences.mean()), *np.percentile(improvements, [2.5, 97.5]).tolist()]


def evaluate(trials):
    train = design(trials, SCHOOL)
    folds = assign_folds(train.people)
    scores, weights, predictions = {}, {}, []
    for study, sample in [(SCHOOL, train), (ADULT, design(trials, ADULT))]:
        # Fold 0 is external. Every school participant is then available for fitting.
        groups = folds if study == SCHOOL else np.zeros(len(sample.x), dtype=int)
        outputs = {"warmup": sample.baseline}
        for name, width in WIDTH.items():
            out = np.full_like(sample.baseline, np.nan)
            for fold in np.unique(groups):
                fitting, testing = folds != fold, groups == fold
                if set(train.people[fitting]) & set(sample.people[testing]):
                    raise ValueError("Participant overlap between fitting and evaluation")
                params = fit(train.x[fitting, :width], train.errors[fitting], train.times[fitting])
                weights[f"{name}_{fold or 'all'}"] = params
                out[testing] = predict(sample.x[testing, :width], params)
            if not np.isfinite(out).all():
                raise ValueError("Missing or nonfinite prediction")
            outputs[name] = out

        result = sample.labels.copy()
        result["test_fold"] = groups if study == SCHOOL else "adult_transfer"
        report = dict(n=len(result), people=result.subject.nunique(),
                      errors=int(sample.errors.sum()), models={})
        for name, pred in outputs.items():
            result[name + "_risk"], result[name + "_ms"] = pred.T
            report["models"][name] = metrics(sample.errors, sample.times, pred)
        for first, second in [("warmup", "combined"), ("combined", "sequence"),
                              ("warmup", "sequence")]:
            gains = (abs(sample.times - outputs[first][:, 1])
                     - abs(sample.times - outputs[second][:, 1]))
            report[f"{first}_minus_{second}_mae_95"] = paired_interval(gains, sample.people)
        scores[study] = report
        predictions.append(result)
    return scores, pd.concat(predictions, ignore_index=True), weights


def calibration(predictions):
    """Fixed bins make overconfidence in a new cohort visible."""
    risk = predictions.sequence_risk
    bins = pd.cut(risk, [0, .05, .10, .20, .30, .50, 1], include_lowest=True)
    return (predictions.groupby(["study", bins.rename("bin")], observed=True)
            .agg(responses=("error", "size"), people=("subject", "nunique"),
                 predicted=("sequence_risk", "mean"), observed=("error", "mean"))
            .reset_index())
