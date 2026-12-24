"""Checks for data provenance, time ordering and the committed experiment."""
import json
import unittest

import numpy as np
import pandas as pd

from fairplay.analysis import describe, post_error
from fairplay.data import (ADULT, KEY, ROOT, SCHOOL, assign_roles, eligible, load_trials,
                           response, stimulus)
from fairplay.evaluation import assign_folds, auroc, evaluate
from fairplay.model import WIDTH, design
from fairplay.sensitivity import stress_test, upper_rank


def setUpModule():
    global trials, audit, saved, results
    trials, audit = load_trials()
    results = ROOT / "results"
    # Retain exact binary floats for the independent tie-aware ranking audit.
    saved = pd.read_csv(results / "predictions.csv.gz", float_precision="round_trip")


class Sources(unittest.TestCase):
    def test_accounting(self):
        self.assertEqual(len(audit), 630)
        self.assertEqual((audit.status != "parsed").sum(), 1)
        self.assertEqual(len(trials), 629 * 36)
        self.assertFalse(trials.duplicated(KEY).any())
        pd.testing.assert_frame_equal(trials, pd.read_csv(results / "trials.csv.gz"), check_dtype=False)
        pd.testing.assert_frame_equal(audit, pd.read_csv(results / "source_audit.csv"))

    def test_proposal_and_judgement_are_distinct(self):
        example = {"trial_type": "Efalse", "prime_stim": "3 x 4 =", "target_stim": "10",
                   "accuracy": "1", "response_time": "0.150"}
        self.assertEqual(stimulus(example)["false_proposal"], 1)
        self.assertEqual(response(example), {"role": "", "ms": 150, "error": 0})
        self.assertEqual(response(dict(example, response_time="0.149"))["role"], "short_time")
        with self.assertRaisesRegex(ValueError, "conflicts"):
            stimulus(dict(example, target_stim="12"))

    def test_missing_positions_do_not_extend_warmup(self):
        rows = [{"ordinal": i, "role": "unrecorded" if i <= 6 else ""} for i in range(1, 15)]
        assign_roles(rows)
        self.assertEqual(rows[11]["role"], "calibration")
        self.assertEqual(rows[12]["role"], "target")
        short = [{"ordinal": i, "role": "flagged_err" if i <= 7 else ""} for i in range(1, 20)]
        assign_roles(short)
        self.assertEqual(short[-1]["role"], "insufficient_run")

    def test_descriptive_results(self):
        report = describe(trials)
        self.assertEqual(report["matiks"]["correct"], 633)
        self.assertEqual(report["matiks"]["opponent_led"], ["D01", "D08"])
        self.assertEqual(report["checks"]["n_adult_pairs"], 1047)
        self.assertEqual(report["checks"]["within_100ms"]["pairs"], 461)
        self.assertEqual(report["checks"]["opposite_signs"], 58)

    def test_sql_against_pandas(self):
        rows = eligible(trials.loc[trials.study == SCHOOL]).copy()
        prior = rows.groupby("source_file")[["ordinal", "source_line", "error"]].shift()
        valid = ((rows.source_line - prior.source_line == 1) &
                 (rows.ordinal - prior.ordinal == 1) & (rows.error == 0))
        rows["previous"] = prior.error
        rows = rows[valid].copy()
        groups = ["subject", "task", "run", "hard", "false_proposal"]
        reference = rows.ms.where(rows.previous.eq(0)).groupby([rows[c] for c in groups]).transform("mean")
        contrasts = (rows.ms - reference).where(rows.previous.eq(1))
        independent = contrasts.groupby(rows.subject).mean().dropna()
        by_run, actual = post_error(trials)
        self.assertEqual(contrasts.count(), 1366)
        self.assertEqual(len(actual), 130)
        np.testing.assert_allclose(actual, independent.to_numpy(float), atol=1e-8)
        self.assertAlmostEqual(actual.mean(), 57.4598071, places=6)


class Forecasts(unittest.TestCase):
    def test_lookahead_and_gap(self):
        # Force a gap and change a target. Neither the current nor earlier features may change.
        run = trials.loc[trials.source_file == trials.source_file.iloc[0]].copy()
        run["ms"] = 500
        run["error"] = 0
        run["role"] = np.where(run.ordinal <= 12, "calibration", "target")
        run["source_line"] = run.ordinal + 1
        original = design(run, SCHOOL)
        run.loc[run.ordinal == 14, ["ms", "error"]] = [1800, 1]
        changed = design(run, SCHOOL)
        np.testing.assert_array_equal(original.x[:2], changed.x[:2])
        self.assertEqual(changed.x[2, -2], 1)
        run.loc[run.ordinal == 14, "role"] = "unrecorded"
        gap = design(run, SCHOOL)
        np.testing.assert_array_equal(gap.x[1, -5:], np.zeros(5))
        run.loc[run.ordinal >= 17, "source_line"] += 1
        gap = design(run, SCHOOL)
        self.assertEqual(gap.x[gap.labels.ordinal.eq(17), -5].item(), 0)

    def test_splits(self):
        self.assertFalse(saved.duplicated(KEY).any())
        self.assertTrue(saved.groupby(["study", "subject"]).test_fold.nunique().eq(1).all())
        self.assertEqual(len(saved), 14088)
        school = saved[saved.study == SCHOOL]
        np.testing.assert_array_equal(assign_folds(school.subject), school.test_fold.astype(int))
        self.assertTrue(saved.loc[saved.study == ADULT, "test_fold"].eq("adult_transfer").all())
        self.assertEqual(school.subject.nunique(), 132)

    def test_ties_and_order_statistics(self):
        y = np.array([0, 1, 0, 1])
        self.assertEqual(auroc(y, np.ones(4)), 0.5)
        self.assertEqual(auroc(y, y), 1.0)
        self.assertEqual(auroc(y, 1 - y), 0.0)
        self.assertTrue(np.isinf(upper_rank([0.1, 0.2])))
        self.assertEqual(upper_rank(np.arange(1, 27)), 25)

    def test_saved_coefficients_and_training_scalers(self):
        weights = json.loads((results / "weights.json").read_text())
        training = design(trials, SCHOOL)
        folds = assign_folds(training.people)
        for ds in [SCHOOL, ADULT]:
            x = design(trials, ds).x
            table = saved[saved.study == ds].reset_index(drop=True)
            for label, part in table.groupby("test_fold"):
                fold = int(label) if ds == SCHOOL else 0
                for name, width in WIDTH.items():
                    w = weights[f"{name}_{fold or 'all'}"]
                    fit_x = training.x[folds != fold, :width]
                    np.testing.assert_allclose(w["mean"], fit_x.mean(axis=0))
                    np.testing.assert_allclose(w["scale"], fit_x.std(axis=0))
                    z = (x[part.index, :width] - w["mean"]) / w["scale"]
                    logits = z @ w["logistic"][1:] + w["logistic"][0]
                    times = np.exp(z @ w["ridge"][1:] + w["ridge"][0])
                    np.testing.assert_allclose(part[name + "_risk"], 1 / (1 + np.exp(-logits)))
                    np.testing.assert_allclose(part[name + "_ms"], times)

    def test_retraining_and_rank_metrics(self):
        scores, rebuilt, _ = evaluate(trials)
        rebuilt["test_fold"] = rebuilt.test_fold.astype(str)
        pd.testing.assert_frame_equal(rebuilt, saved, check_dtype=False, rtol=1e-7, atol=1e-8)
        summary = json.loads((results / "summary.json").read_text())
        for ds, sample in saved.groupby("study"):
            for model in ["warmup", *WIDTH]:
                total = sample.error.sum()
                rank_sum = sample[model + "_risk"].rank()[sample.error == 1].sum()
                auc = (rank_sum - total * (total + 1) / 2) / (total * (len(sample) - total))
                stored = summary[ds]["models"][model]
                self.assertAlmostEqual(auc, stored["auroc"], places=8)
                for key, value in scores[ds]["models"][model].items():
                    # BLAS implementations can break near-ties differently on refit.
                    # The saved predictions above must still pass the full rank audit.
                    if key == "auroc":
                        self.assertAlmostEqual(value, stored[key], delta=0.00005)
                    else:
                        self.assertAlmostEqual(value, stored[key], places=7)
        self.assertAlmostEqual(scores[SCHOOL]["combined_minus_sequence_mae_95"][0], 5.166, places=3)

    def test_outlier_counts(self):
        table = stress_test(trials)
        pd.testing.assert_frame_equal(table, pd.read_csv(results / "sensitivity.csv"))
        self.assertEqual(table.outside.tolist(), [2, 0])


if __name__ == "__main__":
    unittest.main()
