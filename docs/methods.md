# Statistical design and limitations

[Project overview](../README.md) · [Source data](../data/README.md) · [Model notebook](../notebooks/03_grouped_modelling.ipynb)

## What is being estimated?

At each eligible arithmetic position, estimate the participant's response time and the probability that they misjudge a proposed result. At prediction time the problem is known, the current response is unknown and completed history is available. This is a one-step prediction experiment with a short warm-up. A first-ever response and an entire future run require different designs.

The game question is deliberately separate. The ten duels can show where a speed heuristic breaks down. Every known automated observation comes from one account and every opponent label is uncertain. They cannot establish sensitivity, specificity, precision or a generalisable classification boundary.

## From responses to behavioural comparisons

**Difficulty.** The experiment supplies an easy or hard condition. I allow this indicator to interact with operation and proposal truth. The resulting variables are proxies for task demands. They do not directly measure cognitive load. Checking a proposed result can use a different strategy from computing and typing it.

**Consecutive judgements.** Among adults I keep two correct answers in the same run with consecutive raw event lines, consecutive arithmetic positions and different difficulty labels. I compare the absolute timing difference at 1, 10, 50 and 100 ms. Pairs can share a trial. These counts are descriptive and the windows are exploratory.

**Post-error slowing.** Among children I restrict attention to correct current judgements with a usable immediate predecessor. For each child, operation, run number, current difficulty and proposal truth, I measure the mean response time when the predecessor was correct. For every matched post-error observation I subtract that reference. Cells without a reference provide no contrast. I average over matched observations within a person and then take the unweighted mean across people. The [SQL](../sql/post_error.sql) and a [separate pandas check](../tests/test_research.py) implement this comparison. Run-number comparisons pool operations within a child after matching.

This design estimates an association conditional on answering the current item correctly. Practice, fatigue, missing trials and the number of mistakes could affect it. It cannot isolate a causal response to a mistake or support a universal direction for any individual.

## Features and information boundaries

The first 12 arithmetic positions form a calibration window. Missing values consume positions. Six usable checks and at least one later evaluation observation are required. The current time and current error never enter the features.

| Block | Values available before prediction |
| --- | --- |
| Problem · 7 | Multiplication, hard condition, false proposal, their three pairwise products and the triple product |
| Warm-up · 4 | Smoothed mistake log odds, log median milliseconds, interquartile range of log milliseconds and fraction unusable |
| Prior trial · 5 | Available indicator, hard condition, false proposal, mistake, log ratio of previous milliseconds to warm-up median |

A control, omission, invalid response or run boundary breaks adjacency. In that case all five prior features are zero. A prior response from the evaluation window can affect a later prediction after the response has occurred. The same rows are evaluated under each specification. Operations stay fixed within runs, so this dataset cannot estimate the cost of switching operations.

## Model fitting

The rule-based baseline returns the warm-up median and `(errors + 0.5) / (usable + 1)`. For fitted models, [model.py](../fairplay/model.py) uses training-fold mean and population standard deviation. A near-constant column uses scale 1. All fits include a free intercept. The fixed penalty is 10. No hyperparameter search uses adult performance.

- **Timing.** Minimise squared error on log milliseconds with an L2 penalty, solved with a linear system. Exponentiating yields a prediction on the millisecond scale. It is a geometric-scale estimate. I evaluate it against actual times using mean absolute error.
- **Mistakes.** Minimise binary cross-entropy summed across trials with an L2 penalty. The implementation uses a numerically stable logistic function and Newton updates. It raises an exception if the largest coefficient update fails to fall below 1e-9 within 60 iterations.
- **Ranking.** AUROC counts the fraction of incorrect/correct pairs ranked in the right order with half credit for ties. Brier score is the mean squared gap between predicted probability and the binary outcome. Use `float_precision="round_trip"` with pandas to retain exact ties in the published probabilities.

The [weight file](../results/weights.json) records feature order, means, scales and both coefficient vectors. Keys ending in `_1` through `_5` exclude that school fold. Keys ending in `_all` fit the school cohort and score adults. The first entry in each coefficient vector is the intercept. No serialised Python objects are needed.

## Evaluation and uncertainty

Using seed 20261224, I shuffle unique school subject codes and assign them to five folds round-robin. Entire participants are held out. Identity confounding can arise if repeated measurements of a person occur in both training and test sets. Grouping by person addresses that overlap. It still allows related task designs, shared equations and familiar conditions.

All metrics pool trial-level predictions. Participants with more eligible trials have more weight. For the timing comparison I subtract absolute errors on the same trials, resample whole participants with replacement 2,000 times and recompute the pooled mean per draw. The reported bounds are the 2.5th and 97.5th percentiles. The bootstrap conditions on the fitted predictions. It omits model-refitting and design-selection uncertainty.

There are 48 shared ordered equations in the two arithmetic tables. The adult evaluation tests a new group of people. It does not test unseen questions, new game clients or automated sessions. The mean predicted probability can agree with the overall mistake rate while specific [probability bins](../results/calibration.csv) remain miscalibrated.

## Human-only anomaly check

A separate [experiment](../fairplay/sensitivity.py) refits the sequence timing model on school folds 1–3 (80 participants). Fold 4 provides 26 reference scores and fold 5 supplies 26 held-out people. For each person the score is the mean log ratio of predicted time to actual time. A larger value means faster than predicted.

I use the 25th smallest of 26 reference scores, the one-sided split-conformal order statistic `ceil((26 + 1) × 0.90)`. Two of 26 school holdouts and zero of 26 adults exceed this reference. This is a human-only sensitivity check. Coverage depends on exchangeability of people and refers to the marginal population. It carries no subgroup or cross-cohort guarantee. These cohorts were already explored, so a new prospective test would be needed before relying on any operating point.

## What a fair-play study would need next

1. Collect consented, controlled sessions with confirmed input modes, expert players, multiple devices and multiple implementations. Keep ambiguous labels separate. Exclude names, screen images and raw keystrokes from routine modelling.
2. Start with a historical player baseline per preset. Estimate item difficulty on the training cohort, account for practice and device context, and measure performance on future sessions from unseen players. Evaluate cold starts separately.
3. Compare the incremental value of timing distributions, accuracy, recent context and aggregated grade counts. Preserve misses and event order when studying post-error behaviour. Use an ablation to establish whether each new signal improves player-level decisions.
4. Measure precision at realistic prevalence, false alerts per thousand players, uncertainty by skill group and workload for reviewers. Require review, an appeal route and monitoring for drift before any consequential use.

## Further reading

These papers motivate design choices and explain measurement risks. All reported numerical findings in this project come from the included data.

- Chaibub Neto et al. (2019), [identity confounding in repeated-measurement ML](https://doi.org/10.1038/s41746-019-0178-x).
- Lavro et al. (2018), [post-error behaviour in arithmetic](https://doi.org/10.1016/j.actpsy.2018.04.001).
- Dutilh et al. (2012), [measurement of post-error slowing](https://www.sciencedirect.com/science/article/pii/S0022249612000454).
- Hedge et al., [group effects and the reliability of individual differences](https://doi.org/10.3758/s13428-017-0935-1).
