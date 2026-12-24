# Can speed distinguish skill from automation?

[![Reproduce analysis](https://github.com/rauni-rainy/Automation-detect_ML/actions/workflows/reproduce.yml/badge.svg)](https://github.com/rauni-rainy/Automation-detect_ML/actions/workflows/reproduce.yml)

**A behavioural data analysis and machine learning project by Raunak Prasad**

Python · pandas · NumPy · SQLite · Jupyter · GitHub Actions

In a 41–38 game of Matiks, my automated account had 26 answers in the two fastest categories. My opponent had 28. **A rule that flagged the higher share of fast answers would have picked the other side.**

That result made me question what a fair-play system could reasonably infer about a very good player. I started with ten game summaries, found a serious problem with the labels, and moved to two public arithmetic studies for a question I could measure. How well can we predict a person's next response time and chance of making a mistake, given the problem and their recent history?

**The strongest timing model reduced mean absolute error from 379.9 to 366.6 ms against a personal median baseline.** The models predict human arithmetic performance. The game sample cannot establish a bot detection rate.

[Open the modelling notebook](notebooks/03_grouped_modelling.ipynb) · [Inspect the results](results/metrics.csv) · [Reproduce the analysis](#run-it-locally)

![Held-out school results. Timing error falls from 483.2 ms using problem features to 366.6 ms using the problem, personal history and previous trial.](figures/models.png)

## Read the analysis in four notebooks

Each notebook includes its code, saved output, a chart and a discussion of what the result supports. They can be read directly on GitHub or executed independently.

| Notebook | Question | What I did |
| --- | --- | --- |
| [01 · Audit the game summaries](notebooks/01_duel_audit.ipynb) | Does the fastest side reveal who used automation? | Checked 20 side totals, compared rates and counts, exposed a sampling shortcut |
| [02 · Reconstruct human behaviour](notebooks/02_response_behaviour.ipynb) | Do people slow down after every mistake? | Validated 630 event files, paired adjacent trials, matched observations in SQL |
| [03 · Fit and evaluate the models](notebooks/03_grouped_modelling.ipynb) | How much does the previous answer help? | Implemented ridge and logistic regression in NumPy, compared feature groups and bootstrapped paired errors |
| [04 · Test transfer and false alerts](notebooks/04_transfer_and_flags.ipynb) | What happens with a different group of people? | Measured calibration, tested a participant-level anomaly rule and explored the effect of prevalence |

## 1. Why I stopped short of training on the game scores

Matiks grades each correct solve by its speed relative to the preset. I grouped Zap and Rush, the two fastest categories, and divided their count by that side's total correct answers. I removed a duplicate screenshot before transcribing the [ten duels](data/duels.csv).

| Side | Zap | Rush | Pace | Crawl | Freeze | Correct | Zap + Rush share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| My automated account | 163 | 93 | 144 | 9 | 3 | 412 | 62.1% |
| Opponents, unverified | 39 | 52 | 87 | 36 | 7 | 221 | 41.2% |

![Paired comparison across ten duels. Opponents had a higher fast-answer share in D01 and D08.](figures/duels.png)

The larger share picked my account in eight of ten games. An even simpler rule, **always pick the left side**, got all ten. So did picking the winner. I had selected ten wins from the same account. Account identity, side and outcome all lined up with the only confirmed automation label.

A model could look impressive here by learning how I collected the screenshots. The 633 graded solves are aggregated counts, with no timestamps, missed answers or event sequence. I kept them out of the supervised learning pipeline. I also have no independent evidence of how the platform reviewed these games.

## 2. What human response data changed

I used behavioural event records from two OpenNeuro studies. Participants checked proposed multiplication and subtraction answers. The task gives us timing, mistakes, question conditions and order. A Matiks player has to produce and enter an answer, so the absolute times cannot be carried across directly.

| Cohort | People | Evaluated judgements | Mistakes | Use |
| --- | ---: | ---: | ---: | --- |
| [School · ds001486](https://doi.org/10.18112/openneuro.ds001486.v1.3.0) | 132 | 11,665 | 2,277 | Five-fold evaluation grouped by person |
| [Adults · ds003083](https://doi.org/10.18112/openneuro.ds003083.v1.0.1) | 26 | 2,423 | 122 | Transfer with fixed school weights |

**Similar answer times can occur across different difficulty levels.** Among 1,047 consecutive pairs of correct adult responses that switched difficulty, 461 were within 100 ms. Every adult had at least two such pairs. Tighten the window to 1 ms and only six pairs remain. The choice of window changes the story.

**The average effect of a mistake hides individual differences.** I matched correct responses within a child, operation, run, current difficulty and proposal truth. The [SQL comparison](sql/post_error.sql) found an average slowdown of 57.46 ms after mistakes across 130 children. Yet 53 went faster. Among 122 children with comparable data in both run numbers, 58 switched direction.

![Individual timing differences after mistakes. 77 children responded more slowly and 53 more quickly.](figures/post_error.png)

## 3. How I built the forecasts

1. **Validate the source.** Verify per-file hashes, equation labels, operation and trial order. One conflicting run was excluded. I retained all 22,644 arithmetic positions in the other runs with an explicit inclusion reason.
2. **Build a personal baseline.** Reserve the first 12 arithmetic positions of each run. An omission still occupies a position. The simple baseline returns a median time and a smoothed mistake rate.
3. **Respect time order.** Combine problem features with four warm-up summaries and five previous-trial features. Never use the current answer to predict itself. A missing response or control breaks adjacency.
4. **Hold out people.** All trials from a participant stay in one test fold. This reduces the risk of identity confounding. Scaling and model fitting use training people only.
5. **Compare models on the same rows.** Fit ridge regression on log milliseconds and logistic regression on mistakes. Apply fixed school weights to adults, using each adult's observed personal history.

| Inputs | School MAE ↓ | School AUROC ↑ | Adult MAE ↓ | Adult AUROC ↑ |
| --- | ---: | ---: | ---: | ---: |
| Problem only | 483.2 ms | 0.648 | 352.1 ms | 0.738 |
| Personal warm-up rule | 379.9 ms | 0.713 | 187.8 ms | 0.588 |
| Problem + warm-up | 371.7 ms | 0.771 | 181.4 ms | 0.735 |
| Both + previous trial | **366.6 ms** | **0.773** | **178.8 ms** | **0.746** |

MAE is the average absolute timing error. AUROC measures how well the model ranks incorrect judgements above correct ones. An AUROC of 0.773 says nothing about the percentage of bots caught. The [metrics table](results/metrics.csv) includes Brier scores and observed mistake rates.

**What did the previous trial add?** The timing improvement was 5.17 ms over the combined model, with a 95% participant bootstrap interval of 3.35–7.18 ms. It helped 92 of 132 school participants. I resampled people 2,000 times with predictions fixed. The estimate covers the entire previous-trial feature group and excludes uncertainty from refitting.

## 4. Where the model struggled

![In adult transfer the average predicted mistake rate was 8.05 percent while the observed rate was 5.04 percent.](figures/transfer.png)

The adult model retained some ability to rank mistakes while overestimating their frequency by roughly three percentage points. The studies share 48 ordered equations. This is a test on different people under related conditions. It leaves generalisation to unfamiliar tasks and competitive games open.

I also tested a one-sided anomaly rule on human data. I fitted a separate timing model on 80 children, used 26 others to set a reference range and held out another 26. **Two of those 26 fell outside the range.** An alert identifies a deviation from an estimate. Establishing why it happened requires further evidence.

### What I would test with a game team

I would start with consented, independently labelled sessions, including expert players and different devices. I would estimate difficulty from training data, compare each person against their own history, and test whether post-game grades add information beyond those baselines. I would reserve unseen players and future sessions for evaluation.

The main product metric I would track is **how many genuine players get flagged per thousand**, broken down by skill and device. I would also measure precision at realistic prevalence and the time each review takes. This project contains no game client, solver or enforcement integration.

## Run it locally

Use Python 3.12. The data and fitted outputs are included. After installing the dependencies the analysis runs offline.

```bash
git clone https://github.com/rauni-rainy/Automation-detect_ML.git
cd Automation-detect_ML
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run the following from the repository root.

```bash
python -m pip install -r requirements-notebooks.txt
python -m unittest discover -s tests -v
python -m fairplay.pipeline
python -m fairplay.charts
python -m jupyterlab
```

For the command-line analysis alone, install [requirements.txt](requirements.txt) and skip JupyterLab. The pipeline overwrites the generated tables under `results/`. The chart command rebuilds `figures/`. The [CI workflow](.github/workflows/reproduce.yml) tests the committed outputs before rebuilding and executing the four notebooks.

## Inspect the work

| To check | Open |
| --- | --- |
| Source credits, exclusions and how to trace a prediction to a TSV line | [Data dictionary](data/README.md) · [File audit](results/source_audit.csv) |
| Matching assumptions, feature order, bootstrap and limits | [Statistical design](docs/methods.md) · [SQL](sql/post_error.sql) |
| Data preparation and descriptive statistics | [Parser](fairplay/data.py) · [Behaviour analysis](fairplay/analysis.py) |
| Estimation, grouped validation and anomaly checks | [Models](fairplay/model.py) · [Evaluation](fairplay/evaluation.py) · [Sensitivity study](fairplay/sensitivity.py) |
| Model outputs | [All 14,088 predictions](results/predictions.csv.gz) · [Coefficients and scalers](results/weights.json) · [Summary](results/summary.json) |
| Calibration and human-only checks | [Probability bins](results/calibration.csv) · [Reference range](results/sensitivity.csv) · [Post-error estimates](results/post_error_by_run.csv) |
| Independent verification | [Test suite](tests/test_research.py) · [GitHub Actions](https://github.com/rauni-rainy/Automation-detect_ML/actions) |

The research event tables come from the two CC0 OpenNeuro datasets credited in the [source notes](data/README.md). Game aliases are local to this analysis.

**Raunak Prasad** · [GitHub](https://github.com/rauni-rainy) · [LinkedIn](https://www.linkedin.com/in/raunak-prasad-og/)
