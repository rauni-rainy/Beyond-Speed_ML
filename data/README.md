# Data, provenance and audit trail

## Two kinds of evidence

[duels.csv](duels.csv) contains manual transcriptions of ten selected Matiks game summaries. A repeated screenshot of the same 48–15 result was counted once. The left side was my own account using automation. The opponents' behaviour was never independently verified. There is no random sample of matches, no evidence about the platform's internal systems and no direct measurement of the prevalence of automation.

The two compressed JSON files contain public **CC0 OpenNeuro behavioural event tables** and the original SHA-256 digests. These are separate from the game data. No scans, participant roster or in-game personal details are included. Research subject codes are the pseudonymous codes supplied by the studies and are needed for grouped evaluation.

| Study | Arithmetic event files | Included participants | Evaluation responses | Pinned source |
| --- | ---: | ---: | ---: | --- |
| [ds001486 v1.3.0](https://doi.org/10.18112/openneuro.ds001486.v1.3.0) · school, first visit | 526 | 132 | 11,665 | [OpenNeuro mirror](https://github.com/OpenNeuroDatasets/ds001486/tree/2acded596f4fae019674add907b219fff13b9caf) |
| [ds003083 v1.0.1](https://doi.org/10.18112/openneuro.ds003083.v1.0.1) · adults | 104 | 26 | 2,423 | [OpenNeuro mirror](https://github.com/OpenNeuroDatasets/ds003083/tree/2d6cbf40e1f5de676cc82b2a08cb8b6ec9a2c5d3) |

## Read one raw record

Run from the repository root. The event archive maps accession → relative path → UTF-8 TSV contents. The manifest maps accession → metadata and per-file digests. The parser checks every file against that manifest.

```python
from fairplay.data import SCHOOL, read_archive, verified_events

metadata = read_archive("manifest.json.gz")[SCHOOL]
print(metadata["commit"], metadata["license"])
study, path, rows = next(verified_events())
print(study, path, rows[0])
```

To trace an evaluated observation, join [predictions](../results/predictions.csv.gz) to [trials](../results/trials.csv.gz) on `study, subject, task, run, ordinal`. The source line is one-based with the header on line 1. The event archives are committed so the pipeline can run offline.

```python
import pandas as pd
from fairplay.data import KEY, read_archive

trials = pd.read_csv("results/trials.csv.gz")
pred = pd.read_csv("results/predictions.csv.gz", float_precision="round_trip")
joined = pred.merge(trials[KEY + ["source_file", "source_line"]], on=KEY,
                    validate="one_to_one", how="left")
assert joined.source_file.notna().all()
r = joined.iloc[0]
tsv = read_archive("event_tables.json.gz")[r.study][r.source_file]
print(tsv.splitlines()[int(r.source_line) - 1])
```

## Cleaning decisions

The 630 event files contain 30,766 source rows including controls. The [file audit](../results/source_audit.csv) lists every input. A school run had a proposed answer inconsistent with the experimental label, so the full run was quarantined. The remaining 629 files have 36 arithmetic positions each. I kept all 22,644 positions in the derived table for auditability. Of those runs, 624 contribute evaluation rows.

| Role in derived table | School | Adults | Interpretation |
| --- | ---: | ---: | --- |
| `calibration` | 5,946 | 1,235 | Valid responses among the first 12 arithmetic positions |
| `target` | 11,665 | 2,423 | Later responses evaluated one at a time |
| `flagged_err` | 823 | 0 | A source value was explicitly marked `err` |
| `unrecorded` | 348 | 81 | Time or accuracy was missing |
| `short_time` | 84 | 5 | Recorded time below 150 ms |
| `insufficient_run` | 34 | 0 | Otherwise valid rows from runs without six valid warm-ups and at least one later response |
| **Total** | **18,900** | **3,744** | All arithmetic positions in structurally valid runs |

The 150 ms floor is an analysis choice. It limits what this study can say about extremely short responses. A recorded incorrect judgement is an outcome to predict. A source value marked `err` is a data quality flag. Keeping them separate is essential.

## Columns

| Table | Fields | Meaning |
| --- | --- | --- |
| Duels | `duel_id`, `side`, `account_alias`, `reported_mode` | Local pairing and provenance. Opponent aliases are row labels, with no cross-match identity assumption |
| Duels | `rating_shown`, `score`, `zap`, `rush`, `pace`, `crawl`, `freeze` | Displayed rating and correct-answer counts in the five preset-relative time bands |
| Trials | `study`, `subject`, `task`, `run`, `ordinal` | Unique key. Task is multiplication or subtraction. Ordinal counts arithmetic positions even when a response is missing |
| Trials | `left`, `operator`, `right`, `proposed` | Two operands, operation and proposed result as presented |
| Trials | `hard`, `false_proposal` | Study condition and whether the proposed result is mathematically false |
| Trials | `ms`, `error` | Rounded response milliseconds and whether the judgement was incorrect |
| Trials | `role`, `source_file`, `source_line` | Inclusion decision and original row location |
| Predictions | `test_fold`, `*_risk`, `*_ms` | Held-out fold or adult transfer, probability of an incorrect human judgement and predicted time for each method |

The game display defines Zap up to the 5th percentile, Rush through the 25th, Pace through the 75th, Crawl through the 95th and Freeze above the 95th. Only correct solves are graded. Absolute times and mistakes cannot be reconstructed from those grades.

## Acknowledgements

- Berteletti et al., *Brain Correlates of Math Development*, OpenNeuro ds001486. See also Suárez-Pellicioni, Lytle, Younger & Booth (2019), [dataset description](https://doi.org/10.1038/sdata.2019.40).
- Booth et al., *Brain Correlates of Math Processing in Adults*, OpenNeuro ds003083. The requested acknowledgement also names Lytle, Prado & Booth (2020), [Brain correlates of math processing in adults](https://doi.org/10.18112/openneuro.ds002941). This additional citation does not add another cohort.
- The CC0 designation above applies to the public research records. The game transcription and analysis code are separate work.

[Project overview](../README.md) · [Statistical design](../docs/methods.md)
