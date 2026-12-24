"""Run from the repository root with python -m fairplay.pipeline."""
import gzip
import json
from pathlib import Path

import pandas as pd

from .analysis import describe, post_error
from .data import ROOT, load_trials
from .evaluation import calibration, evaluate
from .sensitivity import stress_test

OUT = ROOT / "results"


def save_table(frame, path):
    data = frame.to_csv(index=False, lineterminator="\n").encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def run(out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    trials, audit = load_trials()
    scores, predictions, weights = evaluate(trials)
    report = {**describe(trials), **scores}
    metrics = pd.DataFrame([dict(study=study, model=model, **numbers)
                            for study, summary in scores.items()
                            for model, numbers in summary["models"].items()])
    for name, df in [("trials.csv.gz", trials), ("source_audit.csv", audit),
                     ("predictions.csv.gz", predictions), ("metrics.csv", metrics),
                     ("calibration.csv", calibration(predictions)),
                     ("sensitivity.csv", stress_test(trials)),
                     ("post_error_by_run.csv", post_error(trials)[0])]:
        save_table(df, out / name)
    for name, obj in [("summary", report), ("weights", weights)]:
        (out / f"{name}.json").write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n",
                                         encoding="utf8", newline="\n")
    print(metrics.round(5).to_string(index=False))


if __name__ == "__main__":
    run()
