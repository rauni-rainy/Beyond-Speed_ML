"""Turn the pinned event tables into auditable, time-ordered trials."""
import csv
import gzip
import hashlib
import io
import json
from itertools import pairwise
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SCHOOL, ADULT = "ds001486", "ds003083"
RUN = ["study", "subject", "task", "run"]
KEY = RUN + ["ordinal"]
PREFIX = 12
MIN_VALID = 6
MIN_MS = 150


def read_archive(name):
    with gzip.open(DATA / name, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def verified_events():
    """Verify the inventory and each source before parsing any run."""
    manifest = read_archive("manifest.json.gz")
    tables = read_archive("event_tables.json.gz")
    if set(tables) != set(manifest) or set(tables) != {SCHOOL, ADULT}:
        raise ValueError("Unexpected cohort inventory")
    for study in (SCHOOL, ADULT):
        record = manifest[study]
        paths = tables[study]
        if set(paths) != set(record["raw_sha256"]) or len(paths) != record["files"]:
            raise ValueError(f"Incomplete inventory for {study}")
        for path, text in sorted(paths.items()):
            if hashlib.sha256(text.encode()).hexdigest() != record["raw_sha256"][path]:
                raise ValueError(f"Source changed: {path}")
            yield study, path, list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def stimulus(row):
    """Check the truth of the proposed answer independently of human accuracy."""
    label = row["trial_type"].lower()
    if label in {"n/a", "control"}:
        if row["prime_stim"] != "n/a":
            raise ValueError("Control contains an equation")
        return None
    a, op, b, eq = row["prime_stim"].split()
    a, b, proposed = int(a), int(b), int(row["target_stim"])
    if op not in {"x", "-"} or eq != "=" or label not in {"etrue", "efalse", "htrue", "hfalse"}:
        raise ValueError("Invalid arithmetic descriptor")
    expected = a * b if op == "x" else a - b
    if (proposed == expected) != (label[1:] == "true"):
        raise ValueError("Proposal conflicts with trial label")
    return dict(left=a, operator=op, right=b, proposed=proposed,
                hard=int(label.startswith("h")), false_proposal=int(expected != proposed))


def response(row):
    rt, acc = row["response_time"], row["accuracy"]
    ms = None if rt in {"n/a", "err"} else round(1000 * float(rt))
    error = None if acc in {"n/a", "err"} else 1 - float(acc)
    if error not in (None, 0, 1):
        raise ValueError("Nonbinary accuracy")
    if "err" in (rt, acc):
        reason = "flagged_err"
    elif "n/a" in (rt, acc):
        reason = "unrecorded"
    elif float(rt) * 1000 < MIN_MS:
        reason = "short_time"
    else:
        reason = ""
    return dict(error=error, ms=ms, role=reason)


def assign_roles(trials):
    """Missing observations still occupy their original positions."""
    prefix = [r for r in trials[:PREFIX] if not r["role"]]
    later = [r for r in trials[PREFIX:] if not r["role"]]
    eligible = len(prefix) >= MIN_VALID and bool(later)
    for r in prefix + later:
        role = "calibration" if r["ordinal"] <= PREFIX else "target"
        r["role"] = role if eligible else "insufficient_run"


def load_trials():
    records, audit = [], []
    for study, path, rows in verified_events():
        task = path.split("_task-")[1].split("_")[0]
        run = int(path.split("_run-")[1][:2])
        person = path.split("/")[0]
        entry = dict(study=study, source_file=path, raw_events=len(rows), status="parsed")
        audit.append(entry)
        try:
            items = [stimulus(r) for r in rows]
            if sum(x is not None for x in items) != 36:
                raise ValueError("Expected 36 arithmetic items")
            if any((x["operator"] == "x") != (task == "Mult") for x in items if x):
                raise ValueError("Operation mismatch")
            if any(float(b["onset"]) < float(a["onset"]) for a, b in pairwise(rows)):
                raise ValueError("Nonmonotone onsets")
        except ValueError as exc:
            entry["status"] = str(exc)
            continue
        trials = []
        for line, (row, item) in enumerate(zip(rows, items), start=2):
            if item is None:
                continue
            trials.append(dict(study=study, subject=person, task=task, run=run,
                               ordinal=len(trials) + 1, **item, **response(row),
                               source_file=path, source_line=line))
        assign_roles(trials)
        records.extend(trials)
    frame = pd.DataFrame(records).astype({"error": "Int64", "ms": "Int64"})
    if frame.duplicated(KEY).any():
        raise ValueError("Duplicate trial key")
    return frame, pd.DataFrame(audit)


def eligible(trials):
    return trials[trials.role.isin(["calibration", "target"])].sort_values(KEY)


def adjacent(prev, current):
    return (prev is not None and prev.source_file == current.source_file
            and current.source_line == prev.source_line + 1
            and current.ordinal == prev.ordinal + 1)
