"""Score two non-LLM baselines on SocSci210 with a participant-disjoint split.

Requires a local copy of the pinned public dataset and PyArrow. Emits aggregates
only. The original paper's model and exact participant assignments are separate.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

from pyarrow.parquet import ParquetFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "behavioral-simulation/scripts"))
from evaluation_extensions import socsci210_evaluate, socsci210_reference_baselines

REVISION = "048481111a4425ed83dc0eacf15f8431f252b21a"
COLUMNS = ["study_id", "participant", "sample_id", "condition_num", "task_num", "response"]


def hash_index(*values):
    data = ":".join(map(str, values)).encode()
    return int.from_bytes(sha256(data).digest()[:8], "big")


def evaluate(root, revision, source_baselines_seed=None):
    split = json.loads((root / "participant_mapping.json").read_text(encoding="utf-8"))
    seen, unseen = map(set, (split["seen"], split["unseen"]))
    files = sorted(root.glob("train-*-of-00017.parquet"))
    if len(files) != 17 or len(seen) != 170 or len(unseen) != 40 or seen & unseen:
        raise ValueError("Expected all original shards and disjoint 170/40 study mapping")
    all_counts = Counter()
    calibration, holdout = defaultdict(list), defaultdict(list)
    for shard in files:
        for batch in ParquetFile(shard).iter_batches(columns=COLUMNS):
            for study, participant, sample, condition, task, response in zip(
                *batch.to_pydict().values(), strict=True,
            ):
                all_counts[study] += 1
                if study not in unseen:
                    continue
                cell = (study, str(condition), str(task))
                if hash_index("participant-v1", study, participant) % 2:
                    holdout[cell].append((sample, response))
                else:
                    calibration[cell].append(response)
    if set(all_counts) != seen | unseen or all_counts.total() != 2901390:
        raise ValueError("Dataset rows or study coverage differ from the pinned public release")

    by_method = {"CELL_MEDIAN": [], "CALIBRATION_DISTRIBUTION_DRAW": []}
    omitted = Counter()
    omitted_responses = Counter()
    for cell, test in sorted(holdout.items()):
        train = sorted(calibration.get(cell, []))
        if not train or len({value for _, value in test}) < 2:
            reason = "NO_CALIBRATION_DATA" if not train else "UNDEFINED_HOLDOUT_RANGE"
            omitted[reason] += 1
            omitted_responses[reason] += len(test)
            continue
        center = median(train)
        for uid, response in test:
            study, condition, task = cell
            row = {
                "unit_id": f"{study}:{condition}:{task}:{uid}",
                "study_id": study, "condition_id": condition, "outcome_id": task,
                "human_outcome": response,
            }
            sample = train[hash_index("draw-v1", *cell, uid) % len(train)]
            by_method["CELL_MEDIAN"].append(dict(row, prediction=center))
            by_method["CALIBRATION_DISTRIBUTION_DRAW"].append(dict(row, prediction=sample))
    report = {}
    for method, rows in by_method.items():
        scores = socsci210_evaluate({
            "rows": rows,
            "design": {
                "dataset_revision": revision, "model_revision": method,
                "split_id": "official-unseen-study-set/within-study-participant-hash-v1",
                "provenance": "Public SocSci210; predictions use disjoint calibration participants",
                "holdout_predictions_attested": True,
            },
        })
        aggregate_fields = (
            "individual_accuracy", "distribution_distance", "n_studies", "n_cells", "n_responses",
        )
        report[method] = {key: scores[key] for key in aggregate_fields}
    result = {
        "dataset_revision": revision, "verified_row_count": all_counts.total(),
        "verified_study_count": len(all_counts), "official_study_split_counts": [len(seen), len(unseen)],
        "calibration_responses": sum(map(len, calibration.values())),
        "holdout_responses": sum(map(len, holdout.values())),
        "holdout_cells_omitted": dict(omitted), "holdout_responses_omitted": dict(omitted_responses),
        "baselines": report,
        "limits": "Within-study participant holdout in the 40 designated studies. "
                  "No fine-tuned model replay, calibration claim for an LLM, or unseen-study prediction.",
    }

    if source_baselines_seed is not None:
        reference = []
        skipped = Counter()
        for study, condition, task in calibration.keys() | holdout.keys():
            key = study, condition, task
            original = calibration.get(key, []) + [value for _, value in holdout.get(key, [])]
            if len(set(original)) < 2:
                skipped["cells"] += 1
                skipped["responses"] += len(original)
                continue
            reference.append({"study_id": study, "condition_id": condition,
                              "outcome_id": task, "responses": original})
        scores = socsci210_reference_baselines({"seed": source_baselines_seed, "cells": reference})
        result["source_reference_comparators"] = {
            **{key: value for key, value in scores.items() if key != "studies"},
            "studies": len(scores["studies"]), "cells": len(reference),
            "responses": sum(len(cell["responses"]) for cell in reference),
            "undefined_range_omissions": dict(skipped),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--source-baselines-seed", type=int)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dataset, REVISION, args.source_baselines_seed),
                     indent=2, allow_nan=False))
