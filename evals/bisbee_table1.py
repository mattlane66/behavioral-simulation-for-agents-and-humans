"""Recalculate Bisbee et al. Table 1 from the original Dataverse files.

Read the archive inputs locally. This independent Python implementation emits
only aggregate results and does not execute the downloaded author scripts.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import ceil, sqrt
from pathlib import Path

import pandas as pd
import pyreadr
from scipy.optimize import brentq
from scipy.stats import nct, t

TARGET_POWERS = (0.80, 0.85, 0.90, 0.95, 0.99)
FIELDS_2012 = ["weight_full", "ft_dem", "ft_rep", "pid_self"]
GAP_FIELDS = ["thermometer_ANES", "LLM_RICH_full_therm"]


def minimum_sample(gap, sd, baseline, target):
    if sd <= 0 or gap == baseline:
        raise ValueError("Power calculation requires spread and a nonzero effect")
    standardized = abs(gap - baseline) / sd

    def power(n):
        df = n - 1
        # R power.t.test's two-sided, strict=FALSE convention.
        return nct.sf(t.ppf(0.975, df), df, sqrt(n) * standardized)

    upper = 4
    while power(upper) < target:
        upper *= 2
    return ceil(brentq(lambda n: power(n) - target, 2, upper))


def reproduce(raw_2012, paired_rds):
    baseline_data = pd.read_csv(raw_2012, sep="|", encoding="latin-1", usecols=FIELDS_2012)
    usable = baseline_data.loc[
        (baseline_data["weight_full"] > 0)
        & baseline_data["pid_self"].isin([1, 2])
        & baseline_data["ft_dem"].between(0, 100)
        & baseline_data["ft_rep"].between(0, 100)
    ]
    gap = (usable["ft_dem"] - usable["ft_rep"]).where(
        usable["pid_self"] == 1, usable["ft_rep"] - usable["ft_dem"],
    )
    baseline = float((usable["weight_full"] * gap).sum() / usable["weight_full"].sum())

    paired = next(iter(pyreadr.read_r(str(paired_rds)).values()))
    partisans = paired.loc[
        paired["pid"].isin(["Democrat", "Republican"])
        & paired["group"].isin(["Democratic Party", "Republican Party"]),
        ["respID", "pid", "group", *GAP_FIELDS],
    ].copy()
    partisans["in_party"] = partisans["group"].eq(partisans["pid"].map(
        {"Democrat": "Democratic Party", "Republican": "Republican Party"},
    ))
    wide = partisans.pivot(index="respID", columns="in_party", values=GAP_FIELDS)
    datasets = {}
    for tag, field in zip(("ANES", "CHATGPT"), GAP_FIELDS, strict=True):
        differences = (wide[field][True] - wide[field][False]).dropna()
        mean, sd = float(differences.mean()), float(differences.std(ddof=1))
        datasets[tag] = {
            "respondents": len(differences),
            "gap_mean": mean,
            "gap_sd": sd,
            "minimum_samples": [minimum_sample(mean, sd, baseline, target) for target in TARGET_POWERS],
        }
    return {
        "source": "https://doi.org/10.7910/DVN/VPN481",
        "archive_file_id": 10056990,
        "input_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in (raw_2012, paired_rds)},
        "weighted_2012_gap": baseline,
        "baseline_partisans": len(usable),
        "target_powers": TARGET_POWERS,
        "samples": datasets,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_2012", type=Path)
    parser.add_argument("paired_rds", type=Path)
    args = parser.parse_args()
    print(json.dumps(reproduce(args.raw_2012, args.paired_rds), indent=2, allow_nan=False))
