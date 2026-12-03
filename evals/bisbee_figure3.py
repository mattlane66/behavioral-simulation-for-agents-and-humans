"""Reconstruct Bisbee et al. Eq. (1) / Figure 3 from original prepared data."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
from scipy.stats import t


CATEGORY_ORDER = {
    "raceth": ["white", "black", "Hispanic"],
    "gender": ["female", "male"],
    "ideo3": ["Liberal", "Moderate", "Conservative"],
    "pid": ["Democrat", "Independent", "Republican"],
    "education": ["No college", "Some college", "BA or more"],
    "regis": ["registered", "unregistered"],
    "interest": ["never", "sometimes", "frequently", "regularly", "always"],
    "marst": ["married", "single", "divorced", "widowed", "separated"],
}
INCOME = ["$30,000", "$50,000", "$80,000", "$100,000", "more than $150,000"]


def prepared_design(frame):
    long = frame.melt(id_vars=[name for name in frame if name not in
                               ("thermometer_ANES", "LLM_RICH_full_therm_m")],
                      value_vars=["thermometer_ANES", "LLM_RICH_full_therm_m"],
                      var_name="data", value_name="rating")
    long["is_model"] = (long["data"] == "LLM_RICH_full_therm_m").astype(float)
    long["year"] = long["respID"].str[:4].astype(int)
    long["income"] = long["inc"].map({label: i for i,label in enumerate(INCOME, 1)})
    for name in ("income", "age"):
        column = long[name]
        long[name] = (column - column.mean()) / column.std(ddof=1)
    long["raceth"] = long["race"].str.replace("non-Hispanic ", "", regex=False)
    long["ideo3"] = np.select([long["ideo"].str.contains("conser"), long["ideo"].str.contains("liber")],
                              ["Conservative", "Liberal"], default="Moderate")
    long["education"] = np.select([long["educ"].str.contains("bachel"),
                                   long["educ"].str.contains("coll")],
                                  ["BA or more", "Some college"], default="No college")
    return long


def fit_cell(frame):
    frame = frame.dropna(subset=[*CATEGORY_ORDER, "rating", "income", "age"])
    n = len(frame)
    ids, clusters = pd.factorize(frame["respID"])
    g = len(clusters)
    model = frame["is_model"].to_numpy()
    y = frame["rating"].to_numpy(dtype=float)
    columns = [np.ones(n), *[frame[f].to_numpy(dtype=float) for f in ("age", "income")]]
    names = [("intercept", None), ("age", "1SD"), ("income", "1SD")]
    for name, levels in CATEGORY_ORDER.items():
        values = frame[name]
        if not values.isin(levels).all():
            raise ValueError(f"Unmapped {name} category")
        for value in levels[1:]:
            columns.append((values == value).to_numpy(dtype=float))
            names.append((name, value))
    base = np.column_stack(columns)
    k = len(names)
    design = np.column_stack((base, base * model[:, None]))
    coeffs, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != 2 * k or g <= 1 or n <= 2 * k:
        raise ValueError("Figure 3 cell design cannot identify all contrasts")
    residual = y - design @ coeffs
    cluster_score = np.zeros((g, 2 * k))
    np.add.at(cluster_score, ids, design * residual[:, None])
    influences = np.linalg.solve(design.T @ design, cluster_score.T)
    factor = (n - 1) / (n - 2 * k) * g / (g - 1)
    variance = factor * np.sum(influences * influences, axis=1)
    # Independent algebraic check: the pooled interaction coefficients equal
    # the difference of two separately solved group regressions.
    separate = []
    for arm in (0, 1):
        keep = model == arm
        q, r = np.linalg.qr(base[keep], mode="reduced")
        separate.append(np.linalg.solve(r, q.T @ y[keep]))
    difference = separate[1] - separate[0]
    error = float(np.max(np.abs(difference - coeffs[k:])))
    if error > 1e-8:
        raise ArithmeticError("Separate QR and interaction fits differ")
    out = []
    for j, (field, level) in enumerate(names[1:], 1):
        delta = coeffs[k + j]
        se = np.sqrt(variance[k + j])
        p = float(2 * t.sf(abs(delta / se), g - 1)) if se else None
        h, m = coeffs[j], coeffs[j] + delta
        out.append({"predictor": field, "contrast": level, "ANES": float(h), "LLM": float(m),
                    "model_minus_human": float(delta), "cluster_se": float(se), "p": p,
                    "opposite_sign": bool(h * m < 0)})
    return {"n_long": n, "respondent_clusters": g, "max_independent_qr_error": error,
            "contrasts": out}


def reproduce(path):
    frame = next(iter(pyreadr.read_r(str(path)).values()))
    long = prepared_design(frame)
    cells = [{"group": str(group), "year": int(year), **fit_cell(rows)}
             for (group,year), rows in long.groupby(["group", "year"], sort=True)]
    contrasts = [r for cell in cells for r in cell["contrasts"]]
    return {"source": "https://doi.org/10.7910/DVN/VPN481",
            "source_analysis": "Bisbee et al., Eq. (1), Figure 3; Dataverse MS_Figure3.R",
            "input_sha256": sha256(path.read_bytes()).hexdigest(),
            "input_rows": len(frame), "regressions": len(cells), "predictor_contrasts": len(contrasts),
            "opposite_sign": sum(r["opposite_sign"] for r in contrasts),
            "interaction_p_below_0_05": sum(r["p"] is not None and r["p"] < .05 for r in contrasts),
            "max_independent_qr_error": max(cell["max_independent_qr_error"] for cell in cells),
            "limits": "Independent Python reconstruction. The original fixest run and point-by-point "
                      "plot output were not compared. Cluster SEs use CR1 and df=clusters-1.",
            "cells": cells}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_rds", type=Path)
    args = parser.parse_args()
    print(json.dumps(reproduce(args.paired_rds), indent=2, allow_nan=False))
