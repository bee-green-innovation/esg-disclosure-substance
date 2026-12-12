import argparse
import json

import numpy as np
import pandas as pd

from common import ITEMS
from grm import pattern_index

NAMES = ["SDS", "SYM", "SPEC", "QUANT", "VERIF"]
METHODS = ["calls", "topic", "iid", "dedup", "repeat", "section", "dedup_section"]


def covariance(values, g, table, method):
    k = len(values)
    dev = values - values.mean(axis=0)
    if method == "calls":
        r = sum(c.startswith("spec_") for c in g.columns)
        n_sym = (g[ITEMS].to_numpy(int).max(axis=1) <= 1).sum()
        draws = []
        for j in range(1, r + 1):
            s = g[[f"{i}_{j}" for i in ITEMS]].to_numpy(int)
            sym = (s.max(axis=1) <= 1) * k / (1 + n_sym)
            draws.append(np.column_stack([table[pattern_index(s)], sym, s]))
        draws = np.stack(draws)
        d = draws - draws.mean(axis=0)
        return np.einsum("rki,rkj->ij", d, d) / (r - 1) / r / k ** 2
    if method == "topic":
        pooled = dev.T @ dev / (k - 1)
        total = np.zeros_like(pooled)
        for idx in g.reset_index(drop=True).groupby("topic").indices.values():
            m = len(idx)
            d = values[idx] - values[idx].mean(axis=0)
            s = d.T @ d / (m - 1) if m > 1 else pooled
            total += (m / k) ** 2 * s / m
        return total
    if method in ("section", "dedup_section"):
        sums = pd.DataFrame(dev).groupby(g.section.to_numpy()).sum().to_numpy()
        n_g = len(sums)
        if n_g > 1:
            return n_g / (n_g - 1) * sums.T @ sums / k ** 2
    return dev.T @ dev / (k - 1) / k


def build(df, grm, method="iid", min_passages=10):
    table = np.array(grm["theta"])
    if method in ("dedup", "dedup_section", "repeat"):
        df = df[~df.near_duplicate]
    if method == "repeat":
        df = df[~df.previous_year_repeat]
    rows, covs = [], []
    for (firm, year), g in df.groupby(["firm_id", "year"]):
        if len(g) < min_passages:
            continue
        k = len(g)
        scores = g[ITEMS].to_numpy(int)
        theta = table[pattern_index(scores)]
        sym = (scores.max(axis=1) <= 1).astype(float)
        values = np.column_stack([theta, sym * k / (1 + sym.sum()), scores])
        means = values.mean(axis=0)
        means[1] = np.log1p(sym.sum())
        row = {"firm_id": firm, "year": year, "PASSAGES": k, "SYM_SHARE": sym.mean()}
        row.update(dict(zip(NAMES, means)))
        for pillar in "ESG":
            t = theta[(g.pillar == pillar).to_numpy()]
            row[f"SDS_{pillar}"] = t.mean() if len(t) > 1 else np.nan
            row[f"v_SDS_{pillar}"] = t.var(ddof=1) / len(t) if len(t) > 1 else np.nan
        rows.append(row)
        covs.append(covariance(values, g, table, method))
    out = pd.DataFrame(rows)
    covs = np.stack(covs)
    ref = out if not grm.get("years") else out[out.year.between(*grm["years"])]
    mean = ref[NAMES].mean().to_numpy()
    sd = ref[NAMES].std().to_numpy()
    pillar_moments = {p: (ref[f"SDS_{p}"].mean(), ref[f"SDS_{p}"].std()) for p in "ESG"}
    out[NAMES] = (out[NAMES].to_numpy() - mean) / sd
    covs = covs / np.outer(sd, sd)
    for i, a in enumerate(NAMES):
        for j, b in enumerate(NAMES):
            if j >= i:
                out[f"cov_{a}_{b}"] = covs[:, i, j]
    for p, (m, s) in pillar_moments.items():
        out[f"SDS_{p}"] = (out[f"SDS_{p}"] - m) / s
        out[f"cov_SDS_{p}_SDS_{p}"] = out.pop(f"v_SDS_{p}") / s ** 2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scored")
    ap.add_argument("grm")
    ap.add_argument("out")
    ap.add_argument("--variance", choices=METHODS, default="iid")
    ap.add_argument("--exclude-ic", action="store_true")
    ap.add_argument("--annual-only", action="store_true")
    args = ap.parse_args()
    df = pd.read_csv(args.scored, dtype={"firm_id": str})
    if args.exclude_ic:
        df = df[~df.ic_flag]
    if args.annual_only:
        df = df[df.report_type == "annual"]
    with open(args.grm) as f:
        grm = json.load(f)
    build(df, grm, args.variance).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
