import argparse
import zlib

import numpy as np
import pandas as pd

from common import normalise

PRIME = (1 << 31) - 1
RNG = np.random.default_rng(0)
A = RNG.integers(1, PRIME, 128, dtype=np.int64)
B = RNG.integers(0, PRIME, 128, dtype=np.int64)


def signature(text):
    s = normalise(text)
    grams = {s[i:i + 5] for i in range(max(len(s) - 4, 1))}
    h = np.array([zlib.crc32(g.encode()) % PRIME for g in grams], dtype=np.int64)
    return ((np.outer(h, A) + B) % PRIME).min(axis=0)


def similar(sig, pool, threshold):
    return bool(pool) and (np.stack(pool) == sig).mean(axis=1).max() >= threshold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("passages")
    ap.add_argument("out")
    ap.add_argument("--threshold", type=float, default=0.8)
    args = ap.parse_args()
    df = pd.read_csv(args.passages, dtype={"firm_id": str})
    df["_order"] = (df.report_type != "standalone").astype(int)
    df["_key"] = df.text.map(normalise)
    df = df.sort_values(["firm_id", "year", "_order", "passage_id"])
    n = len(df)
    df = df.drop_duplicates(["firm_id", "year", "_key"]).reset_index(drop=True)
    near, repeat = np.zeros(len(df), bool), np.zeros(len(df), bool)
    history = {}
    for (firm, year), g in df.groupby(["firm_id", "year"], sort=True):
        previous = history.get((firm, year - 1), [])
        kept = []
        for i, text in zip(g.index, g.text):
            sig = signature(text)
            near[i] = similar(sig, kept, args.threshold)
            repeat[i] = similar(sig, previous, args.threshold)
            kept.append(sig)
        history[(firm, year)] = kept
    df["near_duplicate"] = near
    df["previous_year_repeat"] = repeat
    df.drop(columns=["_order", "_key"]).to_csv(args.out, index=False)
    print(f"exact removed {1 - len(df) / n:.3f} near {near.mean():.3f} repeat {repeat.mean():.3f}")


if __name__ == "__main__":
    main()
