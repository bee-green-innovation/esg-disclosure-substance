import argparse
import itertools
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from common import ITEMS, quadrature

PATTERNS = np.array(list(itertools.product(range(4), repeat=3)))
X, W = quadrature()


def unpack(v):
    v = v.reshape(3, 4)
    a = np.exp(v[:, 0])
    b = np.cumsum(np.column_stack([v[:, 1], np.exp(v[:, 2]), np.exp(v[:, 3])]), axis=1)
    return a, b


def likelihoods(a, b):
    probs = []
    for d in range(3):
        cum = expit(a[d] * (X[:, None] - b[d]))
        cum = np.column_stack([np.ones_like(X), cum, np.zeros_like(X)])
        probs.append(np.clip(cum[:, :-1] - cum[:, 1:], 1e-12, None))
    return probs[0][:, PATTERNS[:, 0]] * probs[1][:, PATTERNS[:, 1]] * probs[2][:, PATTERNS[:, 2]]


def objective(v, counts):
    pi = W @ likelihoods(*unpack(v))
    return -(counts * np.log(pi)).sum() / counts.sum()


def pattern_index(scores):
    return scores[:, 0] * 16 + scores[:, 1] * 4 + scores[:, 2]


def fit(counts):
    start = np.tile([0.4, -0.5, np.log(0.9), np.log(0.9)], 3)
    res = minimize(objective, start, args=(counts,), method="L-BFGS-B",
                   options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8})
    return unpack(res.x)


def lookup(a, b):
    like = likelihoods(a, b)
    return (X * W) @ like / (W @ like)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scored")
    ap.add_argument("out")
    ap.add_argument("--years", type=int, nargs=2)
    args = ap.parse_args()
    df = pd.read_csv(args.scored)
    if args.years:
        df = df[df.year.between(*args.years)]
    counts = np.bincount(pattern_index(df[ITEMS].to_numpy(int)), minlength=64)
    a, b = fit(counts)
    result = {"a": a.tolist(), "b": b.tolist(), "theta": lookup(a, b).tolist(), "years": args.years}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    for item, ai, bi in zip(ITEMS, a, b):
        print(item, round(float(ai), 3), np.round(bi, 3).tolist())


if __name__ == "__main__":
    main()
