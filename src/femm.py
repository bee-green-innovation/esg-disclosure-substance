import argparse

import numpy as np
import pandas as pd


def basis(matrix):
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    return u[:, s > 1e-9 * s.max()]


def absorb(matrix, groups, slopes=None):
    out = matrix.astype(float).copy()
    leverage = np.zeros(len(matrix))
    if slopes is None:
        for idx in groups:
            out[idx] -= out[idx].mean(axis=0)
            leverage[idx] = 1 / len(idx)
        return out, leverage
    for idx in groups:
        u = basis(np.column_stack([np.ones(len(idx)), slopes[idx]]))
        out[idx] -= u @ (u.T @ out[idx])
        leverage[idx] = (u ** 2).sum(axis=1)
    return out, leverage


def estimate(df, y, gen=(), x=(), moderator=None, firm="firm_id", year="year",
             slopes=(), year_slopes=False, correct=True):
    gen, x, slopes = list(gen), list(x), list(slopes)
    if moderator and moderator not in x:
        x.append(moderator)
    d = df.dropna(subset=[y] + gen + x + slopes).reset_index(drop=True)
    dummies = pd.get_dummies(d[year], drop_first=True, dtype=float).to_numpy()
    parts = [dummies, d[x].to_numpy(float)]
    if year_slopes and moderator:
        parts.append(dummies * d[[moderator]].to_numpy(float))
    z = np.column_stack(parts)
    k = len(gen)
    names = list(gen)
    if k:
        r = d[gen].to_numpy(float)
        a = np.eye(k)[None].repeat(len(d), axis=0)
        if moderator:
            c = d[moderator].to_numpy(float)
            r = np.column_stack([r, r * c[:, None]])
            a = np.concatenate([a, a * c[:, None, None]], axis=1)
            names += [f"{g}x{moderator}" for g in gen]
    else:
        r, z, names = d[x].to_numpy(float), dummies, x
    groups = list(d.groupby(firm).indices.values())
    stacked, leverage = absorb(np.column_stack([d[y], r, z]), groups,
                               d[slopes].to_numpy(float) if slopes else None)
    p = r.shape[1]
    yt, rt, zt = stacked[:, 0], stacked[:, 1:1 + p], stacked[:, 1 + p:]
    u = basis(zt)
    yt = yt - u @ (u.T @ yt)
    rt = rt - u @ (u.T @ rt)
    m = 1 - leverage - (u ** 2).sum(axis=1)
    omega = np.zeros((len(d), p, p))
    if correct and k:
        cov = np.zeros((len(d), k, k))
        for i, g in enumerate(gen):
            for j, h in enumerate(gen):
                col = next((c for c in (f"cov_{g}_{h}", f"cov_{h}_{g}") if c in d), None)
                if col:
                    cov[:, i, j] = d[col].fillna(0)
        omega = m[:, None, None] * (a @ cov @ a.transpose(0, 2, 1))
    inv = np.linalg.pinv(rt.T @ rt - omega.sum(axis=0))
    beta = inv @ (rt.T @ yt)
    score = rt * (yt - rt @ beta)[:, None] + omega @ beta
    psi = np.stack([score[idx].sum(axis=0) for idx in groups])
    v = inv @ (psi.T @ psi) @ inv.T
    n_g = len(groups)
    table = pd.DataFrame({"coef": beta, "se": np.sqrt(np.diag(v) * n_g / (n_g - 1))}, index=names)
    table["t"] = table.coef / table.se
    return table, len(d)


def iv(df, y, w, z, x=(), firm="firm_id", year="year"):
    d = df.dropna(subset=[y, w, z, *x]).reset_index(drop=True)
    dummies = pd.get_dummies(d[year], drop_first=True, dtype=float).to_numpy()
    groups = list(d.groupby(firm).indices.values())
    m, _ = absorb(np.column_stack([d[y], d[w], d[z], dummies, d[list(x)]]), groups)
    u = basis(m[:, 3:])
    yt, wt, zt = (m[:, :3] - u @ (u.T @ m[:, :3])).T
    beta = (zt @ yt) / (zt @ wt)
    s = zt * (yt - beta * wt)
    psi = np.array([s[idx].sum() for idx in groups])
    return beta, np.sqrt((psi ** 2).sum()) / abs(zt @ wt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel")
    ap.add_argument("--y", required=True)
    ap.add_argument("--gen", nargs="*", default=[])
    ap.add_argument("--x", nargs="*", default=[])
    ap.add_argument("--moderator")
    ap.add_argument("--firm", default="firm_id")
    ap.add_argument("--slopes", nargs="*", default=[])
    ap.add_argument("--year-slopes", action="store_true")
    ap.add_argument("--naive", action="store_true")
    args = ap.parse_args()
    table, n = estimate(pd.read_csv(args.panel), args.y, args.gen, args.x, args.moderator,
                        firm=args.firm, slopes=args.slopes, year_slopes=args.year_slopes,
                        correct=not args.naive)
    print(table.round(4).to_string())
    print("observations", n)


if __name__ == "__main__":
    main()
