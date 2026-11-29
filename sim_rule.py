#!/usr/bin/env python3
"""
One source, two learners (Proposition 4 of the paper).

Contexts are unbounded and follow the pure Zipf law with exponent s.  The source
has a finite classification: the context of rank r belongs to class (r-1) mod K, and all
contexts of a class share one next-token distribution.

  * The tabular learner ignores the classes and keeps Laplace counts per context.
  * The class-informed learner knows the classes and pools the counts within a class.

Both learners see exactly the same training set.  Output: results_rule.json
"""
import json
import math
import sys

import numpy as np
from scipy.special import zeta

from sim_scaling import Zipf, V, A_DIR, LOGV

S = 1.5
K = 100


def kl_rows(p, cnt, n):
    q = (cnt + 1.0) / (n[:, None] + V)
    return np.sum(p * (np.log(p) - np.log(q)), axis=1)


def main():
    rng = np.random.default_rng(20261130)
    z = Zipf(S)
    # the finite classification: K class distributions, fixed once
    P = rng.dirichlet(np.full(V, A_DIR), size=K)
    P = np.clip(P, 1e-12, None)
    P /= P.sum(axis=1, keepdims=True)
    kappa_k = LOGV + np.sum(P * np.log(P), axis=1)            # log V - H(p^(k))
    # exact class masses: sum_{j>=0} (k + jK)^(-s) / zeta(s),  k = 1..K
    k = np.arange(1, K + 1, dtype=np.float64)
    mass = K ** (-S) * zeta(S, k / K) / z.Z
    assert abs(mass.sum() - 1.0) < 1e-9

    D_grid = sorted([10 ** e for e in range(2, 8)] + [3 * 10 ** e for e in range(2, 7)])
    rows = []
    for D in D_grid:
        reps = 60 if D <= 10_000 else (24 if D <= 300_000 else (10 if D <= 3_000_000 else 6))
        tab, rule = [], []
        for _ in range(reps):
            ranks = z.sample(rng, D)
            uniq, n = np.unique(ranks, return_counts=True)
            cls = np.mod(uniq - 1.0, K).astype(np.int64)
            n = n.astype(np.float64)
            cnt = np.empty((len(uniq), V))
            for i in range(0, len(uniq), 250_000):
                sl = slice(i, i + 250_000)
                cnt[sl] = rng.multinomial(n[sl].astype(np.int64), P[cls[sl]])
            pi = z.pi(uniq)
            # tabular learner: one row per context, unseen contexts get the uniform guess
            seen_loss = float(np.sum(pi * kl_rows(P[cls], cnt, n)))
            seen_mass_k = np.bincount(cls, weights=pi, minlength=K)
            unseen_loss = float(np.sum((mass - seen_mass_k) * kappa_k))
            tab.append(seen_loss + unseen_loss)
            # class-informed learner: pool the same counts within each class
            cnt_k = np.zeros((K, V))
            np.add.at(cnt_k, cls, cnt)
            n_k = cnt_k.sum(axis=1)
            rule.append(float(np.sum(mass * kl_rows(P, cnt_k, n_k))))
        rows.append({
            "D": D,
            "tabular": float(np.mean(tab)), "tabular_se": float(np.std(tab, ddof=1) / math.sqrt(reps)),
            "rule": float(np.mean(rule)), "rule_se": float(np.std(rule, ddof=1) / math.sqrt(reps)),
            "clt": K * (V - 1) / (2.0 * D),
        })
        print(f"D={D:>9}  tabular={rows[-1]['tabular']:.6f}  class-informed={rows[-1]['rule']:.7f}  "
              f"K(V-1)/(2D)={rows[-1]['clt']:.7f}", flush=True)

    def slope(key, lo):
        x = np.log([r["D"] for r in rows if r["D"] >= lo])
        y = np.log([r[key] for r in rows if r["D"] >= lo])
        return float(np.polyfit(x, y, 1)[0])

    res = {"s": S, "K": K, "V": V, "rows": rows,
           "redundancy": float(np.sum(mass * kappa_k)),
           "slope_tabular": slope("tabular", 10_000), "slope_rule": slope("rule", 100_000)}
    print("redundancy R =", res["redundancy"])
    print("slopes: tabular", res["slope_tabular"], " class-informed", res["slope_rule"])
    with open(sys.argv[1] if len(sys.argv) > 1 else "results_rule.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
