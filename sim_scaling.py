#!/usr/bin/env python3
"""
Monte Carlo verification of the scaling theorems in
"Scaling Laws from the Law of Large Numbers, the Central Limit Theorem and Zipf's Law".

Tabular next-token learner (Laplace rule of succession) on contexts with Zipf
frequencies pi_r = r^{-s} / zeta(s).  Each context carries its own next-token
distribution p(.|c) ~ Dirichlet(a, ..., a) on V tokens.

Outputs: results.json with
  - data-scaling curves (Monte Carlo) and the exact bounds of Theorem 1
  - model-size and compute-frontier curves of Theorems 3 and 4
  - the finite-context (classical) regime
  - the profile function G(lambda) and the sharp constant c_*
"""
import json
import math
import sys

import numpy as np
from scipy.special import zeta, digamma, gammaln

V = 8            # vocabulary size
A_DIR = 0.5      # Dirichlet concentration of the next-token distributions
R0 = 2_000_000   # ranks sampled exactly; the tail uses an integral approximation
LOGV = math.log(V)
# mean entropy of a Dirichlet(a,...,a) vector (nats)
H_BAR = digamma(V * A_DIR + 1.0) - digamma(A_DIR + 1.0)
KAPPA_BAR = LOGV - H_BAR   # mean KL(p || uniform): cost of an unseen context


# ----------------------------------------------------------------------------
# Zipf machinery
# ----------------------------------------------------------------------------
class Zipf:
    def __init__(self, s, k_total=None):
        """Zipf law with exponent s on ranks 1..k_total (k_total=None: infinite)."""
        self.s = s
        self.k_total = k_total
        if k_total is None:
            self.Z = float(zeta(s, 1))
            self.r_head = np.arange(1, R0 + 1, dtype=np.float64)
        else:
            self.r_head = np.arange(1, k_total + 1, dtype=np.float64)
            self.Z = float(np.sum(self.r_head ** (-s)))
        self.pi_head = self.r_head ** (-s) / self.Z
        self.cdf_head = np.cumsum(self.pi_head)
        self.tail_mass = max(0.0, 1.0 - float(self.cdf_head[-1])) if k_total is None else 0.0

    def pi(self, r):
        return np.asarray(r, dtype=np.float64) ** (-self.s) / self.Z

    def tail(self, m):
        """T(m) = sum_{r>m} pi_r."""
        if self.k_total is None:
            return float(zeta(self.s, m + 1)) / self.Z
        if m >= self.k_total:
            return 0.0
        return float(1.0 - self.cdf_head[int(m) - 1]) if m >= 1 else 1.0

    def sample(self, rng, n):
        """Draw n ranks (float64 integers)."""
        u = rng.random(n)
        out = np.empty(n, dtype=np.float64)
        head = u < self.cdf_head[-1]
        if self.k_total is not None:
            idx = np.searchsorted(self.cdf_head, u, side="right")
            return np.minimum(idx, self.k_total - 1).astype(np.float64) + 1.0
        out[head] = np.searchsorted(self.cdf_head, u[head], side="right") + 1.0
        # tail: P(R > r) ~ (r + 1/2)^{1-s} / ((s-1) Z) for large r
        ut = 1.0 - u[~head]                       # uniform on (0, tail_mass)
        ut = np.clip(ut, 1e-300, None)
        r = np.ceil(((self.s - 1.0) * self.Z * ut) ** (1.0 / (1.0 - self.s)) - 0.5)
        out[~head] = np.maximum(r, R0 + 1.0)
        return out

    def _sum_over_ranks(self, f_of_pi):
        """sum_r f(pi_r): exact head plus log-spaced quadrature of the tail."""
        total = float(np.sum(f_of_pi(self.pi_head)))
        if self.k_total is not None:
            return total
        # integral_{R0+1/2}^{inf} f(x^{-s}/Z) dx, x = exp(t)
        t = np.linspace(math.log(R0 + 0.5), math.log(1e60) , 400_001)
        x = np.exp(t)
        y = f_of_pi(x ** (-self.s) / self.Z) * x
        total += float(np.trapezoid(y, t))
        return total

    def expected_distinct(self, n):
        """E K_n = sum_r 1 - (1 - pi_r)^n."""
        return self._sum_over_ranks(lambda p: -np.expm1(n * np.log1p(-p)))

    def expected_missing(self, n):
        """E M_n = sum_r pi_r (1 - pi_r)^n."""
        return self._sum_over_ranks(lambda p: p * np.exp(n * np.log1p(-p)))


# ----------------------------------------------------------------------------
# The learner
# ----------------------------------------------------------------------------
def kl_laplace(rng, n_c):
    """For each context with n_c[i] observations: draw p ~ Dirichlet, counts ~ Mult,
    return KL(p || Laplace estimate)."""
    out = np.empty(len(n_c))
    chunk = 250_000
    for i in range(0, len(n_c), chunk):
        n = n_c[i:i + chunk]
        p = rng.dirichlet(np.full(V, A_DIR), size=len(n))
        p = np.clip(p, 1e-300, None)
        p /= p.sum(axis=1, keepdims=True)
        cnt = rng.multinomial(n.astype(np.int64), p)
        q = (cnt + 1.0) / (n[:, None] + V)
        out[i:i + chunk] = np.sum(p * (np.log(p) - np.log(q)), axis=1)
    return out


def one_run(rng, z, D, m_grid=None):
    """Excess loss of the Laplace learner after D samples.
    Returns excess for unlimited capacity and, if m_grid is given, for capacity m."""
    ranks = z.sample(rng, D)
    uniq, cnt = np.unique(ranks, return_counts=True)
    kl = kl_laplace(rng, cnt)
    pi = z.pi(uniq)
    seen_mass = float(pi.sum())
    full = float(np.sum(pi * kl)) + (1.0 - seen_mass) * KAPPA_BAR
    if m_grid is None:
        return full, len(uniq)
    res = []
    order_cum_mass = np.cumsum(pi)          # uniq is sorted by rank
    order_cum_loss = np.cumsum(pi * kl)
    for m in m_grid:
        j = np.searchsorted(uniq, m, side="right")   # contexts with rank <= m
        stored_mass = order_cum_mass[j - 1] if j > 0 else 0.0
        stored_loss = order_cum_loss[j - 1] if j > 0 else 0.0
        res.append(float(stored_loss + (1.0 - stored_mass) * KAPPA_BAR))
    return full, len(uniq), res


def profile_G(rng, lams, reps=400_000):
    """G(lambda) = E[ KL(p || Laplace_n) ],  n ~ Poisson(lambda)."""
    out = []
    for lam in lams:
        n = rng.poisson(lam, size=reps).astype(np.float64)
        out.append(float(kl_laplace(rng, n).mean()))
    return np.array(out)


def main():
    rng = np.random.default_rng(20261129)
    res = {"V": V, "a_dir": A_DIR, "kappa_bar": KAPPA_BAR, "H_bar": H_BAR}

    # ---- profile function and its two limits --------------------------------
    lams = np.logspace(-3, 4, 71)
    G = profile_G(rng, lams)
    res["profile"] = {"lambda": lams.tolist(), "G": G.tolist()}

    def c_star(s, Z):
        # c_* = Z^{-1/s} / s * int_0^inf lambda^{-1/s} G(lambda) d lambda
        t = np.log(lams)
        mid = np.trapezoid(lams ** (1.0 - 1.0 / s) * G, t)
        lo = KAPPA_BAR * lams[0] ** (1.0 - 1.0 / s) / (1.0 - 1.0 / s)   # G -> kappa_bar
        hi = (G[-1] * lams[-1]) * lams[-1] ** (-1.0 / s) * s            # G ~ const / lambda
        return (lo + mid + hi) * Z ** (-1.0 / s) / s

    # ---- Theorem 1: data scaling --------------------------------------------
    D_grid = [10 ** k for k in range(2, 8)] + [3 * 10 ** k for k in range(2, 7)]
    D_grid = sorted(D_grid)
    res["data"] = {}
    for s in (1.1, 1.5, 2.0):
        z = Zipf(s)
        rows = []
        for D in D_grid:
            reps = 40 if D <= 10_000 else (12 if D <= 300_000 else (5 if D <= 3_000_000 else 3))
            vals = [one_run(rng, z, D) for _ in range(reps)]
            ex = np.array([v[0] for v in vals])
            ks = np.array([v[1] for v in vals])
            EK = z.expected_distinct(D + 1)
            EM = z.expected_missing(D)
            rows.append({
                "D": D, "excess_mean": float(ex.mean()),
                "excess_se": float(ex.std(ddof=1) / math.sqrt(reps)),
                "K_mean": float(ks.mean()), "EK_Dplus1": EK, "EM_D": EM,
                "upper": (V - 1) * EK / (D + 1), "lower": KAPPA_BAR * EM,
            })
            print(f"s={s} D={D:>9} excess={rows[-1]['excess_mean']:.5f} "
                  f"lower={rows[-1]['lower']:.5f} upper={rows[-1]['upper']:.5f} "
                  f"K={rows[-1]['K_mean']:.0f} EK={EK:.0f}", flush=True)
        x = np.log([r["D"] for r in rows if r["D"] >= 10_000])
        y = np.log([r["excess_mean"] for r in rows if r["D"] >= 10_000])
        slope = float(np.polyfit(x, y, 1)[0])
        res["data"][str(s)] = {
            "rows": rows, "fitted_slope": slope, "theory_slope": -(s - 1) / s,
            "c_star": float(c_star(s, z.Z)), "Z": z.Z,
        }
        print(f"   fitted slope {slope:.4f}  theory {-(s-1)/s:.4f}  c*={res['data'][str(s)]['c_star']:.4f}",
              flush=True)

    # ---- classical regime: finitely many contexts ---------------------------
    res["finite"] = {}
    for k_total in (100, 10_000):
        z = Zipf(1.1, k_total=k_total)
        rows = []
        for D in D_grid:
            reps = 40 if D <= 10_000 else (12 if D <= 300_000 else 4)
            ex = np.array([one_run(rng, z, D)[0] for _ in range(reps)])
            rows.append({"D": D, "excess_mean": float(ex.mean()),
                         "clt": k_total * (V - 1) / (2.0 * D)})
            print(f"finite K={k_total} D={D:>9} excess={rows[-1]['excess_mean']:.6f} "
                  f"CLT={rows[-1]['clt']:.6f}", flush=True)
        res["finite"][str(k_total)] = rows

    # ---- Theorems 3 and 4: capacity and compute -----------------------------
    s = 1.5
    z = Zipf(s)
    m_grid = [int(round(10 ** (k / 4))) for k in range(0, 25)]      # 1 .. 10^6
    D_cap = sorted([10 ** k for k in range(2, 8)] + [3 * 10 ** k for k in range(2, 7)])
    table = {}
    for D in D_cap:
        reps = 30 if D <= 10_000 else (10 if D <= 1_000_000 else 4)
        acc = np.zeros(len(m_grid))
        for _ in range(reps):
            acc += np.array(one_run(rng, z, D, m_grid)[2])
        table[D] = (acc / reps).tolist()
        print(f"capacity sweep D={D} done", flush=True)
    res["capacity"] = {
        "s": s, "m_grid": m_grid, "D_grid": D_cap,
        "excess": {str(D): table[D] for D in D_cap},
        "infinite_data": [KAPPA_BAR * z.tail(m) for m in m_grid],
    }
    # compute frontier: best excess over (m, D) with m * D <= C
    front = []
    for logC in np.arange(3.0, 11.01, 0.5):
        C = 10 ** logC
        best = None
        for D in D_cap:
            for j, m in enumerate(m_grid):
                if m * D <= C * 1.0001:
                    e = table[D][j]
                    if best is None or e < best[0]:
                        best = (e, m, D)
        if best is not None:
            front.append({"C": C, "excess": best[0], "m": best[1], "D": best[2]})
    res["frontier"] = {"s": s, "rows": front, "theory_slope": -(s - 1) / (s + 1)}
    xs = np.log([r["C"] for r in front if 1e4 <= r["C"] <= 1e11])
    ys = np.log([r["excess"] for r in front if 1e4 <= r["C"] <= 1e11])
    res["frontier"]["fitted_slope"] = float(np.polyfit(xs, ys, 1)[0])
    print("frontier slope", res["frontier"]["fitted_slope"], "theory", res["frontier"]["theory_slope"])

    with open(sys.argv[1] if len(sys.argv) > 1 else "results.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
