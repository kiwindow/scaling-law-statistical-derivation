#!/usr/bin/env python3
"""Figures for the paper, drawn from results.json (see sim_scaling.py)."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

res = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results.json"))
out = sys.argv[2] if len(sys.argv) > 2 else "."
V = res["V"]
KB = res["kappa_bar"]

BLUE, ORANGE, GREEN = "#2a78d6", "#d9622b", "#1f9d73"
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
SEQ = ["#84b9f3", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def loglog(ax):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="major")
    ax.grid(False, which="minor")
    ax.minorticks_off()


# ---------------------------------------------------------------- Figure 1
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.9))
marks = {"1.1": "o", "1.5": "s", "2.0": "^"}
cols = {"1.1": BLUE, "1.5": ORANGE, "2.0": GREEN}
for s in ("1.1", "1.5", "2.0"):
    d = res["data"][s]
    D = np.array([r["D"] for r in d["rows"]], float)
    y = np.array([r["excess_mean"] for r in d["rows"]])
    alpha = -d["theory_slope"]
    a.plot(D, d["c_star"] * D ** (-alpha), color=cols[s], lw=1.4, zorder=2)
    a.plot(D, y, marks[s], color=cols[s], mec="white", mew=0.6, zorder=3,
           label=rf"$s={s}$:  $\alpha_D={alpha:.3f}$")
loglog(a)
a.set_xlabel(r"training tokens $D$")
a.set_ylabel(r"reducible loss  $\mathbb{E}L_D - H$  (nats)")
a.set_title("(a) Data scaling for three Zipf exponents", loc="left")
a.legend(loc="lower left", handletextpad=0.3)

d = res["data"]["1.5"]
D = np.array([r["D"] for r in d["rows"]], float)
up = np.array([r["upper"] for r in d["rows"]])
lo = np.array([r["lower"] for r in d["rows"]])
y = np.array([r["excess_mean"] for r in d["rows"]])
b.fill_between(D, lo, up, color=ORANGE, alpha=0.13, lw=0, zorder=1)
b.plot(D, up, color=ORANGE, lw=1.0, ls=(0, (4, 2)), zorder=2)
b.plot(D, lo, color=ORANGE, lw=1.0, ls=(0, (1, 1.5)), zorder=2)
b.plot(D, y, "s", color=ORANGE, mec="white", mew=0.6, zorder=3)
loglog(b)
b.set_xlabel(r"training tokens $D$")
b.set_title(r"(b) The sandwich of Theorem 1,  $s=1.5$", loc="left")
b.text(0.97, 0.96, r"dashed: upper bound" + "\n" + r"$(V-1)\,\mathbb{E}K_{D+1}/(D+1)$",
       transform=b.transAxes, fontsize=8, color=INK, ha="right", va="top")
b.text(0.04, 0.05, r"dotted: lower bound  $\bar\kappa\,\mathbb{E}M_D$",
       transform=b.transAxes, fontsize=8, color=INK, ha="left", va="bottom")
b.text(D[2] * 1.5, y[2] * 1.25, "Monte Carlo", fontsize=8, color=INK, ha="left", va="bottom")
fig.tight_layout(w_pad=1.6)
fig.savefig(f"{out}/fig1_data_scaling.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.9))
lam = np.array(res["profile"]["lambda"])
G = np.array(res["profile"]["G"])
a.plot(lam, np.full_like(lam, KB), color=MUTED, lw=1.0, ls=(0, (1, 1.5)))
a.plot(lam[lam > 0.5], (V - 1) / (2 * lam[lam > 0.5]), color=MUTED, lw=1.0, ls=(0, (4, 2)))
a.plot(lam, G, color=BLUE, lw=1.8)
loglog(a)
a.set_ylim(2e-4, 2.5)
a.set_xlabel(r"expected visits to a context  $\lambda = D\pi_c$")
a.set_ylabel(r"per-context loss  $G(\lambda)$  (nats)")
a.set_title("(a) One context: from ignorance to the CLT", loc="left")
a.text(1.3e-3, KB * 0.62, r"unseen:  $G\to\bar\kappa$", fontsize=8, va="top")
a.text(200, (V - 1) / 400 * 2.2, "CLT regime:\n" + r"$G\simeq(V-1)/(2\lambda)$", fontsize=8,
       va="bottom", ha="left")

D_all = np.array([r["D"] for r in res["data"]["1.1"]["rows"]], float)
y_inf = np.array([r["excess_mean"] for r in res["data"]["1.1"]["rows"]])
b.plot(D_all, y_inf, "o-", color=BLUE, mec="white", mew=0.6, lw=1.4)
for k, c, m in (("10000", ORANGE, "s"), ("100", GREEN, "^")):
    rows = res["finite"][k]
    Dk = np.array([r["D"] for r in rows], float)
    yk = np.array([r["excess_mean"] for r in rows])
    ck = np.array([r["clt"] for r in rows])
    keep = ck < 0.06
    b.plot(Dk[keep], ck[keep], color=MUTED, lw=1.0, ls=(0, (4, 2)), zorder=2)
    b.plot(Dk, yk, m + "-", color=c, mec="white", mew=0.6, lw=1.4, zorder=3)
loglog(b)
b.set_xlabel(r"training tokens $D$")
b.set_ylabel(r"reducible loss (nats)")
b.set_title("(b) Finite versus unbounded context inventories", loc="left")
b.set_ylim(2e-5, 2.0)
b.text(3e3, 0.6, r"unbounded,  $s=1.1$:  slope $-0.09$", fontsize=8, color=INK, va="bottom")
b.text(2.2e3, 0.012, r"$K=10^2$", fontsize=8, color=INK, ha="right")
b.text(1.6e6, 0.045, r"$K=10^4$", fontsize=8, color=INK, ha="left")
b.text(1.3e2, 7e-5, "dashed: classical CLT rate\n" + r"$K(V-1)/(2D)$,  slope $-1$",
       fontsize=8, color=MUTED, va="bottom")
fig.tight_layout(w_pad=1.6)
fig.savefig(f"{out}/fig2_regimes.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.9))
cap = res["capacity"]
m = np.array(cap["m_grid"], float)
s = cap["s"]
for i, Dv in enumerate([10 ** k for k in range(2, 8)]):
    y = np.array(cap["excess"][str(Dv)])
    a.plot(m, y, color=SEQ[i], lw=1.5)
    a.text(m[-1] * 1.35, y[-1], rf"$D=10^{{{int(np.log10(Dv))}}}$", fontsize=7.5, va="center",
           color=INK)
a.plot(m, cap["infinite_data"], color=INK, lw=1.0, ls=(0, (4, 2)))
a.text(1.3, 6e-4, r"dashed:  $D=\infty$," + "\n" + r"$\bar\kappa\,T(m)\propto m^{-(s-1)}$",
       fontsize=8, ha="left", va="bottom")
loglog(a)
a.set_xlim(0.8, 3e7)
a.set_xlabel(r"stored contexts  $m = N/(V-1)$")
a.set_ylabel(r"reducible loss (nats)")
a.set_title(rf"(a) Model-size scaling,  $s={s}$", loc="left")

fr = res["frontier"]["rows"]
C = np.array([r["C"] for r in fr])
e = np.array([r["excess"] for r in fr])
ref_i = len(C) // 2
b.plot(C, e[ref_i] * (C / C[ref_i]) ** res["frontier"]["theory_slope"], color=MUTED, lw=1.0,
       ls=(0, (4, 2)))
b.plot(C, e, "o", color=BLUE, mec="white", mew=0.6)
loglog(b)
b.set_xlabel(r"compute budget  $C = m\,D$")
b.set_title(rf"(b) Compute-optimal frontier,  $s={s}$", loc="left")
b.text(0.96, 0.93, r"dashed: slope $-(s-1)/(s+1)=-0.20$" + "\n" +
       rf"fitted slope ${res['frontier']['fitted_slope']:.2f}$",
       transform=b.transAxes, ha="right", va="top", fontsize=8, color=INK)
fig.tight_layout(w_pad=1.6)
fig.savefig(f"{out}/fig3_capacity_compute.pdf")
plt.close(fig)
print("figures written")

# ---------------------------------------------------------------- Figure 4
import os
rule_path = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "results.json")),
                         "results_rule.json")
rr = json.load(open(rule_path))
fig, a = plt.subplots(1, 1, figsize=(4.4, 3.0))
D = np.array([r["D"] for r in rr["rows"]], float)
tab = np.array([r["tabular"] for r in rr["rows"]])
rul = np.array([r["rule"] for r in rr["rows"]])
clt = np.array([r["clt"] for r in rr["rows"]])
a.axhline(rr["redundancy"], color=MUTED, lw=1.0, ls=(0, (1, 1.5)))
keep = clt < 0.05
a.plot(D[keep], clt[keep], color=MUTED, lw=1.0, ls=(0, (4, 2)), zorder=2)
a.plot(D, tab, "o-", color=BLUE, mec="white", mew=0.6, lw=1.4, zorder=3)
a.plot(D, rul, "s-", color=ORANGE, mec="white", mew=0.6, lw=1.4, zorder=3)
loglog(a)
a.set_ylim(1.5e-5, 2.0)
a.set_xlabel(r"training tokens $D$")
a.set_ylabel(r"reducible loss (nats)")
a.text(1.2e2, rr["redundancy"] * 1.18, r"redundancy $R=\log V-H$", fontsize=8, va="bottom")
a.text(2.5e5, 0.036, "tabular learner\n" + rf"slope ${rr['slope_tabular']:.2f}$", fontsize=8, va="bottom")
a.text(1.6e3, 1.1e-3, "class-informed learner\n" + rf"slope ${rr['slope_rule']:.2f}$", fontsize=8,
       va="top", ha="left")
a.text(1.2e2, 2.2e-5, r"dashed: $K(V-1)/(2D)$", fontsize=8, color=MUTED, va="bottom")
fig.tight_layout()
fig.savefig(f"{out}/fig4_rule.pdf")
plt.close(fig)
print("figure 4 written")
