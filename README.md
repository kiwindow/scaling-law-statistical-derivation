# Scaling laws from the law of large numbers, the central limit theorem and Zipf's law

Simulation code for the paper

> K. Iwadoh, *Neural Scaling Laws from the Law of Large Numbers, the Central Limit Theorem and Zipf's Law: A statistical derivation for next-token prediction* (2026).

The paper studies a tabular next-token learner that keeps smoothed counts for every context.
Contexts follow Zipf's law with exponent `s > 1`. The reducible cross-entropy loss then scales as

| Resource | Law | Exponent |
|---|---|---|
| Training tokens `D` | `E[L] - H ~ D^(-a_D)` | `a_D = (s-1)/s` |
| Parameters `N` | `L - H ~ N^(-a_N)` | `a_N = s-1` |
| Compute `C = N*D` | `E[L] - H ~ C^(-a_C)` | `a_C = (s-1)/(s+1)` |

This repository contains the Monte Carlo experiments that check these laws and the scripts that draw the figures of the paper.

## Files

| File | Purpose |
|---|---|
| `sim_scaling.py` | Main experiment. Data scaling for `s = 1.1, 1.5, 2`, the occupancy bounds, finite context inventories, model-size scaling, the compute-optimal frontier, the profile function `G` and the sharp constant `c*`. Feeds Figures 1 to 3. |
| `sim_rule.py` | One source, two learners. A tabular learner and a class-informed learner see the same Zipfian data whose contexts fall into `K = 100` classes. Feeds Figure 4. |
| `make_figures.py` | Draws Figures 1 to 4 from the result files. |
| `make_figures_ja.py` | Same figures with Japanese labels. Needs the Noto Serif CJK JP font. Edit the font path near the top of the script for your system. |
| `results/results.json` | Output of `sim_scaling.py` used in the paper. |
| `results/results_rule.json` | Output of `sim_rule.py` used in the paper. |
| `results/sim_log.txt`, `results/sim_rule_log.txt` | Console logs of the two runs. |

## Requirements

Python 3.9 or later with

```
numpy >= 2.0
scipy
matplotlib
```

Install them with `pip install -r requirements.txt`.

## Reproducing the results

```bash
python3 sim_scaling.py results/results.json        # about 1 minute
python3 sim_rule.py    results/results_rule.json   # about 10 seconds
mkdir -p figs
python3 make_figures.py results/results.json figs
```

The random seeds are fixed, so the runs reproduce the stored result files.
`sim_scaling.py` holds a few million contexts in memory at its largest data size and needs less than 1 GB of RAM.

## Main numbers

Fitted slopes of the reducible loss against `D`, for `D` between `10^4` and `10^7`:

| `s` | Fitted | Theory `-(s-1)/s` |
|---|---|---|
| 1.1 | -0.0908 | -0.0909 |
| 1.5 | -0.333 | -0.333 |
| 2.0 | -0.498 | -0.500 |

Compute-optimal frontier at `s = 1.5`: fitted slope -0.20, theory `-(s-1)/(s+1) = -0.20`.

One source, two learners at `s = 1.5`, `K = 100`: the tabular learner has slope -0.33 and the class-informed learner has slope -1.00.

## 日本語による説明

論文「大数の法則、中心極限定理、Zipf則から導くニューラル・スケーリング則」の数値検証に用いたコードです。

- `sim_scaling.py`: 本体のシミュレーション (図1〜3)
- `sim_rule.py`: 表型学習器と類を知る学習器の比較 (図4)
- `make_figures.py`、`make_figures_ja.py`: 図の作成 (英語ラベル、日本語ラベル)
- `results/`: 論文で使用した結果とログ

上の「Reproducing the results」の 4 行を順に実行すると、論文中の数値と図を再現できます。

## License

MIT. See `LICENSE`.
