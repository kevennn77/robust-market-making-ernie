# Robust Market Making with ERNIE

Multi-agent reinforcement learning for market making in quantitative finance, implementing **ERNIE** (Adversarially-Regularized Policy Improvement) on top of MAPPO.

Based on: *ERNIE: Robustness Through Smoothness* — [arXiv:2310.10810](https://arxiv.org/2310.10810).

## What it does

A market-making agent (MAPPO) quotes bid/ask prices in a Limit Order Book environment while adversarial perturbations try to exploit its policy. ERNIE adds an adversarial-regularization term so the policy stays smooth under input perturbation — the market maker keeps quoting under stress instead of blowing up.

## Results (gold futures data)

| Metric | Baseline MAPPO | MAPPO + ERNIE |
|---|---------------:|--------------:|
| Max drawdown | 8,656.0 | **886.8** |
| VaR (95%) | −8.07 | **−2.14** |
| Sortino ratio | −0.052 | **−0.007** |
| Total return | −8,650.7 | −1,667.6 |

**Reading:** neither policy is profitable out-of-sample — this is a *robustness* study, not a trading strategy. The finding is that adversarial regularization **reduces tail risk ~10×** (drawdown, VaR) relative to the unregularized baseline, and degrades gracefully under regime shifts (see `thesis_regime_shift.png`).

- `agent.py` — MAPPO agents, adversary, ERNIE regularization
- `env.py` — LOB market-making environment on real gold-futures data
- `train.py` / `evaluate.py` — training and risk-metric evaluation
- `thesis_eval.py` — full evaluation suite incl. regime-shift tests
- `risk_table.md` — the results table above; `thesis_*.png` — evaluation charts

## Reproduce

```bash
conda env create -f environment.yml
python train.py --algo mapppo          # baseline
python train.py --algo ernie           # ERNIE-regularized
python thesis_eval.py                  # risk table + regime-shift plots
```

---
Applied Machine Learning course project, Xiamen University Malaysia (BE Artificial Intelligence). Checkpoints not included; retrain with the commands above.
