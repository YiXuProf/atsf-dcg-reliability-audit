"""Controlled validation of the audit decision rule.

This is a small method-sanity experiment, not a paper benchmark. It tests
known-useful, known-redundant, and deliberately inconclusive spectral views
with the same paired full-versus-ablation logic used by the paper.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

TASKS = {
    "known_useful": {"spectral_effect": 1.35, "temporal_effect": 0.0},
    "known_redundant": {"spectral_effect": 0.0, "temporal_effect": 1.35},
    "inconclusive": {"spectral_effect": 0.07, "temporal_effect": 0.0},
}
TRUTH = {"known_useful": "retain", "known_redundant": "ablate", "inconclusive": "inconclusive"}


def make_task(task: str, seed: int, n: int) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    rng = np.random.default_rng(seed)
    temporal = rng.normal(size=n).astype(np.float32)
    spectral = rng.normal(size=n).astype(np.float32)
    spec = TASKS[task]
    score = spec["temporal_effect"] * temporal + spec["spectral_effect"] * spectral
    y = (score + rng.normal(size=n) > 0).astype(np.int64)
    x = np.stack([temporal, spectral], axis=1)
    order = rng.permutation(n)
    cut = int(0.7 * n)
    tr, te = order[:cut], order[cut:]
    return (torch.from_numpy(x[tr]), torch.from_numpy(x[te])), (torch.from_numpy(y[tr]), torch.from_numpy(y[te]))


def fit_linear(x: torch.Tensor, y: torch.Tensor, seed: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    model = torch.nn.Linear(x.shape[1], 2)
    opt = torch.optim.Adam(model.parameters(), lr=0.04, weight_decay=1e-3)
    for _ in range(160):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    return model


def accuracy(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        return float((model(x).argmax(1) == y).float().mean())


def ci95(values: np.ndarray) -> tuple[float, float]:
    mean = float(values.mean())
    if len(values) < 2:
        return mean, mean
    half = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean - half, mean + half


def verdict(values: np.ndarray, bound: float) -> tuple[str, float, float, float]:
    mean = float(values.mean())
    lo, hi = ci95(values)
    if lo > 0:
        return "retain", mean, lo, hi
    if lo >= -bound and hi <= bound:
        return "ablate", mean, lo, hi
    return "inconclusive", mean, lo, hi


def run(seeds: list[int], n: int, bound: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_seed, summary = [], []
    for task in TASKS:
        deltas = []
        for seed in seeds:
            (xtr, xte), (ytr, yte) = make_task(task, seed, n)
            full = fit_linear(xtr, ytr, seed)
            ablated = fit_linear(xtr[:, :1], ytr, seed + 10000)
            full_acc = accuracy(full, xte, yte)
            ablated_acc = accuracy(ablated, xte[:, :1], yte)
            delta = full_acc - ablated_acc
            deltas.append(delta)
            per_seed.append({"task": task, "seed": seed, "full_accuracy": full_acc,
                             "w_o_spectral_accuracy": ablated_acc,
                             "full_minus_w_o_spectral": delta})
        arr = np.asarray(deltas, dtype=float)
        v, mean, lo, hi = verdict(arr, bound)
        summary.append({"task": task, "known_truth": TRUTH[task], "audit_verdict": v,
                        "verdict_correct": v == TRUTH[task], "n_seeds": len(arr),
                        "mean_full_minus_w_o_spectral": mean, "ci95_low": lo,
                        "ci95_high": hi, "equivalence_bound": bound,
                        "wilcoxon_p": float(stats.wilcoxon(arr).pvalue) if not np.allclose(arr, 0) else 1.0})
    return pd.DataFrame(per_seed), pd.DataFrame(summary)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("output/controlled_audit_validation"))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 50)))
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--equivalence-bound", type=float, default=0.02)
    args = ap.parse_args()
    per_seed, summary = run(args.seeds, args.n, args.equivalence_bound)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.out_dir / "per_seed.csv", index=False)
    summary.to_csv(args.out_dir / "summary.csv", index=False)
    (args.out_dir / "protocol.json").write_text(json.dumps({
        "purpose": "controlled audit validation, not paper benchmark",
        "tasks": TASKS, "seeds": args.seeds, "n": args.n,
        "equivalence_bound": args.equivalence_bound,
        "decision_rule": "retain if CI lower > 0; ablate if CI entirely within +/- bound; otherwise inconclusive"
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    if not bool(summary["verdict_correct"].all()):
        raise SystemExit("controlled audit validation failed: incorrect verdict")


if __name__ == "__main__":
    main()
