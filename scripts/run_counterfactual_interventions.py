#!/usr/bin/env python3
"""Train one full model, then run the ISA counterfactual audit suite."""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atsf_dcg.counterfactual import run_counterfactual_suite
from atsf_dcg.data import load_nppad, make_synthetic
from atsf_dcg.data_paderborn import load_paderborn, make_synthetic_paderborn
from atsf_dcg.data_tep import load_tep, make_synthetic_tep
from atsf_dcg.run_experiments import build_configs
from atsf_dcg.train import train_one


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=("nppad", "tep", "paderborn"), default="nppad")
    ap.add_argument("--data-root")
    ap.add_argument("--arch", choices=("atsf",), default="atsf",
                    help="counterfactual interventions currently support ATSF-DCG only")
    ap.add_argument("--config", default="full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--stride", type=int)
    ap.add_argument("--tep-runs", type=int, nargs=3, default=(22, 5, 5))
    ap.add_argument("--split-unit", choices=("run", "bearing"), default="run")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-degradations", action="store_true")
    ap.add_argument("--out-dir", default="output/counterfactual_interventions")
    args = ap.parse_args(argv)
    if args.smoke:
        args.synthetic = True
    stride = args.stride or (64 if args.dataset == "nppad" else 128)
    if args.synthetic:
        kw = dict(n_classes=6, runs_per_class=3, seed=0) if args.smoke else dict(seed=0)
        if args.dataset == "nppad":
            bundle = make_synthetic(n_channels=16, **kw) if args.smoke else make_synthetic(**kw)
        elif args.dataset == "tep":
            bundle = make_synthetic_tep(n_channels=16, **kw) if args.smoke else make_synthetic_tep(**kw)
        else:
            bundle = make_synthetic_paderborn(n_samples=512, split_unit=args.split_unit, **kw)
    else:
        if not args.data_root:
            ap.error("--data-root is required unless --synthetic/--smoke is used")
        if args.dataset == "nppad":
            bundle = load_nppad(args.data_root, args.window, stride)
        elif args.dataset == "tep":
            bundle = load_tep(args.data_root, args.window, stride,
                              runs_per_class=tuple(args.tep_runs), split_seed=42)
        else:
            bundle = load_paderborn(args.data_root, args.window, stride,
                                    split_seed=42, split_unit=args.split_unit)
    configs = {c.name: c for c in build_configs(smoke=False, arch=args.arch)}
    if args.config not in configs:
        ap.error(f"unknown config {args.config!r}; choose from {sorted(configs)}")
    epochs = 2 if args.smoke else args.epochs
    cfg = replace(configs[args.config], seed=args.seed, epochs=epochs,
                  patience=min(configs[args.config].patience, epochs))
    print(f"[train] dataset={args.dataset} config={cfg.name} seed={cfg.seed} "
          f"epochs={epochs} device={cfg.device}", flush=True)
    result = train_one(cfg, bundle, return_model=True, arch=args.arch)
    run_dir = Path(args.out_dir) / f"{args.dataset}_{args.arch}_{cfg.name}_seed{args.seed}"
    detail = run_counterfactual_suite(result["model"], bundle, cfg, run_dir,
                                      include_degradations=not args.no_degradations)
    print(f"[done] {len(detail)} condition/intervention rows -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
