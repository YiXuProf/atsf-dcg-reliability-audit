from __future__ import annotations

import tempfile
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atsf_dcg.counterfactual import calibrate, evaluate_condition, run_counterfactual_suite
from atsf_dcg.data import make_synthetic
from atsf_dcg.model import ATSFDCG
from atsf_dcg.train import train_one
from atsf_dcg.utils import ExpConfig


def main():
    bundle = make_synthetic(n_classes=3, runs_per_class=3, n_channels=8,
                            window=32, stride=16, seed=7)
    cfg = replace(ExpConfig(name="full"), epochs=1, patience=1,
                  batch_size=32, seed=42, device="cpu")
    result = train_one(cfg, bundle, return_model=True)
    model = result["model"].eval()
    x = torch.from_numpy(bundle.X_test[:4]).float()
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x, intervention={})
    assert torch.equal(a, b), "empty intervention must preserve default logits exactly"

    cal = calibrate(model, bundle.X_train, bundle.y_train, cfg.batch_size, "cpu")
    rows1, _, _ = evaluate_condition(model, bundle.X_test, bundle.y_test,
                                     cal, cfg.batch_size, "cpu", 42, "clean")
    rows2, _, _ = evaluate_condition(model, bundle.X_test, bundle.y_test,
                                     cal, cfg.batch_size, "cpu", 42, "clean")
    pd.testing.assert_frame_equal(pd.DataFrame(rows1), pd.DataFrame(rows2))
    names = {r["intervention"] for r in rows1}
    assert {"spectral_zero", "temporal_sample_permutation", "alpha_reverse",
            "gate_identity"} <= names
    numeric = pd.DataFrame(rows1).select_dtypes(include=[np.number]).to_numpy()
    assert np.isfinite(numeric).all()

    out = Path(tempfile.mkdtemp(prefix="counterfactual_test_"))
    run_counterfactual_suite(model, bundle, cfg, out, include_degradations=False)
    for name in ("intervention_metrics.csv", "clean_summary.csv",
                 "classwise_disagreement.csv", "component_response.csv",
                 "degradation_response_alignment.csv",
                 "degradation_alignment_summary.csv",
                 "paper_counterfactual_table.csv", "counterfactual_audit.png",
                 "counterfactual_audit.svg",
                 "protocol.json"):
        assert (out / name).is_file()
    print(f"[test] counterfactual suite OK: {out}")


if __name__ == "__main__":
    main()
