"""Deterministic component interventions for an already trained ATSF-DCG.

Calibration statistics come only from the training split.  Evaluation-split
sample permutations are created globally before batching, so results do not
depend on evaluation batch size.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import degradation as deg
from .train import _make_loader
from .utils import accuracy_macro_f1


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


@torch.no_grad()
def _baseline_arrays(model, X, y, batch_size, device):
    model.eval()
    out = {k: [] for k in ("logits", "alpha", "G")}
    for xb, yb in _make_loader(X, y, batch_size, False, device):
        xb = xb.to(device)
        labels = yb.to(device) if getattr(model, "fusion", None) == "fixed_class" else None
        logits, cache = model(xb, labels)
        out["logits"].append(logits.cpu().numpy())
        for key in ("alpha", "G"):
            if cache[key] is not None:
                out[key].append(cache[key].cpu().numpy())
    return {k: (np.concatenate(v) if v else None) for k, v in out.items()}


@torch.no_grad()
def calibrate(model, X_train, y_train, batch_size, device):
    """Training-only component means, retaining channel/time structure."""
    model.eval()
    sums, count = {}, 0
    for xb, yb in _make_loader(X_train, y_train, batch_size, False, device):
        xb = xb.to(device)
        labels = yb.to(device) if getattr(model, "fusion", None) == "fixed_class" else None
        _, c = model(xb, labels)
        for key in ("H_t", "H_f", "alpha", "G"):
            if c[key] is not None:
                value = c[key].double().sum(dim=0, keepdim=True).cpu()
                sums[key] = value if key not in sums else sums[key] + value
        count += len(xb)
    return {k: (v / count).float().numpy() for k, v in sums.items()}


def _conditions(model, cal, base, X, seed):
    n = len(X)
    rng = np.random.RandomState(seed + 24_681)
    sample_perm = rng.permutation(n)
    time_perm = rng.permutation(base["G"].shape[-1]) if base["G"] is not None else None
    channel_perm = rng.permutation(base["G"].shape[1]) if base["G"] is not None else None
    specs = [{"name": "original"}]
    if getattr(model.cfg, "use_spectral", False):
        specs += [
            {"name": "spectral_zero", "spectral_override": np.zeros_like(cal["H_f"])},
            {"name": "spectral_train_mean", "spectral_override": cal["H_f"]},
            {"name": "spectral_sample_permutation", "spectral_input_all": X[sample_perm]},
        ]
    if getattr(model.cfg, "use_temporal", False):
        specs.append({"name": "temporal_sample_permutation", "temporal_input_all": X[sample_perm]})
    if base["alpha"] is not None:
        a = base["alpha"]
        specs += [
            {"name": "alpha_train_mean", "alpha_all": np.broadcast_to(cal["alpha"], a.shape)},
            {"name": "alpha_uniform_0p5", "alpha_all": np.full_like(a, 0.5)},
            {"name": "alpha_sample_permutation", "alpha_all": a[sample_perm]},
            {"name": "alpha_time_permutation", "alpha_all": a[..., time_perm]},
            {"name": "alpha_reverse", "alpha_all": 1.0 - a},
        ]
    if base["G"] is not None:
        g = base["G"]
        specs += [
            {"name": "gate_identity", "gate_all": np.ones_like(g)},
            {"name": "gate_train_mean", "gate_all": np.broadcast_to(cal["G"], g.shape)},
            {"name": "gate_channel_permutation", "gate_all": g[:, channel_perm, :]},
            {"name": "gate_time_permutation", "gate_all": g[..., time_perm]},
        ]
    return specs


@torch.no_grad()
def _infer(model, X, y, spec, batch_size, device):
    logits = []
    model.eval()
    for start in range(0, len(y), batch_size):
        stop = min(start + batch_size, len(y))
        xb = torch.from_numpy(np.ascontiguousarray(X[start:stop])).float().to(device)
        yb = torch.from_numpy(y[start:stop]).long().to(device)
        iv = {}
        for key, all_key in (("temporal_input", "temporal_input_all"),
                             ("spectral_input", "spectral_input_all"),
                             ("alpha_override", "alpha_all"),
                             ("gate_override", "gate_all")):
            if all_key in spec:
                iv[key] = torch.from_numpy(np.ascontiguousarray(spec[all_key][start:stop])).to(device)
        for key in ("temporal_override", "spectral_override"):
            if key in spec:
                iv[key] = torch.from_numpy(spec[key]).to(device)
        labels = yb if getattr(model, "fusion", None) == "fixed_class" else None
        z, _ = model(xb, labels, intervention=iv or None)
        logits.append(z.cpu().numpy())
    return np.concatenate(logits)


def _metric_row(name, y, logits, ref_logits):
    pred, ref_pred = logits.argmax(1), ref_logits.argmax(1)
    acc, f1 = accuracy_macro_f1(y, pred)
    p, q = _softmax(logits), _softmax(ref_logits)
    m = 0.5 * (p + q)
    eps = 1e-12
    js = 0.5 * np.sum(p * np.log((p + eps) / (m + eps)), axis=1)
    js += 0.5 * np.sum(q * np.log((q + eps) / (m + eps)), axis=1)
    flat_a, flat_b = logits.ravel(), ref_logits.ravel()
    corr = np.corrcoef(flat_a, flat_b)[0, 1] if flat_a.std() and flat_b.std() else np.nan
    return {
        "intervention": name, "accuracy": acc, "macro_f1": f1,
        "accuracy_delta": acc - accuracy_macro_f1(y, ref_pred)[0],
        "prediction_agreement": float((pred == ref_pred).mean()),
        "js_divergence": float(js.mean()), "logit_correlation": float(corr),
        "confidence_delta": float(p.max(1).mean() - q.max(1).mean()),
    }, pred


def evaluate_condition(model, X, y, cal, batch_size, device, seed, condition):
    base = _baseline_arrays(model, X, y, batch_size, device)
    rows, class_rows = [], []
    for spec in _conditions(model, cal, base, X, seed):
        logits = base["logits"] if spec["name"] == "original" else _infer(
            model, X, y, spec, batch_size, device)
        row, pred = _metric_row(spec["name"], y, logits, base["logits"])
        row["condition"] = condition
        rows.append(row)
        ref_pred = base["logits"].argmax(1)
        for cls in np.unique(y):
            mask = y == cls
            class_rows.append({"condition": condition, "intervention": spec["name"],
                               "class_id": int(cls), "n": int(mask.sum()),
                               "disagreement": float((pred[mask] != ref_pred[mask]).mean())})
    diagnostics = {
        "condition": condition,
        "alpha_mean": float(base["alpha"].mean()) if base["alpha"] is not None else None,
        "gate_mean": float(base["G"].mean()) if base["G"] is not None else None,
    }
    return rows, class_rows, diagnostics


def run_counterfactual_suite(model, bundle, cfg, out_dir, include_degradations=True):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cal = calibrate(model, bundle.X_train, bundle.y_train, cfg.batch_size, cfg.device)
    all_rows, all_class, diagnostics = [], [], []
    conditions = [("clean", bundle.X_test)]
    if include_degradations:
        for i, name in enumerate(deg.DEGRADATION_NAMES):
            rng = np.random.RandomState(cfg.seed + deg.SEED_OFFSET + i)
            conditions.append((name, deg.apply_degradation(bundle.X_test, name, rng).astype(np.float32)))
    for name, X in conditions:
        rows, class_rows, diag = evaluate_condition(
            model, X, bundle.y_test, cal, cfg.batch_size, cfg.device, cfg.seed, name)
        all_rows.extend(rows); all_class.extend(class_rows); diagnostics.append(diag)
    detail = pd.DataFrame(all_rows)
    detail.to_csv(out / "intervention_metrics.csv", index=False)
    pd.DataFrame(all_class).to_csv(out / "classwise_disagreement.csv", index=False)
    diag_df = pd.DataFrame(diagnostics)
    diag_df.to_csv(out / "component_response.csv", index=False)
    # Does a mechanism respond most where its intact-model utility is high?
    # Utility is the accuracy loss caused by a neutral replacement.  Response
    # is the absolute shift of the mechanism's observed mean from clean.
    clean_diag = diag_df.loc[diag_df.condition == "clean"].iloc[0]
    alignment_rows = []
    for component, indicator, neutral in (
            ("router", "alpha_mean", "alpha_uniform_0p5"),
            ("gate", "gate_mean", "gate_identity")):
        if indicator not in diag_df or pd.isna(clean_diag[indicator]):
            continue
        for condition in diag_df.loc[diag_df.condition != "clean", "condition"]:
            part = detail[detail.condition == condition].set_index("intervention")
            if neutral not in part.index or "original" not in part.index:
                continue
            observed = float(diag_df.loc[diag_df.condition == condition, indicator].iloc[0])
            alignment_rows.append({
                "component": component, "condition": condition,
                "response_shift": observed - float(clean_diag[indicator]),
                "response_magnitude": abs(observed - float(clean_diag[indicator])),
                "utility_drop": float(part.loc["original", "accuracy"] -
                                      part.loc[neutral, "accuracy"]),
                "neutral_intervention": neutral,
            })
    alignment = pd.DataFrame(alignment_rows)
    alignment.to_csv(out / "degradation_response_alignment.csv", index=False)
    summaries = []
    for component, part in alignment.groupby("component") if len(alignment) else []:
        summaries.append({
            "component": component, "n_conditions": int(len(part)),
            "pearson_response_utility": float(part.response_magnitude.corr(part.utility_drop,
                                                                            method="pearson")),
            "spearman_response_utility": float(part.response_magnitude.corr(part.utility_drop,
                                                                             method="spearman")),
        })
    pd.DataFrame(summaries).to_csv(out / "degradation_alignment_summary.csv", index=False)
    clean = detail[detail.condition == "clean"].copy()
    clean.to_csv(out / "clean_summary.csv", index=False)
    clean[["intervention", "accuracy", "macro_f1", "accuracy_delta",
           "prediction_agreement", "js_divergence", "logit_correlation",
           "confidence_delta"]].to_csv(out / "paper_counterfactual_table.csv",
                                        index=False)
    _make_figure(clean, alignment, out)
    protocol = {
        "seed": int(cfg.seed), "calibration_split": "train",
        "permutation_scope": "entire evaluation split before batching",
        "conditions": [x[0] for x in conditions],
        "alignment_definition": ("Across degradations: absolute alpha/gate mean shift "
                                 "versus accuracy loss under its neutral intervention."),
        "interpretation_guard": ("Intervention sensitivity measures intact-model utility; "
                                 "it is not equivalent to retrained ablation."),
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    return detail


def _make_figure(clean: pd.DataFrame, alignment: pd.DataFrame, out: Path):
    """Compact, editable publication candidate; raw CSV remains authoritative."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = clean[clean.intervention != "original"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    y = np.arange(len(shown))
    axes[0].barh(y, 100.0 * shown.accuracy_delta, color="#2878B5")
    axes[0].set_yticks(y, shown.intervention.str.replace("_", " "))
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_xlabel("Accuracy change (percentage points)")
    axes[0].set_title("Intact-model interventions")
    axes[0].invert_yaxis()
    if len(alignment):
        colors = {"router": "#D95319", "gate": "#3A923A"}
        for component, part in alignment.groupby("component"):
            axes[1].scatter(100.0 * part.response_magnitude,
                            100.0 * part.utility_drop, label=component,
                            color=colors.get(component), s=38)
        axes[1].legend(frameon=False)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Mechanism response magnitude (percentage points)")
    axes[1].set_ylabel("Neutral-intervention accuracy loss (percentage points)")
    axes[1].set_title("Degradation-response alignment")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"counterfactual_audit.{ext}", dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
