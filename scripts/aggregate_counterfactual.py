#!/usr/bin/env python3
"""Aggregate per-seed counterfactual outputs; training seed is the unit."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, wilcoxon

def summarize(v):
    x=v.to_numpy(float); n=len(x); mean=float(x.mean())
    sd=float(x.std(ddof=1)) if n>1 else 0.0
    half=float(t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else 0.0
    return pd.Series({'n_seeds':n,'mean':mean,'sd':sd,
                      'ci95_low':mean-half,'ci95_high':mean+half})

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-root',required=True)
    ap.add_argument('--output-dir',required=True)
    a=ap.parse_args(argv); root=Path(a.input_root); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    dirs=sorted(root.glob('nppad_atsf_full_seed*'))
    if not dirs: raise SystemExit(f'no seed directories under {root}')
    if len(dirs) < 2: raise SystemExit('at least two seed directories are required for paired aggregation')
    frames=[]; aligns=[]
    for d in dirs:
        try: seed=int(d.name.rsplit('seed',1)[1])
        except ValueError as e: raise SystemExit(f'invalid seed directory: {d.name}') from e
        m=d/'intervention_metrics.csv'; z=d/'degradation_response_alignment.csv'
        if not m.is_file() or not z.is_file(): raise SystemExit(f'missing outputs in {d}')
        x=pd.read_csv(m); x.insert(0,'seed',seed); frames.append(x)
        y=pd.read_csv(z); y.insert(0,'seed',seed); aligns.append(y)
    raw=pd.concat(frames,ignore_index=True); align=pd.concat(aligns,ignore_index=True)
    raw.to_csv(out/'all_seed_intervention_metrics.csv',index=False); align.to_csv(out/'all_seed_degradation_alignment.csv',index=False)
    metrics=['accuracy','macro_f1','accuracy_delta','prediction_agreement','js_divergence','logit_correlation','confidence_delta']
    chunks=[]
    for metric in metrics:
        s=raw.groupby(['condition','intervention'])[metric].apply(summarize).unstack().reset_index(); s.insert(2,'metric',metric); chunks.append(s)
    summary=pd.concat(chunks,ignore_index=True); summary.to_csv(out/'all_conditions_summary.csv',index=False)
    clean=raw[raw.condition=='clean']
    summary[(summary.condition=='clean') & summary.metric.isin(['accuracy','macro_f1','prediction_agreement','js_divergence'])].to_csv(out/'Table_counterfactual_clean_10seeds.csv',index=False)
    base=clean[clean.intervention=='original'].set_index('seed').accuracy; rows=[]
    for name,part in clean.groupby('intervention'):
        if name=='original': continue
        delta=part.set_index('seed').accuracy.reindex(base.index)-base
        stat,p=wilcoxon(delta,alternative='two-sided',method='auto')
        rows.append({'intervention':name,'mean_accuracy_delta':float(delta.mean()),'sd_accuracy_delta':float(delta.std(ddof=1)),'seeds_harmed':int((delta<0).sum()),'seeds_improved':int((delta>0).sum()),'wilcoxon_statistic':float(stat),'p_two_sided':float(p)})
    tests=pd.DataFrame(rows); order=np.argsort(tests.p_two_sided.to_numpy()); sp=tests.p_two_sided.to_numpy()[order]; adj=np.maximum.accumulate(np.minimum(1.0,sp*(len(tests)-np.arange(len(tests))))); holm=np.empty(len(tests)); holm[order]=adj; tests['p_holm']=holm; tests.to_csv(out/'Table_counterfactual_paired_tests.csv',index=False)
    align.groupby(['component','condition'])[['response_shift','response_magnitude','utility_drop']].agg(['mean','std']).reset_index().to_csv(out/'Table_degradation_alignment_10seeds.csv',index=False)
    protocol={'seeds':sorted(raw.seed.unique().tolist()),'n_seeds':int(raw.seed.nunique()),'unit_of_inference':'training seed','interval':'two-sided t 95% CI','paired_test':'two-sided Wilcoxon signed-rank with Holm correction','source':'run_counterfactual_interventions.py'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8'); print(f"[done] aggregated {protocol['n_seeds']} seeds -> {out}")
if __name__=='__main__': main()
