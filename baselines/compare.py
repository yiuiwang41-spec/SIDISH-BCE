"""Pair predictions by locked outer split and patient, then bootstrap by label."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

import argparse, sys, runpy
if sys.argv[1:]==["--bundle"]:
    runpy.run_path(str(Path(__file__).with_name("compare209.py")))
    raise SystemExit
from SIDISH.settings import bulk_input, config

parser = argparse.ArgumentParser()
parser.add_argument("--linear", type=Path, required=True)
parser.add_argument("--trees", type=Path, required=True)
parser.add_argument("--sidish-predictions", type=Path, required=True)
args = parser.parse_args()
cfg = config()
q, folds, hashes = bulk_input(cfg)
basefiles = [directory / (f["tag"] + ".tsv") for directory in (args.linear, args.trees) for f in folds]
paths = basefiles + [args.sidish_predictions / f"{arm}_209_{fold['tag']}.tsv"
                     for arm in cfg["branches"] for fold in folds]
lock={}
rows=[]
for p in paths:
    lock[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    t=pd.read_table(p,dtype={"id":str})
    if "variant" in t:
        assert t.seed.eq(209).all()
        t["model"]=t.variant+"/"+t.model
    rows.append(t)
t=pd.concat(rows,ignore_index=True)
assert t.probability.between(0,1).all() and np.isfinite(t.logit).all()
expected={f["tag"]:set(q["ids"][f["parts"][0][1]]) for f in folds}
expected_site=pd.Series(q["cohort"],index=q["ids"])
assert set(t.fold)==set(expected)
assert set(t.model)==set(["Bulk_Ridge","Bulk_PCA32_Ridge","Bulk_LightGBM","Train_Prevalence","Bulk_RandomForest","Bulk_XGBoost"]+
    [a+"/"+m for a in cfg["branches"] for m in
     (["Transfer","Feedback","W1_matched"] if a=="Main_BulkBN" else ["Transfer","Feedback","W1_matched","RandomInit"])])
for m,h in t.groupby("model"):
    assert set(h.fold)==set(expected) and h.id.is_unique
    for f,g in h.groupby("fold"):
        assert g.id.is_unique and set(g.id)==expected[f]
        assert np.array_equal(g.cohort,expected_site.loc[g.id])
Path("comparison_prediction_lock.json").write_text(json.dumps(lock,indent=2))

def metrics(y,p,z,w):
    order=np.argsort(-z)
    ends=np.r_[np.diff(z[order])!=0,True]
    out=[]
    for w0 in np.array_split(w,16):
        v=w0[:,order]
        hit=(v*y[order]).cumsum(1)[:,ends]
        count=v.cumsum(1)[:,ends]
        delta=np.diff(hit,axis=1,prepend=0)
        missed=np.diff(count-hit,axis=1,prepend=0)
        out.append(np.column_stack([((hit-.5*delta)*missed).sum(1)/(y.sum()*(len(y)-y.sum())),
                                    (delta*hit/np.maximum(count,1)).sum(1)/y.sum(),
                                    w0@((p-y)**2)/len(y)]))
    a=np.vstack(out)
    np.testing.assert_allclose(a[0],[roc_auc_score(y,z),average_precision_score(y,z),brier_score_loss(y,p)])
    return a

def interval(v):
    lo,hi=np.quantile(v[1:],[.025,.975],axis=0)
    return {m+s:a[i] for i,m in enumerate(["AUC","AP","Brier"])
            for s,a in (("",v[0]),("_lo",lo),("_hi",hi))}

result,pairs=[],[]
for cohort in ["SCAN","TCGA","MET"]:
    keys=q["ids"][q["cohort"]==cohort]
    labels=pd.read_table(Path(cfg["labels_dir"])/f"{cohort}_labels.tsv",index_col=0).y
    assert labels.index.is_unique
    y=labels.loc[keys].to_numpy(dtype=int)
    if cohort=="SCAN":np.testing.assert_array_equal(y,q["y"][q["cohort"]==cohort])
    rng=np.random.default_rng(209)
    w=np.ones((1001,len(y)),dtype=np.int32)
    for label in (0,1):
        ix=np.flatnonzero(y==label)
        w[1:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),1000)
    scores={}
    for name,h in t[t.cohort==cohort].groupby("model"):
        g=h.set_index("id").loc[keys]
        scores[name]=metrics(y,g.probability.to_numpy(),g.logit.to_numpy(),w)
        result.append(dict(cohort=cohort,n=len(y),positive=int(y.sum()),model=name,**interval(scores[name])))
    for name,a in scores.items():
        if "/" in name:
            arm,model=name.split("/")
            refs=["Bulk_Ridge","Bulk_PCA32_Ridge","Bulk_LightGBM","Bulk_RandomForest","Bulk_XGBoost"]
            if model=="Feedback":refs += [arm+"/Transfer",arm+"/W1_matched"]
            if model=="Transfer" and arm!="Main_BulkBN":refs += [arm+"/RandomInit"]
            for ref in refs:
                pairs.append(dict(cohort=cohort,model=name,reference=ref,**interval(a-scores[ref])))
pd.DataFrame(result).to_csv("metrics.tsv",sep="\t",index=False)
pd.DataFrame(pairs).to_csv("paired_delta.tsv",sep="\t",index=False)
print("PASS 42 v2 prediction files, 12 baseline files, patient-ID checks and paired bootstrap")
