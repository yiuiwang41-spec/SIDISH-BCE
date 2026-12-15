"""Matched-input seed 209 bulk baselines, with locked nested CV."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from SIDISH.settings import bulk_input, config

cfg = config()
q, folds, hashes = bulk_input(cfg)
print("INPUT HASHES", hashes, flush=True)
x,y,ids,site=(q[k] for k in ("x","y","ids","cohort"))
assert len(ids)==len(set(ids)) and np.array_equal(y==-1,site!=cfg["train_cohort"])
fold=folds[int(sys.argv[1])]
options={"Bulk_RandomForest":[(6,3),(None,3),(None,8)],
         "Bulk_XGBoost":[(2,1.),(3,1.),(3,10.)]}
scores={m:[] for m in options}
rows=[]
for i in [*range(1,len(fold["parts"])),0]:
    tr,te=map(np.asarray,fold["parts"][i])
    assert not set(tr)&set(te) and set(y[tr])=={0,1}
    if i:
        assert set(tr)|set(te)==set(fold["parts"][0][0]) and set(y[te])=={0,1}
    for m,params in options.items():
        chosen=params if i else [params[int(np.argmax(np.mean(scores[m],axis=0)))]]
        auc=[]
        for v in chosen:
            if m=="Bulk_RandomForest":
                depth,leaf=v
                model=RandomForestClassifier(n_estimators=200,max_depth=depth,
                            min_samples_leaf=leaf,max_features="sqrt",n_jobs=3,random_state=209)
            else:
                depth,penalty=v
                model=XGBClassifier(max_depth=depth,reg_lambda=penalty,n_estimators=100,
                            learning_rate=.05,colsample_bytree=.35,subsample=.85,
                            tree_method="hist",max_bin=64,n_jobs=3,random_state=209)
            model.fit(x[tr],y[tr])
            if m=="Bulk_XGBoost":
                raw=model.predict(x[te],output_margin=True)
                prob=expit(raw)
            else:
                prob=model.predict_proba(x[te])[:,1]
                raw=logit(np.clip(prob,1e-12,1-1e-12))
            assert np.isfinite(raw).all()
            if i:auc.append(roc_auc_score(y[te],raw))
            else:rows.append(pd.DataFrame(dict(id=ids[te],cohort=site[te],fold=fold["tag"],
                                          model=m,logit=raw,probability=prob,parameter=str(v),
                                          inner_auc=max(np.mean(scores[m],axis=0)))))
        if i:scores[m].append(auc)
out=Path("out")/f'{fold["tag"]}.tsv'
tmp=out.with_suffix(".tmp")
pd.concat(rows).to_csv(tmp,index=False,sep="\t");tmp.replace(out)
print("PASS",out,flush=True)
