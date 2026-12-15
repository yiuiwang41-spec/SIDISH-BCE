"""Matched-input seed 209 bulk baselines, with locked nested CV."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

from SIDISH.settings import bulk_input, config

cfg = config()
q, folds, hashes = bulk_input(cfg)
print("INPUT HASHES", hashes, flush=True)
x,y,ids,site=(q[k] for k in ("x","y","ids","cohort"))
assert len(ids)==len(set(ids)) and np.array_equal(y==-1,site!=cfg["train_cohort"])
fold=folds[int(sys.argv[1])]
options={"Bulk_Ridge":[.001,.01,.1,1.], "Bulk_PCA32_Ridge":[.001,.01,.1,1.],
         "Bulk_LightGBM":[2,3,4], "Train_Prevalence":[None]}
scores={m:[] for m in options}
rows=[]
for i in [*range(1,len(fold["parts"])),0]:
    tr,te=map(np.asarray,fold["parts"][i])
    assert not set(tr)&set(te) and set(y[tr])=={0,1}
    if i:
        assert set(tr)|set(te)==set(fold["parts"][0][0]) and set(y[te])=={0,1}
    scaler=StandardScaler().fit(x[tr])
    a,b=scaler.transform(x[tr]),scaler.transform(x[te])
    pca=PCA(n_components=32,svd_solver="randomized",random_state=209).fit(a)
    p,qv=pca.transform(a),pca.transform(b)
    prior=float(y[tr].mean())
    for m,params in options.items():
        chosen=params if i else [params[int(np.argmax(np.mean(scores[m],axis=0)))]]
        auc=[]
        for v in chosen:
            if m=="Train_Prevalence":
                raw=np.full(len(te),logit(prior))
            elif m=="Bulk_LightGBM":
                model=LGBMClassifier(max_depth=v,num_leaves=2**v,n_estimators=120,learning_rate=.05,
                                     reg_lambda=1.,verbosity=-1,n_jobs=2,random_state=209)
                raw=model.fit(x[tr],y[tr]).predict(x[te],raw_score=True)
            else:
                u,w=(p,qv) if "PCA32" in m else (a,b)
                model=LogisticRegression(C=v,solver="lbfgs",class_weight="balanced",max_iter=1000)
                raw=model.fit(u,y[tr]).decision_function(w)+logit(prior)
            prob=expit(raw)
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
