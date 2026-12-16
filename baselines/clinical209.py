"""仅诊断年龄作为跨队列共有项。穿刺时间未核实的受体作为内部敏感性分析。"""
import csv,gzip,json,os
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logit
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from SIDISH.settings import config,bulk_input

cfg=config()
q,folds,_=bulk_input(cfg)
ids,x,y,site=[q[k] for k in ('ids','x','y','cohort')]
root=Path(os.environ['RUN'])
raw=Path(cfg['labels_dir'])/'raw'

def geo(p):
    d={}
    with gzip.open(raw/f'{p}.txt.gz','rt') as f:
        for r in csv.reader(f,delimiter='\t'):
            if not r:continue
            if r[0]=='!Sample_title':d['id']=r[1:]
            if r[0]=='!Sample_characteristics_ch1':
                k=r[1].partition(': ')[0]
                if k in ['age at diagnosis','er status','pgr status','her2 status','ki67 status','tumor size','nhg']:
                    d[k]=[a.partition(': ')[2] for a in r[1:]]
    return pd.DataFrame(d).set_index('id').apply(pd.to_numeric,errors='coerce')

def audit():
    scan=pd.concat([geo(11154),geo(18573)]).rename(columns={'age at diagnosis':'age'})
    tc=pd.read_table(raw/'TCGA-BRCA.clinical.tsv.gz',usecols=['sample','age_at_index.demographic']).set_index('sample')
    tc.columns=['age']
    met=pd.read_table(raw/'met_data_clinical_sample.txt',comment='#',usecols=['PATIENT_ID','SAMPLE_ID','ER_STATUS','HER2_STATUS','PR_STATUS']).merge(pd.read_table(raw/'met_data_clinical_patient.txt',comment='#',usecols=['PATIENT_ID','AGE_AT_DIAGNOSIS']),on='PATIENT_ID',validate='many_to_one').set_index('SAMPLE_ID').drop(columns='PATIENT_ID').rename(columns={'AGE_AT_DIAGNOSIS':'age'})
    rows=[];frames=[]
    for name,data in zip(['SCAN','TCGA','MET'],[scan,tc,met]):
        d=data.loc[ids[site==name]].copy()
        assert d.index.is_unique
        d['age']=pd.to_numeric(d.age,errors='coerce')
        assert d.age.notna().any()
        for k in d:
            rows.append(dict(cohort=name,field=k,n=len(d),missing=d[k].isna().mean(),usage='common' if k=='age' else 'SCAN sensitivity only' if k.endswith(' status') else 'excluded'))
        frames.append(d)
    pd.DataFrame(rows).to_csv(root/'clinical_audit.tsv',sep='\t',index=False)
    a=pd.concat(frames).loc[ids]
    return a[['age','er status','pgr status','her2 status','ki67 status']].values.astype(float)

def pred(features,tr,te,C=1.,svc=False):
    assert not np.intersect1d(tr,te).size and (y[tr]>=0).all()
    m=LinearSVC(C=C,class_weight='balanced',dual='auto',max_iter=30000,random_state=209) if svc else LogisticRegression(C=C,class_weight='balanced',max_iter=1000)
    pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),m)
    return pipe.fit(features[tr],y[tr]).decision_function(features[te])+(0 if svc else logit(y[tr].mean()))

def tune(features,parts,grid,svc=False):
    scores=[];oo=[]
    for C in grid:
        z=np.full(len(y),np.nan);vals=[]
        for a,b in parts:
            z[b]=pred(features,a,b,C,svc)
            vals.append(roc_auc_score(y[b],z[b]))
        scores.append(np.mean(vals));oo.append(z)
    i=np.argmax(scores)
    return grid[i],oo[i],scores[i]

def frame(f,m,z,p=None,C=None,auc=None):
    ix=f['parts'][0][1]
    return pd.DataFrame(dict(id=ids[ix],cohort=site[ix],fold=f['tag'],model=m,logit=z,probability=expit(z) if p is None else p,parameter=C,inner_auc=auc))

def baseline(f):
    clin=np.load(root/'clinical.npy')
    (tr,te),*inner=f['parts']
    C,z,auc=tune(x,inner,[.0001,.001,.01,.1,1],True)
    margin=pred(x,tr,te,C,True)
    cal=LogisticRegression(C=1e5).fit(z[tr,None],y[tr])
    rows=[frame(f,'Bulk_LinearSVC',margin,cal.predict_proba(margin[:,None])[:,1],C,auc)]
    for k in ([1,5] if f['tag']!='external' else [1]):
        c=clin[:,:k]
        C,_,auc=tune(c,inner,[.001,.01,.1,1,10])
        rows.append(frame(f,'Clinical-only' if k==1 else 'Clinical_SCAN_receptors',pred(c,tr,te,C),C=C,auc=auc))
    # Ridge 的每个 OOF 子模型仅用本子训练集选 C。
    stack=np.full(len(y),np.nan)
    for a,b in inner:
        a=np.asarray(a)
        sub=[(a[u],a[v]) for u,v in StratifiedKFold(5,shuffle=True,random_state=209).split(a,y[a])]
        C,_,_=tune(x,sub,[.001,.01,.1,1])
        stack[b]=pred(x,a,b,C)
    old=pd.read_table(Path(os.environ['HIST'])/'BRCA_seed209_baseline_report/out'/f"{f['tag']}.tsv")
    stack[te]=old[old.model=='Bulk_Ridge'].set_index('id').loc[ids[te]].logit
    rows.append(frame(f,'Clinical+Bulk_Ridge',pred(np.c_[clin[:,0],stack],tr,te)))
    pd.concat(rows).to_csv(root/'base'/f"{f['tag']}.tsv",sep='\t',index=False)
    print('BASE OK',f['tag'])

if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    (root/'base').mkdir()
    np.save(root/'clinical.npy',audit())
    with ThreadPoolExecutor(6) as pool:list(pool.map(baseline,folds))
