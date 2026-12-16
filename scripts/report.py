"""只在全部折预测落盘、逐人核验、锁定哈希后读取结局。"""
import json,hashlib,os
from SIDISH.settings import config, bulk_input, root
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
def stats(y,p,w,s):
    # 以共同阈值处理并列，AP 为阶梯面积。树用概率、SVM 用 margin 排序。
    i=np.argsort(-s);end=np.r_[np.diff(s[i])!=0,True]
    res=[]
    for q in np.array_split(w,min(len(w),16)):
        t=q[:,i];c=t.cumsum(1)[:,end];a=(t*y[i]).cumsum(1)[:,end];b=c-a
        prev=np.diff(a,axis=1,prepend=0);neg=np.diff(b,axis=1,prepend=0)
        u=((a-prev/2)*neg).sum(1)/(y.sum()*(len(y)-y.sum()))
        res.append(np.c_[u,(prev*a/np.maximum(c,1)).sum(1)/y.sum(),q@((p-y)**2)/len(y)])
    r=np.vstack(res)
    np.testing.assert_allclose(r[0],[roc_auc_score(y,s),average_precision_score(y,s),brier_score_loss(y,p)],atol=1e-9)
    return r

def interval(v):
    lo,hi=np.quantile(v[1:],[.025,.975],axis=0)
    return {n+s:a[i] for i,n in enumerate(['AUC','AP','Brier']) for s,a in [('',v[0]),('_lo',lo),('_hi',hi)]}

def write(p,x):
    pd.DataFrame(x).to_csv(p,sep='\t',index=False)
def main():
    cfg = config()
    output = root(cfg, os.getenv("SMOKE") == "1")
    dest = output/"report"
    dest.mkdir(exist_ok=True)
    q, folds, hashes = bulk_input(cfg)
    print("INPUT HASHES", hashes, flush=True)
    cohorts = list(dict.fromkeys(q["cohort"]))
    missing_path = Path(cfg["data_dir"])/"MET_incomplete_samples.tsv"
    if "MET" in cohorts and missing_path.exists():
        cohorts.append("MET_complete")
    files={};rows=[];epochs=[];changes=[]
    for v in cfg['branches']:
        for s in cfg['seeds']:
            for f in folds:
                tag=f['tag'];ix=f['parts'][0][1]
                filename=output/f'out/{v}_{s}_{tag}.tsv'
                files[str(filename)]=hashlib.sha256(filename.read_bytes()).hexdigest()
                d=pd.read_table(filename,dtype={'id':str})
                models={'Transfer','Feedback','W1_matched'}
                if not v.endswith('_BulkBN'):models.add('RandomInit')
                if cfg.get('run_frozen'):models.add('Frozen')
                assert set(d.model)==models and set(d.seed)=={s} and set(d.variant)=={v} and set(d.fold)=={tag}
                assert d.probability.between(0,1).all() and np.isfinite(d.logit).all()
                for m,h in d.groupby('model'):
                    assert np.array_equal(h.id,q['ids'][ix]) and np.array_equal(h.cohort,q['cohort'][ix])
                rows.append(d)
                for part in range(len(f['parts'])):
                    r=json.load((output/f'artifacts/{v}_{s}/{tag}_{part}.json').open())
                    meta=dict(variant=v,seed=s,fold=tag,part=part,dose=r['dose'])
                    for name,e in r['heads'].items():
                        epochs.append(dict(**meta,head=name,epoch=e['epoch'],stop=e['stop'],cap=e['ceiling']))
                    for a in r['cycles']:
                        b=a['normalization']
                        changes.append(dict(**meta,cycle=a['cycle'],reason=a['reason'],rel=a.get('relative_change'),
                             HR=a.get('n_hr_shap'),rho=b['spearman'],Jaccard=b['jaccard'],sd_bulk=b['bulk_bn']['sd_p'],sd_wu=b['wu_bn']['sd_p']))
    write(dest/'cycles.tsv',changes);write(dest/'early_stop.tsv',epochs)
    t=pd.concat(rows)
    a=t.groupby(['id','cohort','model','variant','fold']).probability.agg(['mean','size']).reset_index()
    assert a['size'].eq(len(cfg['seeds'])).all()
    t=pd.concat([t,a.assign(probability=a['mean'],logit=a['mean'],seed='ensemble')],ignore_index=True)
    t.seed=t.seed.astype(str)
    p = dest/"predictions.tsv"
    serialized = t.drop(columns=["mean","size"]).rename(columns={"logit":"ranking_score"}).to_csv(sep="\t",index=False).encode()
    files[str(p)] = hashlib.sha256(serialized).hexdigest()
    lock = dest/"prediction_lock.json"
    if lock.exists():
        assert json.loads(lock.read_text()) == files
        assert hashlib.sha256(p.read_bytes()).hexdigest() == files[str(p)]
    else:
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(serialized)
        tmp.replace(p)
        tmp = lock.with_suffix(".tmp")
        tmp.write_text(json.dumps(files,indent=2))
        tmp.replace(lock)
    results=[];pairs=[]
    for co in cohorts:
        name='MET' if co=='MET_complete' else co
        g=t[t.cohort==name]
        ids=sorted(set(g.id))
        if co=='MET_complete':
            inc=pd.read_table(missing_path,dtype={'id':str})
            ids=sorted(set(ids)-set(inc.id[inc.missing>0]))
        labels = pd.read_table(Path(cfg['labels_dir'])/f'{name}_labels.tsv',dtype=str)
        assert labels.iloc[:,0].is_unique
        labels.iloc[:,0] = labels.iloc[:,0].astype(str)
        y = labels.set_index(labels.columns[0]).y.loc[ids].to_numpy(dtype=int)
        if name == cfg['train_cohort']:
            assert np.array_equal(y, pd.Series(q['y'],index=q['ids']).loc[ids])
        assert len(y)==len(ids) and set(y)=={0,1}
        w=np.ones((1001,len(y)),np.int32);rng=np.random.default_rng(209)
        for k in [0,1]:
            ix=np.flatnonzero(y==k)
            w[1:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),1000)
        scores={}
        for (v,m,s),h in g.groupby(['variant','model','seed']):
            assert h.id.is_unique
            z=h.set_index('id').loc[ids]
            a=stats(y,z.probability.to_numpy(),w,z.logit.to_numpy())
            scores[v,m,s]=a
            results.append(dict(cohort=co,n=len(y),variant=v,model=m,seed=s,mean_p=z.probability.mean(),**interval(a)))
        for (v,m,s),a in scores.items():
            refs=[]
            if m=='Feedback':
                refs=[(v,'Transfer',s),(v,'W1_matched',s)]
                if v=='Main':refs.append(('Main_BulkBN',m,s))
                if v=='InputLN_LN':refs.extend([('LN',m,s),('InputLN',m,s)])
            if m=='Transfer' and v!='Main_BulkBN':refs.append((v,'RandomInit',s))
            if v!='Main':refs.append(('Main',m,s))
            for ref in refs:
                if ref not in scores:
                    continue
                pairs.append(dict(cohort=co,left=v+'/'+m,right='/'.join(ref[:2]),seed=s,**interval(a-scores[ref])))
    write(dest/'metrics.tsv',results);write(dest/'paired.tsv',pairs)
    summary=['# SCAN-B 乳腺癌淋巴结预测','配置内种子概率平均，差值为左减右。患者分层 bootstrap 1,000 次。区间未计训练波动，未校正多重比较。MET 仅为芯片压力测试。','',
    '|队列|分支|随机初始化|迁移|反馈|等剂量|','|---|---|---|---|---|---|']
    for co in cohorts:
        for v in cfg['branches']:
            row={r['model']:r['AUC'] for r in results if r['seed']=='ensemble' and r['cohort']==co and r['variant']==v}
            summary.append('|'+co+'|'+v+'|'+ '|'.join(f'{row[k]:.4f}' if k in row else '—' for k in ['RandomInit','Transfer','Feedback','W1_matched'])+'|')
    (dest/'SUMMARY.md').write_text('\n'.join(summary))
if __name__=='__main__':main()
