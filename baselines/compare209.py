"""Paired statistics after all predictions are locked."""
from clinical209 import *
from bundle import prior, hist, orig
from report import stats,interval
from SIDISH.settings import sha
from sklearn.metrics import log_loss
plans=json.loads((root/'plans.json').read_text())
pred_fn=pred
pred=[];lock={}
def load(folder,v=None,prefix=''):
    blocks=[]
    for f in folds:
        file=folder/((v+'_209_' if v else '')+f['tag']+'.tsv')
        lock[str(file)]=sha(file)
        z=pd.read_table(file,dtype={'id':str})
        assert z.fold.eq(f['tag']).all()
        if v:
            assert z.variant.eq(v).all() and z.seed.eq(209).all()
            z.model=prefix+v+'/'+z.model
        blocks.append(z)
    pred.append(pd.concat(blocks))
for sub in ['baseline_report','tree_benchmarks']:load(hist/('BRCA_seed209_'+sub)/'out')
load(root/'base')
for v in orig['branches']:load(prior/'out',v)
for name,c in plans.items():
    if name.startswith('S'):continue
    v=c['branches'][0]
    load(root/name/'out',v,name+':')
    if c.get('save_cycle_vae'):
        for f in folds:
            log=json.loads((root/name/'artifacts'/(v+'_209')/(f['tag']+'_0.json')).read_text())
            for step in log['cycles']:
                if 'test_logit' in step:pred.append(frame(f,name+':'+v+'/cycle'+str(step['cycle']),np.array(step['test_logit'])))
allp=pd.concat(pred,ignore_index=True)
# 只按 SCAN 折外 AUC 选定组合。外部标签尚未读入。
def auc(m):
    z=allp[(allp.model==m)&(allp.cohort=='SCAN')].set_index('id')
    use=site=='SCAN'
    return roc_auc_score(y[use],z.loc[ids[use]].logit)
best=max(['A1','A2'],key=lambda n:auc(n+':'+plans[n]['branches'][0]+'/Feedback'))
(root/'selected.txt').write_text(best)
age=np.load(root/'clinical.npy')[:,0]
for n in ['S0','S1','S2','S3']:
    v=plans[n]['branches'][0]
    ref=({'S2':'A1:','S3':'A2:'}.get(n,'')+v+'/Feedback')
    model=allp[allp.model==ref].set_index('id')
    for f in folds:
        (tr,te),*inner=f['parts']
        stack=np.full(len(y),np.nan)
        for j,(a,b) in enumerate(inner,1):
            file=root/n/'artifacts'/(v+'_209')/(f['tag']+'_'+str(j)+'.json')
            lock[str(file)]=sha(file)
            d=json.loads(file.read_text())['oof']
            assert d['index']==b
            stack[b]=d['score']
        stack[te]=model.loc[ids[te]].logit
        assert np.isfinite(stack[tr+te]).all()
        pred.append(frame(f,'Clinical+'+ref,pred_fn(np.c_[age,stack],tr,te)))
t=pd.concat(pred,ignore_index=True)
assert t.probability.between(0,1).all() and np.isfinite(t.logit).all()
for f in folds:
    for m,g in t[t.fold==f['tag']].groupby('model'):
        assert g.id.is_unique and set(g.id)==set(ids[f['parts'][0][1]])
        assert np.array_equal(g.cohort,pd.Series(site,index=ids).loc[g.id])
t.to_csv(root/'predictions.tsv.gz',sep='\t',index=False)
lock['predictions.tsv.gz']=sha(root/'predictions.tsv.gz')
(root/'lock.json').write_text(json.dumps(lock,indent=2))
rows=[];pairs=[];skipped=[]
for co in ('SCAN','TCGA','MET'):
    keys=ids[site==co]
    labels=pd.read_table(Path(cfg['labels_dir'])/(co+'_labels.tsv'),index_col=0,dtype=str).y
    labels.index=labels.index.astype(str)
    assert labels.index.is_unique
    Y=labels.loc[keys].to_numpy(int)
    if co=='SCAN':np.testing.assert_array_equal(Y,y[site==co])
    w=np.ones((1001,len(Y)),np.int32)
    rng=np.random.default_rng(209)
    for k in [0,1]:
        ix=np.flatnonzero(Y==k)
        w[1:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),1000)
    cache={}
    for m,g in t[t.cohort==co].groupby('model'):
        if len(g)!=len(keys):
            assert '/cycle' in m
            skipped.append([co,m,len(g)]);continue
        g=g.set_index('id').loc[keys]
        cache[m]=stats(Y,g.probability.values,w,g.logit.values)
        rows.append(dict(cohort=co,model=m,n=len(Y),LogLoss=log_loss(Y,g.probability),**interval(cache[m])))
    for m,a in cache.items():
        arm=m.partition('/')[0].removeprefix('Clinical+')
        refs=['Bulk_Ridge','Bulk_PCA32_Ridge','Clinical-only',arm+'/Transfer',arm+'/W1_matched',arm+'/RandomInit',arm+'/Frozen',arm+'/Feedback','InputLN_LN/Feedback','LN/Feedback']
        if m.startswith('Clinical+'):refs.append(m.removeprefix('Clinical+'))
        for ref in sorted(set(refs)&cache.keys()-{m}):
            pairs.append(dict(cohort=co,model=m,reference=ref,**interval(a-cache[ref])))
for name,data in [('metrics',rows),('paired_delta',pairs),('incomplete_cycles',skipped)]:
    pd.DataFrame(data).to_csv(root/(name+'.tsv'),sep='\t',index=False)
