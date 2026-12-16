"""全训练重拟合的逐轮结构诊断与冻结标记集外推。"""
from bundle import R
import json,os
from pathlib import Path
import numpy as np,pandas as pd,torch,scanpy as sc
from sklearn import metrics as M
from scipy.sparse import load_npz
from scipy.stats import mannwhitneyu,rankdata
from SIDISH.settings import config,bulk_input,wu_metadata,sha
from SIDISH.SIDISH import reload
from report import stats,interval

best=(R/'selected.txt').read_text().strip()
cfg=config()
q,_,_=bulk_input(cfg)
obs,genes,_=wu_metadata(cfg,q['ix'])
types=obs.celltype_major.to_numpy()
x=torch.from_numpy(load_npz(Path(cfg['data_dir'])/'wu.npz')[:,q['ix']].toarray()).float().cuda()
rows=[]
for name in ('A0',best):
    c=json.loads((R/(name+'.json')).read_text())
    arm=c['branches'][0]
    path=R/name/'artifacts'/(arm+'_209')
    net,ko=reload(path/'external_terminal.pt',x,arm,genes,obs,expected_seed=209)
    pre=json.load(open(R/name/'pretrain.json'))[arm+'209']
    states=torch.load(path/'external_cycles.pt',map_location='cpu',weights_only=True)
    assert sha(pre['source'])==pre['sha']
    # 终态应与最后一次实际更新一致
    if states:
        for k,t in net.state_dict().items():assert torch.equal(t.cpu(),states[max(states)][k])
    stages={'pre':torch.load(pre['source'],map_location='cpu',weights_only=True)['model'],
            **{f'cycle{i}':s for i,s in states.items()},
            'terminal':{k:t.cpu().clone() for k,t in net.state_dict().items()}}
    for stage,state in stages.items():
        net.load_state_dict(state)
        with torch.inference_mode():
            z=torch.cat([net.encoder(t.log1p())[0] for t in x.split(1024)]).cpu().numpy()
        a=sc.AnnData(z)
        sc.pp.neighbors(a,n_neighbors=15,use_rep='X',random_state=209,transformer='sklearn')
        for r in (.3,.1,.5,1.):
            sc.tl.leiden(a,resolution=r,random_state=209,flavor='igraph',directed=False,n_iterations=2)
            l=a.obs.leiden.to_numpy()
            rows.append(dict(run=name,stage=stage,res=r,ARI=M.adjusted_rand_score(types,l),
                NMI=M.normalized_mutual_info_score(types,l),Completeness=M.completeness_score(types,l),
                FMI=M.fowlkes_mallows_score(types,l)))
        print('QC',name,stage)
qc=pd.DataFrame(rows)
qc['best_ARI']=qc.groupby(['run','stage']).ARI.transform('max')==qc.ARI
qc.to_csv(R/'trajectory.tsv',sep='\t',index=False)

# U 统计量归一为优势概率，仅作标记排序，不将单细胞当独立生物重复做显著性推断。
scores={}; markers=[]
bulk=q['x'];train=q['cohort']=='SCAN'
rank=rankdata(bulk,axis=1,method='average')
def signature(name,a,mask):
    m=int(mask.sum());n=len(mask)-m
    assert m*n>0
    u=np.concatenate([mannwhitneyu(b[mask],b[~mask],axis=0,method='asymptotic').statistic
                      for b in np.array_split(a,32,axis=1)])/(m*n)
    order=np.argsort(-u,kind='stable')
    for k,i in enumerate(order):markers.append((name,genes[i],k+1,u[i],m,n))
    scores[name]=rank[:,order[:20]].mean(1)
a=(x/x.sum(1,keepdim=True).clamp_min(1)*10000).log1p().cpu().numpy()
signature('Feedback_HR',a,np.asarray(ko.hr,dtype=bool))
for label in sorted(set(types)):signature('Wu_'+label,a,types==label)
signature('Bulk_node_positive',bulk[train],q['y'][train]==1)
pd.DataFrame(markers,columns=['source','gene','rank','U_fraction','n1','n0']).to_csv(R/'markers.tsv',sep='\t',index=False)
out=pd.DataFrame(scores,index=q['ids']).loc[~train]
out.to_csv(R/'deg_predictions.tsv',sep='\t')
(R/'deg_lock.json').write_text(json.dumps({f:sha(R/f) for f in ['markers.tsv','deg_predictions.tsv']}))
results=[]
for co in ['TCGA','MET']:
    keys=q['ids'][q['cohort']==co]
    label=pd.read_table(Path(cfg['labels_dir'])/(co+'_labels.tsv'),dtype=str)
    y=label.set_index(label.columns[0]).loc[keys].y.to_numpy(int)
    w=np.ones((1001,len(y)),dtype=int)
    rand=np.random.default_rng(209)
    for val in (0,1):
        i=np.flatnonzero(y==val)
        w[1:,i]=rand.multinomial(len(i),np.ones(len(i))/len(i),1000)
    for k in scores:
        s=out.loc[keys,k].values
        d=stats(y,np.full(len(y),.5),w,s)[:,0]
        if k=='Feedback_HR':ref=d
        results.append(dict(cohort=co,signature=k,AUC=d[0],lo=np.quantile(d[1:],.025),hi=np.quantile(d[1:],.975),
                            HR_minus_marker=ref[0]-d[0],delta_lo=np.quantile((ref-d)[1:],.025),delta_hi=np.quantile((ref-d)[1:],.975)))
deg=pd.DataFrame(results)
deg.to_csv(R/'deg_external.tsv',sep='\t',index=False)
metrics=pd.read_table(R/'metrics.tsv')
pairs=pd.read_table(R/'paired_delta.tsv')
def fmt(row):return f'{row.AUC:.4f} [{row.AUC_lo:.4f}, {row.AUC_hi:.4f}]'
def table(df):return df.to_csv(sep='|',index=False,float_format='%.4f')
from matplotlib import pyplot as plt
fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
for row,name in enumerate(('A0',best)):
    data=qc[(qc.run==name)&(qc.res==.3)&(qc.stage!='terminal')]
    ax=axes[row,0]
    ax.plot(np.arange(len(data)),data.ARI,'o-',label='ARI')
    ax.plot(np.arange(len(data)),data.NMI,'o-',label='NMI')
    ax.set_title(name+' · Leiden 0.3');ax.legend()
    ax=axes[row,1]
    for co in ['SCAN','TCGA','MET']:
        t=metrics[(metrics.cohort==co)&metrics.model.str.startswith(name+':')]
        points={0:t[t.model.str.endswith('/Transfer')].AUC.iloc[0]}
        points.update({int(r.model.split('/cycle')[1]):r.AUC for r in t.itertuples() if '/cycle' in r.model})
        ax.plot(sorted(points),[points[i] for i in sorted(points)],'o-',label=co)
    ax.set_title(name+' · ROC-AUC');ax.legend()
    for ax in axes[row]:ax.set_xlabel('Feedback updates')
fig.savefig(R/'cycles.png',dpi=300)
lines=['# SCAN-B 淋巴结状态 · Seed 209', (R/'revision.txt').read_text(),
       '按 SCAN-B 折外 Feedback AUC 选组合 '+best+'。TCGA 为外部验证，MET 为芯片压力测试。差值为本行减参照，患者分层 bootstrap 1,000 次，未计训练及选模方差，未校正多重比较。',
       '## 预测与配对差值','|队列|模型|AUC [95% CI]|Δ Ridge|Δ Transfer|Δ W1|Δ RandomInit|Δ Frozen|','|---|---|---|---|---|---|---|---|']
for r in metrics.itertuples():
    a=r.model.split('/')[0].removeprefix('Clinical+')
    d=pairs[(pairs.cohort==r.cohort)&(pairs.model==r.model)].set_index('reference')
    vals=[fmt(d.loc[k]) if k in d.index else '—' for k in ['Bulk_Ridge']+[a+'/'+h for h in ('Transfer','W1_matched','RandomInit','Frozen')]]
    lines.append('|'+ '|'.join([r.cohort,r.model,fmt(r)]+vals)+'|')
lines+=['## 消融 1、6 · 终态高风险与细胞类型、Bulk 标记','各组按 Mann–Whitney U 优势概率取前 20 个基因，以单样本平均秩外推。探索性筛选，不作因果推断。','~~~',table(deg),'~~~','## 消融 2、3 · 迁移和冻结']
for r in pairs.itertuples():
    if r.model.endswith('/Transfer') and r.reference.endswith(('/RandomInit','/Frozen')):
        lines.append(f'- {r.cohort} {r.model} 相对 {r.reference} {fmt(r)}，'+('点估计更高' if r.AUC>0 else '未提高'))
for co in ['TCGA','MET']:
    v=metrics[(metrics.cohort==co)&metrics.model.str.endswith('/Feedback')]
    lines.append(f'- {co} Feedback 最高 AUC {v.AUC.max():.4f}，超过 0.65 / 0.70 的分支数 {(v.AUC>.65).sum()} / {(v.AUC>.7).sum()}。')
lines+=['## 消融 4、5 · 结构和逐轮曲线数据','全训练重拟合，固定 0.3 与探索性最大 ARI 分辨率。终态复核最后一轮。预测见上表 cycle 行，未覆盖全部患者的轮次不合并。','~~~',table(qc[(qc.res==.3)|qc.best_ARI]),'~~~']
(R/'SUMMARY.md').write_text('\n'.join(lines))
