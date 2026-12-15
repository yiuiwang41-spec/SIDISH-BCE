"""Phase 1 独立核验，绝不以标签挑选分辨率。"""
import sys,os,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd,torch,scipy.sparse as sp
from sklearn import metrics as M
from sklearn.neighbors import NearestNeighbors
from SIDISH.VAE_ARCHITECTURE import VAE
import scanpy as sc
from matplotlib import pyplot as plt
v=sys.argv[1];seed=int(sys.argv[2]);name=f'{v}_{seed}'
from SIDISH.settings import base, bulk_input, config, root, sha, wu_metadata
cfg = config()
output = root(cfg,os.getenv("SMOKE") == "1")
source = json.loads((output/"pretrain.json").read_text())[base(v)+str(seed)]
p = Path(source["source"])
assert sha(p) == source["sha"]
ckpt = torch.load(p,map_location="cpu",weights_only=True)
assert ckpt["stage"] == 0
out = output/"qc"/name
out.mkdir(parents=True,exist_ok=True)
q, _, _ = bulk_input(cfg)
ix = q["ix"]
obs,genes,donors = wu_metadata(cfg,ix)
y = obs.celltype_major.to_numpy()
X = sp.load_npz(Path(cfg["data_dir"])/"wu.npz")[:,ix].tocsr()
assert X.shape == (len(obs),len(genes))
net = VAE(len(genes),len(donors),base(v),cfg["vae_dropout"],cfg["free_bits"])
net.load_state_dict(ckpt['model']);net.eval()
with torch.inference_mode():
    mu,lv=map(torch.cat,zip(*(net.encoder(torch.from_numpy(X[i:i+1024].toarray()).float().log1p()) for i in range(0,len(y),1024))))
    kl=.5*(mu.square()+lv.exp()-lv-1).mean(0)
z=mu.numpy()
assert np.isfinite(z).all() and np.isfinite(kl.numpy()).all()
print(name,'latent',z.shape,flush=True)
pd.DataFrame(dict(dim=range(16),variance=z.var(0),kl=kl.numpy())).to_csv(out/'dimensions.tsv',sep='\t',index=False)
d=obs.donor_id.to_numpy()
mix=[]
for t in sorted(set(y)):
    m=y==t; group=d[m]
    n=len(group)
    if n<2:continue
    nn=NearestNeighbors(n_neighbors=min(15,n-1),algorithm='brute').fit(z[m]).kneighbors(return_distance=False)
    freq=pd.Series(group).value_counts().values
    null=(freq@(freq-1))/(n*(n-1))
    same=(group[nn]==group[:,None]).mean()
    mix.append(dict(variant=v,seed=seed,celltype=t,n=n,donors=len(freq),same=float(same),expected=null,excess=same-null))
pd.DataFrame(mix).to_csv(out/'donors.tsv',sep='\t',index=False)
a=sc.AnnData(z,obs=obs)
sc.pp.neighbors(a,n_neighbors=15,use_rep='X',random_state=209,transformer='sklearn')
print(name,'graph',flush=True)
rows=[]
for r in [.3,.1,.5,1.0]:
    sc.tl.leiden(a,resolution=r,random_state=209,n_iterations=2,flavor='igraph',directed=False,key_added='group'+str(r))
    g=a.obs['group'+str(r)].to_numpy()
    rows.append(dict(variant=v,seed=seed,res=r,clusters=len(set(g)),ARI=M.adjusted_rand_score(y,g),NMI=M.normalized_mutual_info_score(y,g),completeness=M.completeness_score(y,g),FMI=M.fowlkes_mallows_score(y,g),donor_NMI=M.normalized_mutual_info_score(d,g),KL=float(kl.sum()),sha=hashlib.sha256(p.read_bytes()).hexdigest()))
print(rows[0],flush=True)
pd.DataFrame(rows).to_csv(out/'metrics.tsv',sep='\t',index=False)
sc.tl.umap(a,min_dist=.5,random_state=209,maxiter=200)
u=a.obsm['X_umap']
a.obs.assign(u1=u[:,0],u2=u[:,1]).to_csv(out/'coords.tsv.gz',sep='\t')
fig,axes=plt.subplots(1,2,figsize=(14,6))
for ax,group,title in zip(axes,[y,d],['Cell type','Donor']):
    order=np.random.default_rng(209).permutation(len(y))
    for i,label in enumerate(sorted(set(group))):
        ids=order[group[order]==label];ax.scatter(*u[ids].T,s=.85,c=[plt.get_cmap('tab10')(i)],linewidths=0,rasterized=True,label=label)
    ax.set_aspect('equal');ax.set_axis_off();ax.set_title(title,fontsize=15)
    ax.legend(frameon=False,fontsize=8,markerscale=6,bbox_to_anchor=(1,.5),loc='center left',handletextpad=.1)
fig.suptitle(f'Wu TNBC  /  {name}    ·    Phase 1 posterior means    ·    {len(obs):,} cells',fontsize=16)
fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(out/('umap.'+ext),dpi=320,bbox_inches='tight')
print('QC_OK',name)
