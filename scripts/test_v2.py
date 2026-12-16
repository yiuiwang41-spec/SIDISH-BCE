"""CPU integration tests using generated RNA counts and patient outcomes."""
import gzip
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz
import torch

from SIDISH import SIDISH as app, VAE
from SIDISH.settings import config, root, wu_metadata
from SIDISH.VAE_ARCHITECTURE import VAE as Network
from init import initialize
from report import main as report

SOURCE = Path(__file__).resolve().parents[1]
ARMS = ["Main","LN","InputLN","InputLN_LN","Main_BulkBN","Donor","LowKL"]

def fixture(path):
    rng = np.random.default_rng(209)
    data = path/"inputs"; data.mkdir()
    labels = path/"labels"; labels.mkdir()
    panel = [f"G{i}" for i in range(28)]
    pd.DataFrame({"symbol":panel}).to_csv(data/"wu.tsv",sep="\t",index=False)
    pd.DataFrame({"symbol":panel}).to_csv(data/"B_panel.tsv",sep="\t",index=False)
    pd.DataFrame({"donor_id":np.repeat(["d3","d1","d2"],24),
                  "celltype_major":np.tile(np.repeat(["A","B"],12),3)},
                 index=[f"c{i}" for i in range(72)]).to_csv(data/"wu_obs.tsv",sep="\t")
    save_npz(data/"wu.npz",csr_matrix(rng.poisson(rng.uniform(.2,2.,(72,28))).astype("float32")))
    ids = np.array([f"p{i}" for i in range(48)])
    cohorts = np.repeat(["TRAIN","EXT"],[32,16])
    outcome = np.arange(len(ids))%2
    x = rng.normal(size=(48,28)).astype("float32")
    x[:,0] += outcome
    np.savez(data/"B.npz",ids=ids,cohort=cohorts,y=np.where(cohorts=="TRAIN",outcome,-1),
             ix=np.arange(28), x=x,genes=np.array(panel))
    for cohort in set(cohorts):
        m = cohorts == cohort
        pd.DataFrame(dict(id=ids[m],y=outcome[m])).to_csv(labels/f"{cohort}_labels.tsv",sep="\t",index=False)
    a,b = list(range(16)),list(range(16,32))
    folds = [dict(tag="cv0",parts=[[a,b],[a[:8],a[8:]],[a[8:],a[:8]]]),
             dict(tag="cv1",parts=[[b,a],[b[:8],b[8:]],[b[8:],b[:8]]]),
             dict(tag="external",parts=[[a+b,list(range(32,48))],[a,b],[b,a]])]
    (path/"folds.json").write_text(json.dumps(folds))
    with gzip.open(path/"9606.protein.info.v12.0.txt.gz","wt") as f:
        f.write("#string_protein_id\tpreferred_name\n")
        for i,gene in enumerate(panel):f.write(f"P{i}\t{gene}\n")
    with gzip.open(path/"9606.protein.links.v12.0.txt.gz","wt") as f:
        f.write("protein1 protein2 combined_score\n")
        for i in range(len(panel)-1):f.write(f"P{i} P{i+1} 900\n")
    cfg = json.loads((SOURCE/"config.json").read_text())
    for key in ("data_sha","split_sha"):cfg.pop(key)
    cfg.update(branches=ARMS,seeds=[209],data_dir="inputs",labels_dir="labels",
               output_dir="unused",split_file="folds.json",train_cohort="TRAIN")
    (path/"config.json").write_text(json.dumps(cfg))

def kl_test():
    spec = importlib.util.spec_from_file_location("historical_vae",
                     SOURCE/"compare/41042/SIDISH/VAE_ARCHITECTURE.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    prev = old.VAE(28,3,"Main").eval()
    model = Network(28,3,"Main").eval()
    model.load_state_dict(prev.state_dict(),strict=True)
    x = torch.ones(8,28)
    d = torch.zeros(8,3)
    torch.manual_seed(41)
    expected = prev(x,d,None,.7)
    torch.manual_seed(41)
    actual = model(x,d,None,.7,return_raw=True)
    for a,b in zip(expected,actual):torch.testing.assert_close(a,b,atol=0,rtol=0)
    torch.testing.assert_close(actual[2],actual[3],atol=0,rtol=0)
    model.free_bits = .1
    torch.manual_seed(41)
    loss,recon,opt,raw = model(x,d,None,.7,return_raw=True)
    mu,lv = model.encoder(x.log1p())
    ref = (.5*(mu.square()+lv.exp()-lv-1).mean(0)).clamp_min(.1).sum()
    torch.testing.assert_close(opt,ref)
    torch.testing.assert_close(raw,actual[3],atol=0,rtol=0)
    assert opt >= opt.new_tensor(.1)*16
    torch.testing.assert_close(loss,recon+.7*opt)
    for stage in (0,1):
        cfg = dict(p1_optimizer="AdamW",p1_lr=1e-4,p1_weight_decay=.01,
                   p1_decay_policy="matrix_only",fb_optimizer="Adam",fb_lr=.0001,
                   fb_weight_decay=.01,fb_decay_policy="none")
        op = VAE.optimizer(model,cfg,stage)
        assert [g["weight_decay"] for g in op.param_groups] == ([.01,0.] if not stage else [0.])
    print("PASS strict historical KL parity, per-dimension free bits, phase optimizer groups")

def run_file(file,args):
    with patch.object(sys,"argv",[str(file),*args]):
        runpy.run_path(str(file),run_name="__main__")

def full_test(path):
    cfg = config()
    assert cfg["device"]=="cpu"
    assert Path(cfg["data_dir"]) == path/"inputs" and Path(cfg["output_dir"]) == path/"redirected"
    assert cfg.get("data_sha") is None and cfg.get("split_sha") is None
    initialize(cfg,True)
    out = root(cfg,True)
    for arm in ARMS:
        app.run(arm,209,[0,1,2],True)
    report()
    assert (out/"report"/"prediction_lock.json").is_file()
    q = np.load(path/"inputs"/"B.npz")
    obs,genes,donors = wu_metadata(cfg,q["ix"])
    ordered = np.concatenate([np.flatnonzero(obs.donor_id.to_numpy()==d) for d in donors])
    x,_ = VAE.load_wu(q["ix"],True,cfg)
    obs = obs.iloc[ordered]
    terminal = out/"artifacts"/"Donor_209"/"external_terminal.pt"
    saved = torch.load(terminal,map_location="cpu",weights_only=True)
    assert saved["donor_order"] == donors and saved["genes"] == genes and saved["dose"] == 1
    assert saved["input_hashes"]["data_sha"] and saved["input_hashes"]["split_sha"]
    _, analysis = app.reload(terminal,x,"Donor",genes,obs,expected_seed=209)
    np.testing.assert_allclose(analysis.logits,saved["smoke_cell_logits"],rtol=1e-6,atol=1e-7)
    try:
        app.reload(terminal,x,"Donor",genes[::-1],obs)
    except ValueError:
        pass
    else:
        raise AssertionError("reordered genes accepted")
    print("PASS Donor P1 → feedback → save → reload logits and alignment")
    for i in range(len(ARMS)):
        run_file(SOURCE/"followup_41042"/"terminal.py",[str(i)])
    run_file(SOURCE/"followup_41042"/"collect.py",[])
    run_file(SOURCE/"scripts"/"qc.py",["Donor","209"])
    run_file(SOURCE/"scripts"/"perturb.py",["--variant","Donor","--smoke","--top","4","--string",str(path)])
    print("PASS redirected no-expected-SHA full workflow, seven arms, QC, perturbation and summaries")

if __name__ == "__main__":
    torch.set_num_threads(2)
    kl_test()
    with tempfile.TemporaryDirectory(prefix="sidish_v2_") as temp:
        path = Path(temp).resolve()
        fixture(path)
        with patch.dict(os.environ,{"SIDISH_CONFIG":str(path/"config.json"),
                                     "SIDISH_OUTPUT_DIR":str(path/"redirected"),
                                     "SIDISH_DEVICE":"cpu","SMOKE":"1"}):
            full_test(path)
            spec = json.loads((path/"config.json").read_text())
            spec.update(branches=["Main"],free_bits=.1,head_style="legacy")
            (path/"config.json").write_text(json.dumps(spec))
            os.environ["SIDISH_OUTPUT_DIR"] = str(path/"freebits_run")
            cfg = config()
            initialize(cfg,True)
            app.run("Main",209,[2],True)
            out = root(cfg,True)
            p1 = pd.read_table(out/"artifacts/B_Main_209/w0.tsv")
            assert np.isfinite(p1.kl_raw).all() and (p1.kl_opt >= 1.6-1e-6).all()
            term = torch.load(out/"artifacts/Main_209/external_terminal.pt",weights_only=True)
            assert term["head_style"] == "legacy" and term["free_bits"] == .1
            print("PASS free_bits=.1 P1 and feedback smoke, legacy head")
    print("PASS ALL CPU VALIDATION")

def test_combo():
    from SIDISH.settings import parse_variant,base
    from SIDISH.DEEP_BCE_ARCHITECTURE import DeepBCE
    for v in ARMS:
        f=parse_variant(v)
        assert list(f.values())==[v in ('InputLN','InputLN_LN'),v in ('LN','InputLN_LN'),v=='Donor',v=='LowKL',v=='Main_BulkBN']
    v='InputLN_LN_Donor_LowKL'
    assert all(parse_variant(v+'_BulkBN').values()) and base(v+'_BulkBN')==v
    for arch in ['Main',v]:
        enc=Network(28,3,arch).encoder
        for mode in ['first_layer','all']:
            h=DeepBCE(enc,style='mu_ln',freeze_mode=mode).train()
            saved={k:p.clone() for k,p in h.encoder.named_buffers()}
            h(torch.rand(20,28)).sum().backward()
            assert all(p.grad is None for l in h.fixed for p in l.parameters())
            assert all(torch.equal(saved[k],p) for k,p in h.encoder.named_buffers() if mode=='all' or k.startswith('0.1.'))
            assert h.encoder[1].weight.requires_grad==(mode!='all')
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        fixture(path)
        spec=json.loads((path/'config.json').read_text())
        spec.update(branches=[v],run_frozen=True,save_cycle_vae=True,head_style='mu_ln',freeze_mode='first_layer',stack_oof=True)
        (path/'config.json').write_text(json.dumps(spec))
        with patch.dict(os.environ,{'SIDISH_CONFIG':str(path/'config.json'),'SIDISH_DEVICE':'cpu','SMOKE':'1'}):
            cfg=config()
            initialize(cfg,True)
            app.run(v,209,[2],True)
            out=root(cfg,True)
            assert 'Frozen' in set(pd.read_table(out/f'out/{v}_209_external.tsv').model)
            assert 1 in torch.load(out/f'artifacts/{v}_209/external_cycles.pt',weights_only=True)
    print('PASS COMBO')
if __name__=='__main__':test_combo()
