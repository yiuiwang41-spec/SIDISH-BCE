from .settings import parse_variant
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.sparse import load_npz
from torch.nn.functional import one_hot
from .VAE_ARCHITECTURE import VAE
from .Utils import seed_all, atomic


from .settings import device, wu_metadata

def load_wu(ix, smoke, cfg):
    x = load_npz(Path(cfg["data_dir"])/"wu.npz")[:, ix].tocsr()
    obs, _, order = wu_metadata(cfg, ix)
    assert len(obs) == x.shape[0]
    assert np.isfinite(x.data).all() and (x.data >= 0).all() and (x.data == x.data.round()).all()
    donor = pd.Categorical(obs.donor_id.astype(str), categories=order).codes.astype(np.int64)
    if smoke:
        j = np.concatenate([np.flatnonzero(donor == k)[:128] for k in range(len(order))])
        x, donor = x[j], donor[j]
    target = device(cfg)
    return (torch.as_tensor(x.toarray(), device=target, dtype=torch.float32),
            one_hot(torch.as_tensor(donor,device=target),len(order)).float())

def model(x, d, variant, cfg):
    return VAE(x.shape[1], d.shape[1], variant,
               dropout=cfg["vae_dropout"], free_bits=cfg["free_bits"]).to(x.device)

def optimizer(net, cfg, stage):
    prefix = "fb" if stage else "p1"
    name, lr, decay, policy = [cfg[f"{prefix}_{k}"] for k in
                              ("optimizer","lr","weight_decay","decay_policy")]
    if name not in {"Adam","AdamW"} or policy not in {"all","none","matrix_only"}:
        raise ValueError((name, policy))
    params = list(net.parameters())
    if policy == "matrix_only":
        params = [{"params":[p for p in params if p.ndim > 1], "weight_decay":decay},
                  {"params":[p for p in params if p.ndim <= 1], "weight_decay":0.}]
    return getattr(torch.optim,name)(params, lr=lr,
                                      weight_decay=decay if policy == "all" else 0.)

def train(net, x, d, w, v, seed, stage, smoke, cfg):
    seed_all(seed + 1000 * stage)
    opt = optimizer(net,cfg,stage)
    n = 2 if smoke else cfg["feedback_epochs" if stage else "phase1_epochs"]
    top = 0.2 if parse_variant(v)["low_kl"] else 1.0
    net.train()
    for e in range(1, n + 1):
        # 前 50 轮线性升权，反馈阶段固定终值。
        beta = top if stage else top * min(1.0, (e - 1) / (1 if smoke else 49))
        stats = torch.zeros(4, device=x.device)
        # 随机排列后近均匀分块，避免 BatchNorm 遇到单细胞尾批。
        for ids in torch.randperm(len(x), device=x.device).chunk(
            (len(x) + 1023) // 1024
        ):
            opt.zero_grad(set_to_none=True)
            loss, r, kl, raw = net(x[ids], d[ids], None if w is None else w[ids], beta, return_raw=True)
            loss.backward()
            opt.step()
            stats += torch.stack((loss.detach(), r.detach(), kl.detach(), raw.detach())) * len(ids)
        values = (stats / len(x)).tolist()
        if not np.isfinite(values).all():
            raise FloatingPointError((stage, e, values))
        yield dict(epoch=e, beta=beta, loss=values[0], zinb=values[1], kl=values[2], kl_opt=values[2], kl_raw=values[3])


def pretrain(x, d, v, seed, folder, contract, meta, smoke, cfg):
    seed_all(seed)
    net = model(x,d,v,cfg)
    history = list(train(net,x,d,None,v,seed,0,smoke,cfg))
    atomic(folder/"w0.pt", dict(model=net.state_dict(), contract=contract,
                               stage=0, epochs=len(history), **meta))
    pd.DataFrame(history).to_csv(folder/"w0.tsv", sep="\t",index=False)


# 对应官方 VAE.getEmbedding / getBaseEmbedding。评估使用后验均值，仓库导出方式单列。
@torch.inference_mode()
def getEmbedding(net, counts, representation="mu", batch_size=1024):
    """原始 UMI 输入。仅此处取一次对数，禁用 Dropout 和 BN 更新。"""
    if representation not in ("mu", "repository"):
        raise ValueError(representation)
    training = net.training
    try:
        net.eval()
        rows = []
        for block in counts.split(batch_size):
            mu, lv = net.encoder(block.float().log1p())
            rows.append(mu if representation == "mu" else mu + torch.exp(0.5 * lv))
        z = torch.cat(rows)
        if not torch.isfinite(z).all():
            raise FloatingPointError("潜变量异常")
        return z.cpu().numpy()
    finally:
        net.train(training)


def getBaseEmbedding(net, counts):
    return getEmbedding(net, counts, "mu")


def getBaseEncoder(net):
    from copy import deepcopy

    return deepcopy(net.encoder)


def getLoss(history):
    table = pd.DataFrame(history)
    cols = ["epoch","loss","zinb","kl","beta"]
    return table[cols+[k for k in ("kl_raw","kl_opt") if k in table]].copy()

def initialize(checkpoint, v, n_genes, device="cpu", *, genes=None, donor_order=None):
    """Strictly restore either a Phase 1 state or a terminal VAE."""
    from .settings import base

    obj = torch.load(checkpoint,map_location="cpu",weights_only=True)
    state = obj["vae" if "vae" in obj else "model"]
    architecture = base(v)
    if obj.get("vae_architecture",architecture) != architecture:
        raise ValueError("Checkpoint VAE architecture mismatch")
    if "genes" in obj and (len(obj["genes"]) != n_genes or
                           (genes is not None and obj["genes"] != list(genes))):
        raise ValueError("Checkpoint gene metadata mismatch")
    if donor_order is not None and "donor_order" in obj and list(donor_order) != obj["donor_order"]:
        raise ValueError("Checkpoint donor order mismatch")
    n_donors = len(obj["donor_order"]) if "donor_order" in obj else 0
    if parse_variant(architecture)["conditional"] and "donor_order" not in obj:
        # Legacy Donor checkpoints encode the number of donor columns in the decoder width.
        n_donors = state["decoder.0.weight"].shape[1] - 16
    if parse_variant(architecture)["conditional"] and n_donors <= 0:
        raise ValueError("Donor checkpoint has no donor columns")
    net = VAE(n_genes,n_donors,architecture,obj.get("vae_dropout",0.1),obj.get("free_bits",0.0))
    net.load_state_dict(state,strict=True)
    return net.to(device).eval()
