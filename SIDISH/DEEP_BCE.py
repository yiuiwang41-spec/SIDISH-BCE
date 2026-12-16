"""患者折内按 AUC 早停，外层只按训练侧指定轮数重拟合。"""

import numpy as np, torch
from torch import nn
from copy import deepcopy
from sklearn.metrics import roc_auc_score
from scipy.special import expit
from scipy.stats import spearmanr
from .DEEP_BCE_ARCHITECTURE import DeepBCE
from .Utils import seed_all, threshold


@torch.no_grad()
def infer(net, x):
    net.eval()
    return torch.cat([net(a) for a in x.split(2048)]).cpu().numpy().astype(float)


@torch.no_grad()
def sc_view(h, x, return_view=False):
    # 逐层计算整套 Wu 参考图谱的均值和总体方差。仅替换副本的统计缓冲，不更改参数。
    h.eval()
    view = deepcopy(h).eval()

    def compute(model, recalibrate):
        a = x
        dead = []
        stats = []

        def leaves(module):
            if isinstance(module, nn.Sequential):
                for sub in module:
                    yield from leaves(sub)
            else:
                yield module

        for layer in leaves(model.encoder):
            if isinstance(layer, nn.BatchNorm1d) and recalibrate:
                var, mean = torch.var_mean(a, dim=0, correction=0)
                gap = (mean - layer.running_mean) / (
                    layer.running_var + layer.eps
                ).sqrt()
                stats.append(
                    dict(
                        mean_abs_shift=float(gap.abs().mean()), min_var=float(var.min())
                    )
                )
                layer.running_mean.copy_(mean)
                layer.running_var.copy_(var)
            a = layer(a)
            if isinstance(layer, nn.ReLU):
                dead.append(float((a == 0).float().mean()))
        z = model.head(a).flatten().cpu().numpy().astype(float)
        assert np.isfinite(z).all()
        return z, dict(
            relu_zero=dead,
            mean_p=float(expit(z).mean()),
            sd_p=float(expit(z).std()),
            sd_logit=float(z.std()),
            bn=stats,
        )

    old, ref = compute(h, False)
    if any(isinstance(m, nn.BatchNorm1d) for m in h.encoder.modules()):
        new, adj = compute(view, True)
    else:
        new, adj = old, ref
    if return_view:
        return view
    a = threshold(old)[0]
    b = threshold(new)[0]
    rho = (
        float(spearmanr(old, new).statistic) if np.ptp(old) * np.ptp(new) > 0 else None
    )
    return (
        old,
        new,
        dict(
            bulk_bn=ref,
            wu_bn=adj,
            spearman=rho,
            n_old=int(a.sum()),
            n_new=int(b.sum()),
            jaccard=float((a & b).sum() / (a | b).sum()) if (a | b).any() else None,
        ),
    )


def fit(enc, x, y, seed, cfg, valid=None, epochs=None):
    assert (epochs is None) != (valid is None)
    seed_all(seed)
    net = DeepBCE(enc, False, cfg["head_style"], cfg["head_dropout"],cfg.get("freeze_mode","none")).to(x.device)
    # AdamW 只对矩阵做解耦权重衰减，偏置和归一化参数豁免。
    groups = [
        dict(
            params=[p for p in net.parameters() if p.requires_grad and (p.ndim > 1) == dec],
            weight_decay=cfg["decay"] if dec else 0.0,
        )
        for dec in (True, False)
    ]
    opt = torch.optim.AdamW(groups, lr=cfg["head_lr"], fused=x.is_cuda)
    y = torch.as_tensor(y, dtype=torch.float32, device=x.device)
    prior = y.mean()
    assert 0 < float(prior) < 1
    # 仅按本折标签频率平衡两类。
    weight = 0.5 / torch.where(y > 0, prior, 1 - prior)
    crit = nn.BCEWithLogitsLoss(weight=None, reduction="none")
    trace = []
    best = -np.inf
    stale = 0
    state = None
    limit = cfg["max_epochs"] if valid is not None else int(epochs)
    for e in range(1, limit + 1):
        net.train()
        avg = torch.zeros((), device=x.device)
        for j in torch.randperm(len(y), device=x.device).chunk(
            (len(y) + cfg["batch"] - 1) // cfg["batch"]
        ):
            opt.zero_grad(set_to_none=True)
            # 只更新患者副本。这一步不会同时更新单细胞 VAE。
            loss = (crit(net(x[j]), y[j]) * weight[j]).mean()
            loss.backward()
            if e == 1:
                assert all(p.grad is not None for p in net.encoder.parameters() if p.requires_grad)
            opt.step()
            avg += loss.detach() * len(j)
        if e % cfg["check_every"] and e != limit:
            continue
        entry = dict(epoch=e, train_loss=float(avg) / len(y))
        if not np.isfinite(entry["train_loss"]):
            raise ArithmeticError("BCE nonfinite")
        trace.append(entry)
        if valid is None:
            continue
        logit = infer(net, valid[0])
        val = roc_auc_score(valid[1], logit)
        entry.update(
            auc=val, logloss=float(np.mean(np.logaddexp(0, logit) - logit * valid[1]))
        )
        if val > best + cfg["min_delta"]:
            best = val
            winner = e
            stale = 0
            state = deepcopy(net.state_dict())
        else:
            stale += 1
        if stale >= cfg["patience_checks"]:
            break
    if valid is not None:
        # 每轮反馈使用内折最优状态，包含 BN 缓冲。
        net.load_state_dict(state)
        assert abs(roc_auc_score(valid[1], infer(net, valid[0])) - best) < 1e-8
    net.eval()
    return net, dict(
        epoch=winner if valid is not None else limit,
        stop=e,
        curve=trace,
        ceiling=(valid is not None and e == limit),
    )
