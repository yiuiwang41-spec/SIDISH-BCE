from .settings import parse_variant
"""SCAN-B 队列。每折的患者模型、BN 统计和反馈均独立。"""

from pathlib import Path
import sys, json, os, time, hashlib
from copy import deepcopy
import numpy as np, torch, pandas as pd
from scipy.special import expit, logit
from . import VAE
from .Utils import threshold, update, atomic, seed_all
from .settings import base, bulk_input, config, metadata, p1_contract, root, sha, wu_metadata
from .DEEP_BCE import infer, fit, sc_view

torch.set_float32_matmul_precision("high")
torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "2")))


def save(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False))
    tmp.replace(p)


def run(v, s, subset, smoke=False):
    cfg = config()
    assert v in cfg["branches"] and s in cfg["seeds"]
    branch = base(v)
    if smoke:
        cfg.update(max_epochs=4, check_every=1, patience_checks=2, max_updates=1)
    output = root(cfg, smoke)
    key = f"{v}_{s}"
    folder = output/"artifacts"/key
    folder.mkdir(exist_ok=True,parents=True)
    q, splits, hashes = bulk_input(cfg)
    ids, y, co = q["ids"], q["y"], q["cohort"]
    assert ids.ndim == 1 and len(set(ids)) == len(ids) == len(y) == len(co)
    assert set(np.unique(y)) <= {-1, 0, 1}
    assert np.all((y == -1) == (co != cfg["train_cohort"]))
    _, genes, donors = wu_metadata(cfg,q["ix"])
    if "genes" in q:
        assert q["genes"].tolist() == genes
    x, d = VAE.load_wu(q["ix"], smoke, cfg)
    sc = x.log1p()
    b = torch.tensor(q["x"], device=x.device, dtype=torch.float32)
    assert b.ndim == 2 and b.shape == (len(ids),len(genes))
    assert x.shape[1] == len(genes) and torch.isfinite(b).all()
    ck = json.loads((output/"pretrain.json").read_text())[branch + str(s)]
    assert sha(ck["source"]) == ck["sha"]
    contract = p1_contract(cfg,branch,s,genes,donors,smoke)
    assert ck["contract"] == contract
    init = VAE.model(x,d,branch,cfg)
    init.load_state_dict(torch.load(ck["source"],map_location="cpu",weights_only=True)["model"])
    run_metadata = metadata(cfg,v,genes,donors)
    source = [sha(f) for f in sorted(Path(__file__).parent.glob("*.py"))]
    fingerprint = hashlib.sha256(json.dumps([hashes, cfg, ck["sha"], source, key, smoke],
                                            sort_keys=True).encode()).hexdigest()
    print("INPUT HASHES", hashes, "positive", int((y == 1).sum()), flush=True)
    out_dir = output/"out"
    out_dir.mkdir(exist_ok=True)
    for idx in subset:
        fold = splits[idx]
        tag = fold["tag"]
        start = time.time()
        for pair in fold["parts"]:
            for indices in pair:
                assert len(indices) == len(set(indices)) and indices
                assert all(type(j) is int and 0 <= j < len(ids) for j in indices)
        otr, ote = map(np.asarray, fold["parts"][0])
        assert not set(otr) & set(ote) and min(y[otr]) >= 0
        assert sorted(sum([j for i, j in fold["parts"][1:]], [])) == sorted(otr)
        print("BEGIN", key, tag, flush=True)
        inners = []
        pred = {}
        states = {}
        summary = []
        # 第 1–5 部分只用外层训练集，最后第 0 部分按选好的轮数重拟合。
        for part in [*range(1,len(fold["parts"])),0]:
            if not part and cfg.get("oof_only"):break
            a, t = map(np.asarray, fold["parts"][part])
            assert not set(a) & set(t) and set(y[a]) == {0, 1}
            if part:
                assert set(a) | set(t) == set(otr)
            checkpoint = folder / f"{tag}_{part}.json"
            if part and not cfg.get("stack_oof") and checkpoint.exists() and not smoke:
                obj = json.loads(checkpoint.read_text())
                assert obj["fingerprint"] == fingerprint
                inners.append(obj)
                continue
            xx = b[a]
            yy = y[a]
            valid = (b[t], y[t]) if part else None
            # 二层融合不能用已被早停看过的患者。仅在对应内训练子集再划出早停集。
            if part and cfg.get("stack_oof"):
                from sklearn.model_selection import train_test_split
                u,r=train_test_split(a,test_size=.2,random_state=s,stratify=y[a])
                assert not set(t)&set(u.tolist()+r.tolist())
                xx,yy,valid=b[u],y[u],(b[r],y[r])
            net = deepcopy(init)
            w = torch.ones_like(x)
            rec = dict(
                fingerprint=fingerprint,
                part=part,
                fold=tag,
                variant=v,
                seed=s,
                heads={},
                cycles=[],
            )

            def train(name, enc):
                # 内折验证只用于早停。外折不读其标签，五个训练侧早停点取中位数后重拟合。
                if part:
                    ep = None
                else:
                    picks = []
                    for r in inners:
                        if name in r["heads"]:
                            src = name
                        else:
                            assert name.startswith("Feedback")
                            src = r["terminal"]
                        picks.append([src, r["heads"][src]["epoch"]])
                    ep = int(np.median([e for _, e in picks]))
                h, trace = fit(enc, xx, yy, s, dict(cfg,freeze_mode="all") if name=="Frozen" else cfg, valid, ep)
                if not part:
                    trace["from_inner"] = picks
                rec["heads"][name] = trace
                return h

            # 仅外折保存独立预测。平衡损失的先验补偿只用于患者概率。
            def retain(name, h):
                if part:
                    return
                z = infer(h, b[t]) + logit(float(yy.mean()))
                assert np.isfinite(z).all()
                pred[name] = z
                states[name] = {n: p.cpu().clone() for n, p in h.state_dict().items()}

            seed_all(s)
            if not parse_variant(v)["bulk_bn"]:
                rand = VAE.model(x,d,branch,cfg)
                retain("RandomInit", train("RandomInit", rand.encoder))
            if cfg.get("run_frozen"):
                retain("Frozen",train("Frozen",net.encoder))
            cycle_states={}
            h = train("Transfer", net.encoder)
            retain("Transfer", h)
            terminal = "Transfer"
            family = None
            dose = 0
            for i in range(1, cfg["max_updates"] + 1):
                raw, corrected, monitor = sc_view(h, sc)
                # 只有 Main_BulkBN 故意使用患者 BN 缓冲给细胞打分。
                signal = raw if parse_variant(v)["bulk_bn"] else corrected
                hr, diag = threshold(signal, family)
                family = diag["family"]
                step = dict(
                    cycle=i, source_head=terminal, cells=diag, normalization=monitor
                )
                rec["cycles"].append(step)
                if min(hr.sum(), (~hr).sum()) < 2:
                    step["reason"] = "unusable_tail"
                    break
                # 更新单细胞矩阵 W，不使用患者动态权重。
                change = update(x, hr, w, s + i, smoke)
                assert change["n_hr_shap"] == int(hr.sum()) and change["wmax"] <= 2
                step.update(change)
                step["vae"] = list(VAE.train(net, x, d, w, branch, s, i, smoke, cfg))
                assert len(step["vae"]) == (2 if smoke else cfg["feedback_epochs"])
                dose = i
                terminal = f"Feedback{i}"
                h = train(terminal, net.encoder)
                if not part and cfg.get("save_cycle_vae"):
                    cycle_states[i]={k:p.detach().cpu().clone() for k,p in net.state_dict().items()}
                    step["test_logit"]=(infer(h,b[t])+logit(float(yy.mean()))).tolist()
                step["reason"] = (
                    "below_5pct"
                    if change["relative_change"] < cfg["change_limit"]
                    else ("limit" if i == cfg["max_updates"] else "continue")
                )
                if step["reason"] != "continue":
                    break
            if part and cfg.get("stack_oof"):
                rec["oof"]={"index":t.tolist(),"score":(infer(h,b[t])+logit(float(yy.mean()))).tolist()}
            rec.update(dose=dose, terminal=terminal)
            if smoke:
                assert dose > 0
            if part:
                inners.append(rec)
            else:
                if cfg.get("save_cycle_vae"):atomic(folder/f"{tag}_cycles.pt",cycle_states)
                retain("Feedback", h)
                h_feedback = h
                # 等剂量、同种子、同细胞顺序，只将 W 固定为 1。
                control = deepcopy(init)
                for i in range(1, dose + 1):
                    list(VAE.train(control, x, d, None, branch, s, i, smoke, cfg))
                # 与外折真实剂量严格一致。只在训练侧五个子折选择对照头的轮数。
                aux = []
                for j in range(1, len(fold["parts"])):
                    u, r = map(np.asarray, fold["parts"][j])
                    assert set(u) | set(r) == set(otr) and not set(u) & set(r)
                    _, tr = fit(control.encoder, b[u], y[u], s, cfg, (b[r], y[r]))
                    aux.append(tr)
                rec["W1_inner"] = aux
                epoch = int(np.median([r["epoch"] for r in aux]))
                h, trace = fit(control.encoder, xx, yy, s, cfg, epochs=epoch)
                rec["heads"]["W1_matched"] = trace
                retain("W1_matched", h)
                # 配套保存终态 VAE 与患者模型。两者参数并不共享。
                atomic(
                    folder / (tag + "_terminal.pt"),
                    dict(
                        **run_metadata,
                        input_hashes=hashes,
                        seed=s,
                        fold=tag,
                        family=family,
                        fingerprint=fingerprint,
                        patient=states,
                        vae=net.state_dict(),
                        dose=dose,
                        smoke_cell_logits=sc_view(h_feedback, sc)[int(not parse_variant(v)["bulk_bn"])].tolist() if smoke else None,
                    ),
                )
                for m, z in pred.items():
                    head = terminal if m == "Feedback" else m
                    summary.append(
                        pd.DataFrame(
                            dict(
                                id=ids[t],
                                cohort=co[t],
                                fold=tag,
                                model=m,
                                variant=v,
                                seed=s,
                                logit=z,
                                probability=expit(z),
                                epoch=rec["heads"][head]["epoch"],
                                cycles=dose if m in ("Feedback", "W1_matched") else 0,
                            )
                        )
                    )
            save(checkpoint, rec)
            print(
                "PART",
                key,
                tag,
                part,
                dose,
                rec["heads"]["Transfer"]["epoch"],
                round(time.time() - start, 1),
                flush=True,
            )
        if cfg.get("oof_only"):continue
        dest = out_dir / f"{key}_{tag}.tsv"
        pd.concat(summary).to_csv(dest.with_suffix(".tmp"), sep="\t", index=False)
        dest.with_suffix(".tmp").replace(dest)
        print("DONE", dest, torch.cuda.max_memory_allocated() if x.is_cuda else 0, flush=True)


if __name__ == "__main__":
    v, s, parts = sys.argv[1:]
    run(v, int(s), list(map(int, parts.split(","))), bool(os.getenv("SMOKE")))


# 以下只读接口在独立脚本中调用。训练过程不加载扰动结果。
def reload(
    checkpoint,
    x,
    v,
    genes,
    obs,
    head="Feedback",
    expected_seed=None,
    legacy_record=None,
):
    from .DEEP_BCE_ARCHITECTURE import DeepBCE
    from .in_silico_perturbation import InSilicoPerturbation
    from .VAE_ARCHITECTURE import VAE as Network

    obj = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # 41042 的终态没有保存架构字段。仅允许用同目录、同指纹的逐折记录补全。
    if legacy_record is not None:
        r = legacy_record
        if (
            "head_style" in obj
            or obj["fingerprint"] != r["fingerprint"]
            or r["part"] != 0
            or r["dose"] != obj["dose"]
        ):
            raise ValueError("旧版检查点和记录不配对")
        obj.update(
            head_style="legacy",
            variant=r["variant"],
            seed=r["seed"],
            family=r["cycles"][-1]["cells"]["family"] if r["cycles"] else None,
        )
    if obj.get("variant") != v or (
        expected_seed is not None and obj["seed"] != expected_seed
    ):
        raise ValueError("模型身份不符")
    donor_order = sorted(obs.donor_id.astype(str).unique().tolist())
    if "genes" in obj:
        if obj["genes"] != list(genes) or obj["donor_order"] != donor_order:
            raise ValueError("Checkpoint gene order or donor mapping does not match input")
    if obj.get("vae_architecture",base(v)) != base(v) or x.shape != (len(obs),len(genes)):
        raise ValueError("Checkpoint architecture or dimensions do not match input")
    net = Network(len(genes),len(donor_order),base(v),
                  dropout=obj.get("vae_dropout",0.1),free_bits=obj.get("free_bits",0.))
    net.load_state_dict(obj["vae"])
    model = DeepBCE(net.encoder, style=obj["head_style"],dropout=obj.get("head_dropout",0.2))
    model.load_state_dict(obj["patient"][head])
    analysis = InSilicoPerturbation(
        model.to(x.device).eval(),
        x,
        genes,
        obs,
        obj["family"] if head == "Feedback" else None,
        parse_variant(v)["bulk_bn"],
    )
    return net.to(x.device).eval(), analysis
