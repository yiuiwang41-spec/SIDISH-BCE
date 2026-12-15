import os, json, hashlib, random
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.special import expit


def seed_all(s):
    import torch

    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def atomic(p, content):
    import torch

    q = p.with_suffix(".tmp")
    torch.save(content, q)
    os.replace(q, p)


def token(k):
    h = hashlib.sha256()
    for p in sorted(Path("SIDISH").glob("*.py")) + [
        Path(f"data/{k}_audit.json"),
        Path("data/Wu_QC.json"),
        Path("data/wu.npz"),
        Path("data/wu_obs.tsv"),
    ]:
        h.update(p.read_bytes())
    return h.hexdigest()


def threshold(logits, family=None):
    # 所有候选都换算到风险概率的密度，避免跨尺度误比 AIC。
    if not np.isfinite(logits).all():
        raise FloatingPointError("invalid risk")
    p = expit(logits.astype(float))
    if np.ptp(p) == 0:
        return np.zeros(len(p), bool), dict(family=family, reason="constant")
    u = np.clip(p, 1e-12, 1 - 1e-12)
    rows = []
    errors = {}
    for name, dist in [
        ("Beta", stats.beta),
        ("Weibull", stats.weibull_min),
        ("Gamma", stats.gamma),
        ("Exponential", stats.expon),
    ]:
        if family and family != name:
            continue
        try:
            if name == "Beta":
                z = u
                params = dist.fit(z, floc=0, fscale=1)
                jac = 0
            else:
                # 概率为 P，变换 H=−ln(1−P)>0，密度乘以 1/(1−P)。
                z = -np.log1p(-u)
                params = dist.fit(z, floc=0)
                jac = z
            ll = np.sum(dist.logpdf(z, *params) + jac)
            npar = 1 if name == "Exponential" else 2
            cut = dist.ppf(0.9, *params)
            if name != "Beta":
                cut = -np.expm1(-cut)
            if not np.isfinite([ll, cut]).all():
                raise ValueError("nonfinite")
            rows.append(
                dict(
                    family=name,
                    params=list(map(float, params)),
                    aic=float(2 * npar - 2 * ll),
                    bic=float(npar * np.log(len(z)) - 2 * ll),
                    ks=float(stats.kstest(z, dist.cdf, args=params).statistic),
                    cut=float(cut),
                )
            )
        except (RuntimeError, ValueError, ArithmeticError) as e:
            errors[name] = str(e)
    # 固定分布族后重新拟合参数。这里的 AIC 用于工程选型。
    best = min(rows, key=lambda r: r["aic"]) if rows else None
    hr = p > best["cut"] if best else np.zeros(len(p), bool)
    record = dict(
        family=best["family"] if best else family,
        errors=errors,
        fits=rows,
        n_clipped=int((p != u).sum()),
        reason="ok",
    )
    if min(hr.sum(), (~hr).sum()) < 2:
        record.update(
            reason="unusable_fitted_tail",
            raw_n=int(hr.sum()),
            empirical=float(np.quantile(p, 0.9)),
        )
        hr = p > record["empirical"]
    record["n"] = int(hr.sum())
    return hr, record


def update(counts, hr, w, seed, smoke):
    import shap, torch
    from sklearn.ensemble import RandomForestClassifier

    ids = np.flatnonzero(hr)
    bg = np.flatnonzero(~hr)
    rng = np.random.default_rng(seed)
    # 所有高危细胞均参与。仅对背景等量采样，区别于全背景。
    tr = rng.permutation(
        np.r_[ids, rng.choice(bg, len(ids), replace=len(bg) < len(ids))]
    )
    x = counts.cpu().numpy()
    rf = RandomForestClassifier(
        n_estimators=8 if smoke else 100,
        criterion="log_loss",
        max_depth=8,
        min_samples_leaf=3,
        random_state=seed,
        n_jobs=int(os.getenv("OMP_NUM_THREADS", "2")),
    ).fit(x[tr], hr[tr].astype(int))
    explainer = shap.TreeExplainer(rf, feature_perturbation="tree_path_dependent")
    prev = float(w.norm())
    s = 0.0
    num = 0
    for a in np.array_split(ids, (len(ids) + 255) // 256):
        sv = explainer.shap_values(x[a], check_additivity=False)
        phi = sv[1] if isinstance(sv, list) else sv[:, :, 1]
        assert phi.shape == x[a].shape and np.isfinite(phi).all()
        np.testing.assert_allclose(
            phi.sum(1) + explainer.expected_value[1],
            rf.predict_proba(x[a])[:, 1],
            atol=1e-4,
        )
        # 逐细胞正向贡献，背景不更新。无 logFC 或表达量方向过滤。
        inc = np.where(phi > 0, expit(100 * phi), 0).astype("f")
        j = torch.as_tensor(a, device=w.device)
        new = (w[j] + torch.as_tensor(inc, device=w.device)).clamp_max(2.0)
        delta = new - w[j]
        num += int((delta > 0).sum())
        s += float(delta.square().sum())
        w[j] = new
    return dict(
        n_hr_shap=len(ids),
        changed=num,
        relative_change=float(np.sqrt(s) / prev),
        wmax=float(w.max()),
    )
