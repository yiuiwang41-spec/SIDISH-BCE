"""从公开快照构建与 locked/B.json 完全对应的输入。不读取历史运行目录。"""

import csv, gzip, json
from pathlib import Path
import pandas as pd, numpy as np
from scipy import sparse
from download import RAW as raw, ROOT, check, digest

work = ROOT / "data"
locked = ROOT / "locked"


def labels():
    def geo(platform):
        result = {}
        with gzip.open(raw / f"{platform}.txt.gz", "rt") as f:
            for row in csv.reader(f, delimiter="\t"):
                if not row:
                    continue
                if row[0] == "!Sample_title":
                    result["id"] = row[1:]
                if row[0] == "!Sample_characteristics_ch1" and row[1].startswith(
                    "lymph node status:"
                ):
                    result["node"] = [v.partition(": ")[2] for v in row[1:]]
        return pd.DataFrame(result).set_index("id")

    s = pd.concat([geo(11154), geo(18573)])
    s = s.loc[s.index.str.fullmatch("F[0-9]+")]
    assert len(s) == 3273 and s.index.is_unique
    scan = s.node.map({"NodePositive": 1, "NodeNegative": 0})
    t = pd.read_table(raw / "TCGA-BRCA.clinical.tsv.gz").set_index("sample")
    t = t[t["sample_type.samples"] == "Primary Tumor"].sort_index()
    t = t.loc[
        t.index.isin(pd.read_table(raw / "TCGA-BRCA.star_tpm.tsv.gz", nrows=0).columns)
    ]
    n = t["ajcc_pathologic_n.diagnoses"].str.extract(
        r"^N([0123])(?:$|[abc]$|mi$| \()", expand=False
    )
    tc = n.map({"0": 0, "1": 1, "2": 1, "3": 1})
    assert tc.groupby(tc.index.str[:12]).nunique().max() == 1
    tc = tc[~tc.index.str[:12].duplicated()]
    d = (
        pd.read_table(raw / "met_data_clinical_sample.txt", comment="#")
        .merge(
            pd.read_table(raw / "met_data_clinical_patient.txt", comment="#"),
            on="PATIENT_ID",
            validate="many_to_one",
        )
        .set_index("SAMPLE_ID")
    )
    d = d[
        (d.SAMPLE_TYPE == "Primary")
        & d.index.isin(
            pd.read_table(
                raw / "met_data_mrna_illumina_microarray.txt", nrows=0
            ).columns
        )
    ]
    assert d.PATIENT_ID.is_unique
    k = pd.to_numeric(d.LYMPH_NODES_EXAMINED_POSITIVE, errors="coerce")
    met = (k > 0).where(k >= 0)
    groups = ["SCAN", "TCGA", "MET"]
    lab = [z.dropna().astype(int).rename("y") for z in (scan, tc, met)]
    checks = [
        "27d9a20ec10bf0369f4fc61a2e00a44f75b2758ff4e72b2929ef3734dccc97f5",
        "beffe3da7efea9708b7924878dbedb99fca2d8d98093ab28fb7ebe294f42bb2b",
        "b1f84077a48b7a89be59184928d3f7891f7aad640da0aa8b507c764218fd89f3",
    ]
    for co, v, h in zip(groups, lab, checks):
        p = raw.parent / f"{co}_labels.tsv"
        import hashlib

        content = v.to_csv(sep="\t", lineterminator="\n").encode()
        if hashlib.sha256(content).hexdigest() != h:
            raise ValueError(f"{co} labels or sample order changed")
        if p.exists() and p.read_bytes() != content:
            raise FileExistsError(p)
        p.write_bytes(content)
        print(co, len(v), v.sum())
    ids = np.concatenate([v.index.to_numpy(str) for v in lab])
    y = np.full(len(ids), -1)
    y[: len(lab[0])] = lab[0].values
    return ids, np.repeat(groups, list(map(len, lab))), y


def audit(name, t):
    print(name, t, flush=True)
    (work / (name + ".json")).write_text(json.dumps(t, indent=2, ensure_ascii=False))


def obs():
    import scanpy as sc, anndata as ad

    path = raw / "Wu_cellxgene.h5ad"
    f = ad.read_h5ad(path, backed="r")
    ids = np.flatnonzero(f.obs.subtype.astype(str).eq("TNBC"))
    meta = f.obs.iloc[ids][
        ["donor_id", "treatment_status", "treatment_details", "celltype_major"]
    ].copy()
    assert len(ids) == 42512 and meta.donor_id.nunique() == 10 and meta.index.is_unique
    meta.groupby(
        ["donor_id", "treatment_status", "treatment_details"], observed=True
    ).size().to_csv(work / "TNBC_donors.tsv", sep="\t")
    x = f.raw.X[:].tocsr()[ids].copy()
    x.eliminate_zeros()
    genes = f.raw.var_names.str.split(".").str[0]
    assert (
        np.isfinite(x.data).all()
        and np.all(x.data >= 0)
        and np.all(x.data == np.rint(x.data))
        and genes.is_unique
    )
    f.file.close()
    a = ad.AnnData(x.astype("f"), obs=meta, var=pd.DataFrame(index=genes))
    sc.pp.filter_cells(a, min_genes=200)
    sc.pp.filter_genes(a, min_cells=3)
    counts = a.X.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    # 不指定 top N，使用安装版 Scanpy 的默认 Seurat 筛选参数。
    sc.pp.highly_variable_genes(a)
    a.var.to_csv(work / "hvg_audit.tsv", sep="\t")
    m = a.var.highly_variable.to_numpy()
    # 固定项目使用的 HVG 与 HGNC 注释，避免新版注释改变基因顺序。
    mapping = pd.read_table(
        locked / "wu_hvg.tsv", index_col=0, keep_default_na=False
    ).symbol.replace("", np.nan)
    if not mapping.index.equals(a.var_names[m]):
        raise ValueError("HVG drift: check Scanpy / NumPy versions")
    syms = a.var_names[m].map(mapping)
    good = syms.notna()
    idx = pd.factorize(syms[good], sort=True)
    conv = sparse.csr_matrix(
        (np.ones(good.sum(), "f"), (np.flatnonzero(good), idx[0])),
        shape=(len(syms), len(idx[1])),
    )
    C = (counts[:, m] @ conv).tocsr()
    assert np.all(C.data == np.rint(C.data))
    sparse.save_npz(work / "wu.npz", C)
    pd.Series(idx[1], name="symbol").to_csv(work / "wu.tsv", sep="\t", index=False)
    a.obs.to_csv(work / "wu_obs.tsv", sep="\t")
    audit(
        "Wu_QC",
        dict(
            source=path.name,
            sha256=digest(path),
            scanpy=sc.__version__,
            tnbc=len(ids),
            before_genes=len(genes),
            cells=a.n_obs,
            genes=a.n_vars,
            hvg=int(m.sum()),
            unmapped=int((~good).sum()),
            mapped=C.shape[1],
            donors=int(a.obs.donor_id.nunique()),
        ),
    )


def bulk(k):
    ids, co, y = labels()
    assert len(set(ids)) == len(ids)
    assert ((y >= 0) == (co == "SCAN")).all()
    assert (int((y >= 0).sum()), int(y[y >= 0].sum())) == (3180, 1167)
    for j in json.load(open(locked / (k + ".json"))):
        tr, te = j["parts"][0]
        assert not set(tr) & set(te) and min(y[tr]) >= 0 and len(j["parts"]) == 6
        assert sorted(sum([b for a, b in j["parts"][1:]], [])) == sorted(tr)
        for a, b in j["parts"][1:]:
            assert not set(a) & set(b) and sorted(a + b) == sorted(tr)
        if j["tag"].startswith("cv"):
            assert min(y[te]) >= 0
        else:
            assert max(y[te]) == -1
    genes = pd.read_table(work / "wu.tsv", keep_default_na=False).symbol.values
    mats = []
    src = {}
    stats = []
    assert pd.unique(co).tolist() == ["SCAN", "TCGA", "MET"]
    for i, c in enumerate(["SCAN", "TCGA", "MET"]):
        use = ids[co == c]
        unit = "log2(TPM+1)"
        if c == "SCAN":
            p = raw / "scan.gz"
            m = pd.read_csv(p, index_col=0).loc[:, use]
            assert (
                np.isfinite(m.to_numpy()).all() and m.min().min() >= np.log2(0.1) - 1e-8
            )
            # 先恢复 FPKM，再以全部基因之和转 TPM。未按结局或方差截断。
            # GEO 文件把 log2(0.1) 写为 -3.32192809488736。先精确恢复该符号的零，不按表达阈值过滤。
            zero = m.min().min()
            assert abs(zero - np.log2(0.1)) <= 16 * abs(np.spacing(np.log2(0.1)))
            mask = m.eq(zero)
            print("SCAN source zero", repr(zero), int(mask.sum().sum()))
            m = (np.exp2(m) - 0.1).mask(mask, 0.0)
            assert m.min().min() >= 0
            del mask
            m = m * 1e6 / m.sum()
            assert np.allclose(m.sum(), 1e6)
            m = np.log2(1 + m.groupby(level=0).sum())
        elif c == "TCGA":
            p = raw / "TCGA-BRCA.star_tpm.tsv.gz"
            m = pd.read_table(p, index_col=0).loc[:, use]
            m = np.exp2(m) - 1
            assert m.min().min() >= 0 and np.allclose(m.sum(), 1e6, rtol=0.02)
            mp = raw / "gencode.v36.annotation.gtf.gene.probemap"
            src[mp.name] = digest(mp)
            m.index = m.index.map(pd.read_table(mp).set_index("id").gene)
            m = np.log2(1 + m.groupby(level=0).sum())
        else:
            assert c == "MET"
            p = raw / "met_data_mrna_illumina_microarray.txt"
            m = pd.read_table(p, index_col=0).loc[:, use].groupby(level=0).mean()
            unit = "native normalized Illumina log intensity, stress only"
        src[p.name] = digest(p)
        if i == 0:
            ix = np.flatnonzero(np.isin(genes, m.index))
            assert len(ix) > 0 and len(set(genes[ix])) == len(ix)
            pd.DataFrame(dict(symbol=genes[ix], wu_col=ix)).to_csv(
                work / f"{k}_panel.tsv", sep="\t", index=False
            )
        miss = genes[ix][~np.isin(genes[ix], m.index)]
        pd.Series(miss, name="absent").to_csv(
            work / f"{c}_absent.tsv", sep="\t", index=False
        )
        obs = m.reindex(genes[ix], fill_value=0).to_numpy().T.astype("f")
        if c == "MET":
            bad = ~np.isfinite(obs)
            print(
                "array missing entries, patients, genes",
                bad.sum(),
                bad.any(1).sum(),
                bad.any(0).sum(),
            )
            pd.DataFrame(dict(gene=genes[ix], missing=bad.sum(0))).to_csv(
                work / "MET_incomplete.tsv", sep="\t", index=False
            )
            pd.DataFrame(dict(id=use, missing=bad.sum(1))).to_csv(
                work / "MET_incomplete_samples.tsv", sep="\t", index=False
            )
            # 芯片压力测试沿用原文外部整列缺基因补零；部分缺测另外记录，单列完整患者。
            obs[bad] = 0
        assert np.isfinite(obs).all()
        stats.append(
            dict(
                cohort=str(c),
                n=len(obs),
                unit=unit,
                genes=len(ix),
                absent=len(miss),
                coverage=1 - len(miss) / len(ix),
                mean=float(obs.mean()),
                zero=float((obs == 0).mean()),
                sd=float(obs.std()),
            )
        )
        if c == "SCAN":
            sd = obs.astype(float).std(0)
            pd.DataFrame(
                dict(symbol=genes[ix], sd=sd, zero_frac=(obs == 0).mean(0))
            ).to_csv(work / "B_scan_gene_audit.tsv", sep="\t", index=False)
            print(
                "constant genes",
                genes[ix][sd == 0],
                "smallest nonzero SD",
                sd[sd > 0].min(),
            )
        mats.append(pd.DataFrame(obs, index=use))
        del m
    x = pd.concat(mats).loc[ids].to_numpy()
    assert x.shape == (len(ids), len(ix))
    np.savez(work / f"{k}.npz", x=x, y=y, cohort=co, ids=ids, ix=ix)
    audit(
        k + "_audit",
        dict(
            stats=stats,
            files=src,
            sha=digest(work / f"{k}.npz"),
            split=digest(locked / f"{k}.json"),
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if (ROOT / "config.local.json").exists():
        raise FileExistsError("config.local.json")
    check()
    cfg = json.loads((ROOT / "config.json").read_text())
    if digest(locked / "B.json") != cfg["split_sha"]:
        raise ValueError("Invalid split")
    work.mkdir(exist_ok=False)
    obs()
    bulk("B")
    # 仅核对跨平台数值指纹。训练时保留原始 float32 精度，并严格校验本机文件 SHA。
    import hashlib

    expected = json.loads((locked / "matrix.json").read_text())
    with np.load(work / "B.npz") as q:
        if sorted(q.files) != sorted(expected):
            raise ValueError("Unexpected B.npz fields")
        for key in q:
            a = q[key]
            if key == "x":
                a = np.round(a.astype("float64"), 10)
            got = [list(a.shape), a.dtype.str, hashlib.sha256(a.tobytes()).hexdigest()]
            if got != expected[key]:
                raise ValueError(f"Value mismatch in {key}")
    if (
        digest(work / "B_panel.tsv")
        != "f4c32dcde8dc73788acaf3f7f7985fb00a35320524f529452007262d208fcf49"
    ):
        raise ValueError("Panel mismatch")
    local = ROOT / "config.local.json"
    cfg["data_sha"] = digest(work / "B.npz")
    with local.open("x") as f:
        json.dump(cfg, f, indent=2)
    print("READY", local, cfg["data_sha"])
