"""终态独立审计。无需读取 SCAN-B 或外部患者的结局。"""

import argparse, json
from pathlib import Path
import torch, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc
from scipy.sparse import load_npz
from SIDISH import SIDISH as app, VAE


def draw(out, a, groups, name):
    xy = a.obsm["X_umap"]
    fig, axs = plt.subplots(1, len(groups), figsize=(6 * len(groups), 5), squeeze=False)
    for ax, (title, g) in zip(axs[0], groups.items()):
        for j, lab in enumerate(sorted(set(g))):
            take = np.asarray(g) == lab
            ax.scatter(
                *xy[take].T, s=2, label=lab, rasterized=True, c=[plt.cm.tab10(j % 10)]
            )
        ax.set_title(title)
        ax.legend(fontsize=7, markerscale=3, loc="best")
        ax.set_axis_off()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / (name + "." + ext), dpi=300)
    plt.close(fig)


def export(ko, z, root, out, genes, top, threshold):
    out.mkdir(exist_ok=False, parents=True)
    ko.setup_ppi_network(root, threshold).to_csv(
        out / "network.tsv", sep="\t", index=False
    )
    ko.obs.assign(logit=ko.logits, risk=ko.before, HR=ko.hr).to_csv(
        out / "cells.tsv.gz", sep="\t"
    )
    (out / "cut.json").write_text(
        json.dumps(dict(cut=ko.cut, fit=ko.fit), allow_nan=False)
    )
    ko.get_MarkerGenes().to_csv(out / "markers.tsv", sep="\t", index=False)
    a = sc.AnnData(z, obs=ko.obs.copy())
    sc.pp.neighbors(
        a, n_neighbors=15, use_rep="X", random_state=209, transformer="sklearn"
    )
    sc.tl.umap(a, random_state=209, maxiter=200)
    a.obs.assign(x=a.obsm["X_umap"][:, 0], y=a.obsm["X_umap"][:, 1]).to_csv(
        out / "umap.tsv", sep="\t"
    )
    draw(
        out,
        a,
        {
            "Cell type": a.obs.celltype_major,
            "Donor": a.obs.donor_id,
            "Baseline": np.where(ko.hr, "HR", "BG"),
        },
        "umap",
    )
    for mode, ppi in [("single", False), ("ppi1", True)]:
        table = ko.run_Perturbation(genes, ppi)
        table.to_csv(out / (mode + ".tsv"), sep="\t", index=False)
        # 按全细胞平均风险下降排序。两种模式独立选取，双敲使用邻域并集。
        topgenes = table.gene.iloc[:top].tolist()
        pairs = ko.run_double_Perturbation(topgenes, ppi)
        pairs.to_csv(out / (mode + "_double.tsv"), sep="\t", index=False)
        matrix = pd.DataFrame(np.nan, index=topgenes, columns=topgenes)
        for row in pairs.itertuples():
            i, j = row.gene.split("+")
            matrix.loc[i, j] = matrix.loc[j, i] = row.delta_mean
        fig, ax = plt.subplots(1, 2, figsize=(12, 6))
        ax[0].barh(topgenes[::-1], table.delta_mean.iloc[:top][::-1])
        ax[0].set_xlabel("Mean score decrease")
        img = ax[1].imshow(matrix, cmap="coolwarm")
        ax[1].set_xticks(range(len(topgenes)), topgenes, rotation=90, fontsize=7)
        ax[1].set_yticks(range(len(topgenes)), topgenes, fontsize=7)
        fig.colorbar(img, ax=ax[1], label="Double perturbation")
        fig.tight_layout()
        for ext in ["pdf", "png"]:
            fig.savefig(out / (mode + "." + ext), dpi=300)
        plt.close(fig)
        after = ko.annotateCells(table.targets.iloc[0].split(";"))
        direction = np.char.add(
            np.where(ko.hr, "HR→", "BG→"), np.where(after > ko.cut, "HR", "BG")
        )
        ko.obs.assign(before=ko.before, after=after, transition=direction).to_csv(
            out / (mode + "_top_cells.tsv.gz"), sep="\t"
        )
        draw(
            out,
            a,
            {
                "Before": np.where(ko.hr, "HR", "BG"),
                mode + " " + topgenes[0]: direction,
            },
            mode + "_transition",
        )


from SIDISH.settings import config, bulk_input, device, root, wu_metadata

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="Main")
    p.add_argument("--seed", type=int, default=209)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--threshold", type=int, default=800)
    p.add_argument("--string", default=None)
    p.add_argument("--device", choices=("auto","cpu","cuda"))
    p.add_argument("--fold",default="external")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--from-41042", type=Path)
    args = p.parse_args()
    v, s = args.variant, args.seed
    cfg = config()
    if args.device:
        cfg["device"] = args.device
    output = root(cfg,args.smoke)
    f = (args.from_41042 or output)/f"artifacts/{v}_{s}/{args.fold}_terminal.pt"
    string = args.string or cfg["string_dir"]
    if not string:
        raise ValueError("Specify --string or string_dir for PPI export")
    q, _, hashes = bulk_input(cfg)
    print("INPUT HASHES",hashes,flush=True)
    ix = q["ix"]
    obs, genes, _ = wu_metadata(cfg,ix)
    assert 2 <= args.top <= len(genes)
    counts = load_npz(Path(cfg["data_dir"])/"wu.npz")[:,ix].tocsr()
    if args.smoke:
        j = np.concatenate([np.flatnonzero(obs.donor_id.astype(str).to_numpy()==donor)[:128]
                            for donor in sorted(obs.donor_id.astype(str).unique())])
        counts,obs = counts[j],obs.iloc[j]
    x = torch.as_tensor(counts.toarray(),device=device(cfg),dtype=torch.float32)
    assert x.shape == (len(obs),len(genes))
    obj = torch.load(f, map_location="cpu", weights_only=True)
    rec = json.loads(f.with_name(f"{args.fold}_0.json").read_text())
    assert rec["fold"] == args.fold and rec["fingerprint"] == obj["fingerprint"]
    if not args.from_41042:
        assert obj["fold"] == args.fold and obj["head_style"] == cfg["head_style"]
    net, ko = app.reload(
        f,
        x,
        v,
        genes,
        obs,
        expected_seed=s,
        legacy_record=rec if args.from_41042 else None,
    )
    out = (output/("perturb_41042" if args.from_41042 else "perturb")) / f"{v}_{s}"
    export(
        ko, VAE.getEmbedding(net, x), string, out, genes, args.top, args.threshold
    )
    (out / "DONE.json").write_text(
        json.dumps(
            dict(
                args={k: str(val) for k, val in vars(args).items()},
                sha=app.sha(f),
                fingerprint=obj["fingerprint"],
            ),
            indent=2,
        )
    )
