"""固定终态患者网络，完整双向细胞扰动。所有下游分析均在训练结束后运行。"""

import numpy as np
import pandas as pd
import torch
from itertools import combinations
from scipy.special import expit
from scipy.stats import false_discovery_control
from .DEEP_BCE import infer, sc_view
from .Utils import threshold
from .gene_perturbation_utils import zero_columns, analyze_perturbation_effects
from .ppi_network_handler import PPINetworkHandler


def score_difference(net, log_x, cols):
    return infer(net, log_x) - infer(net, zero_columns(log_x, cols))


class InSilicoPerturbation:
    def __init__(self, h, counts, genes, obs, family=None, bulk_bn=False):
        self.genes = list(genes)
        self.lookup = {g: i for i, g in enumerate(genes)}
        self.obs = obs.copy()
        if (
            len(self.lookup) != len(genes)
            or counts.shape != (len(obs), len(genes))
            or not obs.index.is_unique
            or obs.donor_id.isna().any()
        ):
            raise ValueError("细胞或基因对齐错误")
        self.x = counts.float().log1p()
        # BN 只在未扰动图谱上估计一次。所有后续预测复用相同的缓冲和阈值。
        self.net = h.eval() if bulk_bn else sc_view(h, self.x, return_view=True)
        self.logits = infer(self.net, self.x)
        self.before = expit(self.logits)
        self.hr, self.fit = threshold(self.logits, family)
        if min(self.hr.sum(), (~self.hr).sum()) < 2:
            raise ValueError("不可分组")
        self.cut = self.fit.get("empirical")
        if self.cut is None:
            self.cut = next(
                a["cut"] for a in self.fit["fits"] if a["family"] == self.fit["family"]
            )
        np.testing.assert_array_equal(self.hr, self.before > self.cut)
        self.ppi_handler = PPINetworkHandler(genes)

    def setup_ppi_network(self, root, threshold=800):
        return self.ppi_handler.load_network(root, threshold)

    def annotateCells(self, targets):
        # 只重算原来有表达的细胞。其余细胞的扰动严格为零，避免浮点噪声影响秩检验。
        cols = [self.lookup[g] for g in targets]
        changed = (self.x[:, cols] != 0).any(1)
        after = self.before.copy()
        if changed.any():
            z = zero_columns(self.x[changed], cols)
            after[changed.cpu().numpy()] = expit(infer(self.net, z))
        return after

    def process_gene(self, genes, network=False):
        targets = set(genes)
        if network:
            if not self.ppi_handler.graph:
                raise ValueError("尚未加载网络")
            for g in genes:
                targets.update(self.ppi_handler.get_neighbors(g)[0])
        after = self.annotateCells(sorted(targets))
        return dict(
            gene="+".join(genes),
            targets=";".join(sorted(targets)),
            n_targets=len(targets),
            **analyze_perturbation_effects(
                self.before, after, self.cut, self.obs.donor_id
            )
        )

    def run_Perturbation(self, genes=None, network=False, double=False):
        genes = self.genes if genes is None else list(genes)
        if not genes or len(set(genes)) != len(genes) or double and len(genes) < 2:
            raise ValueError("检查候选基因")
        batches = combinations(genes, 2) if double else ((g,) for g in genes)
        table = pd.DataFrame([self.process_gene(g, network) for g in batches])
        # 校正范围为每张完整结果表。双敲候选经过单敲筛选，仍属探索性。
        for key in ["flip", "score", "donor"]:
            table["q_" + key] = false_discovery_control(table["p_" + key].values)
        return table.sort_values(["delta_mean", "gene"], ascending=[False, True])

    def run_double_Perturbation(self, genes, network=False):
        return self.run_Perturbation(genes, network, True)

    def get_MarkerGenes(self):
        import scanpy as sc

        a = sc.AnnData(self.x.cpu().numpy().copy(), obs=self.obs.copy())
        a.var_names = self.genes
        a.obs["risk"] = pd.Categorical(np.where(self.hr, "HR", "BG"))
        sc.tl.rank_genes_groups(
            a,
            "risk",
            groups=["HR"],
            reference="BG",
            method="wilcoxon",
            tie_correct=True,
            use_raw=False,
        )
        return sc.get.rank_genes_groups_df(a, group="HR")
