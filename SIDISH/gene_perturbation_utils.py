import numpy as np
from scipy.sparse import lil_matrix


class GenePerturbationUtils:
    """Utility functions for gene perturbation tasks."""

    @staticmethod
    def knockout_gene(adata, gene):
        """
        Knock out a gene's expression by setting its values to zero in the expression matrix.

        Parameters:
            adata: AnnData
                An AnnData object containing gene expression data.
            gene: str
                Name of the gene to knock out.

        Returns:
            lil_matrix:
                A copy of the expression matrix with the specified gene's expression set to zero.
        """
        gene_index = adata.var.index.get_loc(gene)
        X = lil_matrix(adata.X.copy())
        X[:, gene_index] = 0
        return X

    @staticmethod
    def get_cogenes(adata, network_df, genename):
        """
        Retrieve co-expressed genes (neighbors) from the PPI network for a given gene.

        Parameters:
            adata: AnnData
                An AnnData object containing gene expression data.
            network_df: pd.DataFrame
                A DataFrame containing the PPI network information.
            genename: str
                The gene for which to find co-expressed partners.

        Returns:
            list:
                A list of co-expressed gene names (excluding the input gene).
        """
        co_genes = (
            set(network_df["Source"])
            .union(network_df["Target"])
            .intersection(adata.var.index)
        )
        co_genes.discard(genename)
        return list(co_genes)

    @staticmethod
    def adjust_expression(adata, genename, network_df):
        """
        Modify gene expression for perturbation by knocking out the target gene and its co-expressed genes.

        Parameters:
            adata: AnnData
                An AnnData object containing gene expression data.
            genename: str
                The gene to knock out.
            network_df: pd.DataFrame
                A DataFrame containing the PPI network information.

        Returns:
            AnnData:
                A new AnnData object with the expression of the target gene and its co-expressed partners set to zero.
        """
        co_genes = GenePerturbationUtils.get_cogenes(adata, network_df, genename)
        X_ = GenePerturbationUtils.knockout_gene(adata, genename)

        if co_genes:
            gene_indices = [adata.var.index.get_loc(gene) for gene in co_genes]
            X_[:, gene_indices] = 0  # Knock out co-expressed genes

        adata_p = adata.copy()
        adata_p.X = X_.tocsr()
        return adata_p


# 中文修改：保留官方 AnnData 接口。批量筛查只复制本次输入，禁止原位改写 Wu 矩阵。
def zero_columns(x, cols):
    if x.ndim != 2 or len(cols) == 0 or min(cols) < 0 or max(cols) >= x.shape[1]:
        raise ValueError("基因下标无效")
    a = x.clone()
    a[:, list(cols)] = 0
    return a


def analyze_perturbation_effects(before, after, cut, donors):
    """原版净翻转率、单侧符号检验和 Wilcoxon。另按供体配对，避免把细胞当独立供体。"""
    import pandas as pd
    from scipy.stats import binomtest, wilcoxon

    if not np.isfinite([before, after]).all():
        raise ValueError("nonfinite")
    hr = before > cut
    stay = after > cut
    if not 0 < hr.sum() < len(hr):
        raise ValueError("高风险分组不可用")
    hb = int((hr & ~stay).sum())
    bh = int((~hr & stay).sum())
    delta = before - after
    by = pd.Series(delta).groupby(np.asarray(donors)).mean()

    def test(z):
        return float(wilcoxon(z, alternative="greater").pvalue) if np.any(z) else 1.0

    return dict(
        n_hr=int(hr.sum()),
        hr_to_bg=hb,
        bg_to_hr=bh,
        hr_to_hr=int((hr & stay).sum()),
        bg_to_bg=int((~hr & ~stay).sum()),
        net_pct=100 * (hb - bh) / hr.sum(),
        hr_flip_pct=100 * hb / hr.sum(),
        delta_mean=delta.mean(),
        delta_hr=delta[hr].mean(),
        n_donors=len(by),
        p_flip=(
            binomtest(hb, hb + bh, 0.5, alternative="greater").pvalue
            if hb + bh
            else 1.0
        ),
        p_score=test(delta),
        p_donor=test(by.values),
    )
