"""适配原 PPINetworkHandler。离线读取 STRING，符号映射后只保留当前面板，显式限制邻域。"""

from pathlib import Path
import pandas as pd
import gzip
from collections import defaultdict


def neighbors(edges, symbol, cut):
    result = set()
    for u, v, score in edges:
        if float(score) >= cut and symbol in (u, v):
            result.update([u, v])
    return sorted(result - {symbol})


class PPINetworkHandler:
    def __init__(self, genes):
        self.genes = set(genes)
        self.graph = defaultdict(set)

    def load_network(self, root, threshold=800):
        # 本项目探索性门槛，分数 0–1000。不能把 0.8 直接和原始整数比较。
        if not 1 <= threshold <= 1000:
            raise ValueError("STRING 阈值单位应为 1–1000")
        root = Path(root)
        info = pd.read_table(root / "9606.protein.info.v12.0.txt.gz", usecols=[0, 1])
        mapping = {k: v for k, v in info.values if v in self.genes}

        def edges():
            with gzip.open(root / "9606.protein.links.v12.0.txt.gz", "rt") as f:
                if f.readline().split()[:3] != [
                    "protein1",
                    "protein2",
                    "combined_score",
                ]:
                    raise ValueError("STRING 表头")
                for row in f:
                    a, b, score = row.split()
                    if a in mapping and b in mapping:
                        yield mapping[a], mapping[b], int(score)

        return self.from_edges(edges(), threshold)

    def from_edges(self, edges, threshold):
        self.graph.clear()
        weights = {}
        for a, b, w in edges:
            if a == b or a not in self.genes or b not in self.genes or w < threshold:
                continue
            self.graph[a].add(b)
            self.graph[b].add(a)
            key = tuple(sorted((a, b)))
            weights[key] = max(w, weights.get(key, 0))
        self.ppi_df = pd.DataFrame(
            [(a, b, w) for (a, b), w in sorted(weights.items())],
            columns=["Source", "Target", "Weight"],
        )
        if self.ppi_df.empty:
            raise ValueError("面板无匹配互作，禁止退化为单基因")
        return self.ppi_df

    def get_neighbors(self, target_gene):
        if target_gene not in self.genes:
            raise KeyError(target_gene)
        first = self.graph[target_gene]
        second = {j for n in first for j in self.graph[n]} - first - {target_gene}
        return sorted(first), sorted(second)
