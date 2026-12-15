import csv
from pathlib import Path

def read(filename):
    with open(filename) as stream:
        return list(csv.DictReader(stream,delimiter="\t"))

cohorts=("SCAN","TCGA","MET")
models=["Train_Prevalence","Bulk_Ridge","Bulk_PCA32_Ridge","Bulk_RandomForest","Bulk_XGBoost","Bulk_LightGBM"]
models += [name+"/Feedback" for name in ("Main","LN","InputLN","InputLN_LN","Main_BulkBN","Donor","LowKL")]
rows={(x["cohort"],x["model"]):x for x in read("metrics.tsv")}
lines=["# Bulk 机器学习基线与 SIDISH seed 209","",
       "同一 2,146 基因面板、患者和锁定外折。内折选参，外部采用冻结训练模型。METABRIC 为跨芯片压力测试。ROC-AUC 区间为同患者分层 bootstrap 95% CI。","",
       "| 模型 | SCAN-B 折外 | TCGA 外部 | METABRIC 外部 |",
       "|---|---:|---:|---:|"]
for m in models:
    vals=[rows[c,m] for c in cohorts]
    lines.append("| "+m+" | "+" | ".join(
        f'{float(r["AUC"]):.4f} [{float(r["AUC_lo"]):.4f}, {float(r["AUC_hi"]):.4f}]' for r in vals)+" |")
lines+=["","随机森林与 XGBoost 使用原始 v2 输入。RF 为 200 树，内折选择树深和最小叶节点数。XGBoost 为 CPU histogram，100 树，内折选择树深和 L2 惩罚。两者均固定小网格。完整 TSV 同时提供 AP、Brier、区间及配对差值。"]
Path("baseline_vs_feedback.md").write_text("\n".join(lines)+"\n")
with open("baseline_vs_feedback.tsv","w") as f:
    w=csv.DictWriter(f,fieldnames=list(next(iter(rows.values())).keys()),delimiter="\t")
    w.writeheader()
    for m in models:
        w.writerows(rows[c,m] for c in cohorts)
