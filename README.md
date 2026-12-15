# BRCA SIDISH BCE v2

本目录从 BRCA_SIDISH_BCE 独立派生。采用 Python 3.11 或 3.12，并准备与系统匹配的 PyTorch。安装其余依赖用 requirements.txt。compare 是历史对照归档，其中脚本和路径用于阅读旧实验，运行入口为 scripts/run_local.sh。

## 本地运行

```bash
bash scripts/run_local.sh --config /absolute/path/config.json test
bash scripts/run_local.sh --config /absolute/path/config.json full
bash scripts/run_local.sh --config /absolute/path/config.json qc Donor 209
bash scripts/run_local.sh --config /absolute/path/config.json terminal 0
bash scripts/run_local.sh --config /absolute/path/config.json collect
bash scripts/run_local.sh --config /absolute/path/config.json perturb --variant Donor --seed 209
```

test 自建临时数据，包含所有分支、报告、聚类和扰动。full 运行 P1、折内训练及预测统计。terminal 的索引按 branches 外层、seeds 内层展开，collect 在全部索引完成后执行。QC 和扰动使用同一配置，只有 PPI 扰动需要 STRING。训练产物写入 output_dir，SMOKE=1 产物写入 output_dir/smoke。SMOKE 仅用于诊断。可用 SIDISH_PYTHON 指定 Python 解释器。

## 输入与路径

相对路径以配置文件所在目录解析。可用 SIDISH_DATA_DIR、SIDISH_SPLIT_FILE、SIDISH_PRETRAINED_DIR、SIDISH_LABELS_DIR、SIDISH_STRING_DIR、SIDISH_OUTPUT_DIR 和 SIDISH_DEVICE 覆盖。device 支持 auto、cpu、cuda。cuda 不可用时回退到 CPU 并记录。正式 GPU 调度由 submit.sh 单独管理，需要提供 SIDISH_GPU_PARTITION、按需提供 SIDISH_CPU_PARTITION、SIDISH_SLURM_ACCOUNT 和 SIDISH_GPU_GRES。

- data_dir 包含 B.npz、B_panel.tsv、wu.npz、wu.tsv、wu_obs.tsv。B.npz 需要 x、ix、ids、cohort、y，可附 genes 明示列顺序。B_panel.tsv 与 wu.tsv 使用 symbol 列，ix 必须匹配基因顺序。训练队列以外的 y 为 -1。wu_obs.tsv 首列为细胞 ID，含 donor_id 与 celltype_major。矩阵行顺序对应元数据。
- split_file 使用锁定 parts 格式。每折首对索引为外层训练/测试，其余为内折，内折验证必须互不重叠且覆盖外层训练集。
- labels_dir 放置各队列的 `<cohort>_labels.tsv`，首列为 ID，另有 y。报告写入预测锁后才读标签。
- data_sha、split_sha 可置 null。实际 SHA256 始终打印，也写入终态与运行指纹。随包的 config.json 保留现有 SCAN-B 预期哈希。新数据可取自己的哈希或显式置空。
- pretrained_dir 可为空。若指定，目录中可提供 B_<arm>_<seed>/w0.pt。新版权重必须匹配输入与 P1 设置的 contract。旧权重需为 legacy_pretrain.<arm><seed> 显式提供经独立数据溯源核验的 contract、sha256、token。contract 内容见 SIDISH/settings.py 的 p1_contract，须来自历史权重的真实训练输入和配置。已配置历史目录但权重缺失时会补训。存在但核验失败的权重会报错。
- 配置默认新增 Donor、LowKL。Main_BulkBN 复用 Main 的 P1。设置 head_style=legacy 才使用旧 41042 患者头。Free bits 和分阶段优化器配置见修改清单。

此次验证使用实际的软件依赖和合成矩阵执行 CPU 闭环。真实队列、正式 GPU 训练以及历史集群作业之外的数据复现仍需另行验证。

## Seed 209 的 Bulk 基线

`baselines/` 包含训练阳性率、Ridge、PCA32 + Ridge、LightGBM、Random Forest、XGBoost，以及与七个反馈分支配对评估和制表的代码。训练与比较读取与 v2 相同的本地配置。原始数据、训练权重、样本级预测和集群日志需要各自单独提供。

以附带的六折划分为例，从仓库根目录执行：

```bash
source env.sh
export SIDISH_CONFIG="$PWD/config.json"
repo="$PWD"
mkdir -p bulk_runs/{linear,trees,paired}
for i in 0 1 2 3 4 5; do
  (cd "$repo/bulk_runs/linear" && mkdir -p out && python "$repo/baselines/linear_lightgbm.py" "$i")
  (cd "$repo/bulk_runs/trees" && mkdir -p out && python "$repo/baselines/forest_xgboost.py" "$i")
done
cd "$repo/bulk_runs/paired"
python "$repo/baselines/compare.py" --linear ../linear/out --trees ../trees/out \
  --sidish-predictions /absolute/path/to/v2/run/out
python "$repo/baselines/make_table.py"
```

比较程序使用 seed 209 的完整外折与外部预测。ROC-AUC、AP、Brier 和配对 bootstrap 结果分别保存在 metrics.tsv 和 paired_delta.tsv。
