# SIDISH-BCE • 乳腺癌淋巴结状态预测

用 Wu 乳腺癌单细胞图谱预训练 16 维 ZINB-VAE，在 SCAN-B 上训练淋巴结阳性二分类模型，在 TCGA-BRCA 和 METABRIC 上验证。这里的终点是淋巴结状态，不能解读为新辅助治疗 pCR 或生存预测。仅供科研。

首次使用按第 1–3 节操作。普通服务器无需 Slurm，所有命令默认在仓库根目录执行。正式训练在第 4 节选一条路线即可。仓库不包含患者数据或预训练权重。

## 1. 安装

推荐 Linux x86-64、Bash、Python 3.11 或 3.12、Git 和 curl。预处理会把全转录组读入内存，建议预留 32 GB 内存和 15 GB 以上可用磁盘，完整训练的 checkpoint 需额外空间。CPU 可跑快速验证。GPU 训练需要可用的 NVIDIA 驱动。

```bash
git clone https://github.com/yiuiwang41-spec/SIDISH-BCE.git
cd SIDISH-BCE
conda create -n sidish-bce python=3.11 pip -y
conda activate sidish-bce
python -m pip install --upgrade pip
```

不用 Conda 时可替换为 `python3.11 -m venv .venv` 和 `source .venv/bin/activate`。先按硬件选择下面一条 PyTorch 安装命令。示例是 Linux CUDA 12.4 和纯 CPU，其他平台参考 [PyTorch 2.6.0 安装表](https://pytorch.org/get-started/previous-versions/#v260)。

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
# 仅 CPU 时用下面这条替代上一条
# python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch,scanpy,shap,lightgbm,xgboost; print(torch.__version__,torch.cuda.is_available())'
bash scripts/run_local.sh test
```

测试使用临时合成数据覆盖七个原分支、组合分支、冻结、质控和扰动。正常结束会看到 `PASS ALL CPU VALIDATION` 和 `PASS COMBO`。缺少 libgomp.so.1 时在 Linux 上安装发行版的 OpenMP 运行库。不要设置 PYTHONOPTIMIZE 或使用 python -O，程序依赖断言检查数据及划分。

## 2. 从公开数据构建输入

|来源和链接|原始文件与用途|锁定样本及阳性数|
|---|---|---|
|Wu 等 [GSE176078](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078) · [CELLxGENE H5AD 原始快照](https://datasets.cellxgene.cziscience.com/a9e2497a-0600-4bbd-8095-0e1271b10b1d.h5ad)|读取 raw.X 的 UMI，按 subtype 选择 TNBC，保留治疗记录|10 位供体，42,512 个细胞|
|SCAN-B [GSE96058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96058) · [表达矩阵](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96058/suppl/GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz) · [两平台元数据](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96058/matrix/)|训练及折外测试。保留 F 加数字的原始样本，排除技术重复和状态未知者，NodePositive 为 1|3,180 / 1,167|
|TCGA-BRCA [UCSC Xena](https://gdc.xenahubs.net/) · [STAR TPM](https://gdc.xenahubs.net/download/TCGA-BRCA.star_tpm.tsv.gz) · [临床](https://gdc.xenahubs.net/download/TCGA-BRCA.clinical.tsv.gz) · [GENCODE v36](https://gdc.xenahubs.net/download/gencode.v36.annotation.gtf.gene.probemap)|原发肿瘤，按条码前 12 位去重，病理 N1–3 对 N0，排除未分类值|1,074 / 558|
|METABRIC [cBioPortal DataHub](https://github.com/cBioPortal/datahub/tree/master/public/brca_metabric)|Illumina 表达及患者、样本两张临床表。原发样本，阳性淋巴结数大于 0 对 0|1,904 / 911|

[下载清单](locked/sources.tsv) 列出全部 10 个直链、本地文件名、字节数和 SHA256。请遵守各数据源的使用和引用条款。

```bash
python scripts/download.py
python scripts/download.py --verify-only
python scripts/prepare.py
```

- 下载器将文件保存至 `labels/raw/`，验证后才从 .partial 改名，重复执行复核已有文件。离线服务器可先在联网机器运行下载器，将整个 labels/raw 复制到相同相对位置后执行后两条命令。上游文件更新导致校验不一致时，请找回清单对应版本，切勿跳过校验沿用旧折号。
- 清洗采用每细胞至少 200 个检出基因、每基因至少 3 个细胞，按每万归一化、log1p 和 Scanpy 1.10.4 默认 HVG 方法筛选。核对 2,669 个 HVG 后用 [冻结映射](locked/wu_hvg.tsv) 复用当时 [HGNC](https://www.genenames.org/download/statistics-and-files/) Approved 且 Ensembl ID 唯一的符号，66 个未匹配。映射来源表 SHA256 为 `806c55f9a3527fe220c9d99846677181534529f1231c76e97c015eaa51b96eed`。VAE 在筛选后的原始计数上训练，编码器内部执行一次 log1p。
- 与 SCAN-B 取交集得到 2,146 个基因。SCAN-B 通过 2^x − 0.1 还原 FPKM，以全库总和归一为 TPM，最终采用 log₂(TPM+1)。TCGA 按原始对数转换逆变换，映射并合并同符号后再取对数。METABRIC 保留原始归一化芯片强度，面板缺 81 个基因，另有 2 个缺测值，历史协议以 0 补齐并报告完整病例子集，只作跨平台压力测试。
- 成功标记为 `READY`。生成 data/B.npz、B_panel.tsv、wu.npz、wu.tsv、wu_obs.tsv、质控清单及 labels 下的三张结局表。外部患者在 B.npz 中的 y 为 −1。预处理核对结局与顺序，训练时不读外部结局表，报告程序写入预测锁后读取。
- [锁定划分](locked/B.json) 按患者行号索引。脚本验证标签、顺序、面板、矩阵和折文件。为容许 CPU 数学库浮点尾差，表达矩阵仅在计算[核验指纹](locked/matrix.json)时转 float64 并四舍五入至 10 位小数，模型输入仍保留原 float32。生成的 config.local.json 记录本机 B.npz 的精确 SHA256。config.json 保留历史哈希。准备脚本拒绝覆盖现有 data 或 config.local.json，重建前请另存已有目录。

## 3. 真实数据快速检查

```bash
python scripts/quick.py
```

只跑 Main、seed 209，抽取部分单细胞并缩短训练，覆盖五个外折和一次全训练集外推。检查 `quick_run/smoke/report/SUMMARY.md` 和 prediction_lock.json。该结果不能用于论文。再次运行请先归档 quick_run 和 config.quick.json。

## 4. 正式运行

### 普通服务器

```bash
unset SMOKE
export MAX_WORKERS=1
bash scripts/run_local.sh --config config.local.json full
```

默认 auto 探测 GPU，CPU 可设 `export SIDISH_DEVICE=cpu`。多进程共享一张卡时，按实际显存和 CPU 预算设置 MAX_WORKERS 与 VRAM_PER_WORKER_GB，先用 1 个进程。默认七个分支 × 3 种子，5 折外层、5 折内层早停，外部验证使用全部训练患者重拟合。若只想跑一个分支，复制 config.local.json 到根目录其他文件名，修改 branches、seeds 和 output_dir，再传给 --config。不同实验务必使用不同输出目录。

### Slurm 集群

激活环境后在共享文件系统的仓库根目录执行。先用 `sinfo` 核对所在站点的资源名。默认使用站点账户和分区。示例中注释项仅在站点要求时填写。两套流程按需选择。

```bash
# 多作业主流程，含依赖调度及聚类评估
# export SIDISH_GPU_PARTITION=your_gpu_partition
# export SIDISH_CPU_PARTITION=your_cpu_partition
# export SIDISH_SLURM_ACCOUNT=your_account
# export SIDISH_GPU_GRES=gpu:1
bash submit.sh --config config.local.json
```

```bash
# 单作业扩展实验，含参考组、基线、组合分支与分析
sbatch submit_s209_bundle.sh
# 需要指定账户、分区、资源时使用以下命令替代上面一条
# sbatch -A your_account -p your_partition --gres=gpu:1 -c 30 --mem=120G submit_s209_bundle.sh
```

单作业默认要求一张可见 CUDA GPU，30 核、120 GB 内存。并行预训练两个分支，显存较小的卡需预留两个进程的空间。首次运行自动构建参考权重和 54 个预测文件，无需旧集群目录。复用、实验编号和统计边界见 [SEED209.md](SEED209.md)。

## 5. 查看输出和可选分析

- 普通流程在 `run/report/` 写入 SUMMARY.md、metrics.tsv、paired.tsv、early_stop.tsv、cycles.tsv 和预测锁。差值按左侧减右侧，1,000 次患者分层配对 bootstrap，未计入重新训练的不确定性。
- `run/artifacts/` 保存预训练与终态，`run/logs/` 保存逐折日志。单作业输出到 `run_v21_s209_<jobid>/`，另有同名 tar.gz。压缩包包含逐患者预测，请勿公开上传。
- 下列命令均在普通 full 结束后执行。terminal 索引按分支优先、种子次序展开，默认 21 个。修改分支或种子数时相应调整。

```bash
bash scripts/run_local.sh --config config.local.json qc Donor 209
for i in {0..20}; do bash scripts/run_local.sh --config config.local.json terminal "$i"; done
bash scripts/run_local.sh --config config.local.json collect
```

只有 PPI 扰动分析需要额外下载 [STRING v12.0 人类网络](https://string-db.org/cgi/download)。

```bash
mkdir -p string
for part in info links; do
  curl -fL --retry 3 "https://stringdb-downloads.org/download/protein.${part}.v12.0/9606.protein.${part}.v12.0.txt.gz" -o "string/9606.protein.${part}.v12.0.txt.gz"
done
bash scripts/run_local.sh --config config.local.json perturb --variant Donor --seed 209 --string string
```

路径字段相对配置文件所在目录解析，命令行的 --config 与 --string 相对当前目录。可用 SIDISH_DATA_DIR、SIDISH_LABELS_DIR、SIDISH_SPLIT_FILE、SIDISH_PRETRAINED_DIR、SIDISH_STRING_DIR、SIDISH_OUTPUT_DIR 覆盖普通流程路径。使用自定义数据时须同步重建患者索引、划分和哈希，不能直接沿用本研究的 locked/B.json。
