# 单卡 SCAN-B 验证
按 README 完成数据准备后，在根目录运行 `sbatch submit_s209_bundle.sh`。不需要课题组的旧工程或预先训练的模型。使用当前激活的 Python 环境。作业会创建独立输出目录，先运行 scripts/reference209.py，在 inputs/reference/run 下生成七分支 seed 209 结果，在 inputs/linear 和 inputs/trees 下生成 Bulk 基线。锁定 54 份预测后才开始扩展实验。

重跑扩展分析时，可通过 `SIDISH_REFERENCE_DIR` 指向同一数据、划分和代码版本生成的 inputs 目录。需保留 reference/config.json、reference/run/artifacts、pretrain.json、三组 out 目录和 trees/comparison_prediction_lock.json。脚本检查数据、折和预测哈希。使用原始运行目录，汇总压缩包不含权重。不要为不同模型或数据手动拼接该目录。

- A0 Main 复用旧模型，A1 加供体条件，A2 再降低 KL。A1/A2 均含输入和隐藏 LN，free bits 0.1。旧权重为 0，跨配置比较不能单独归因于供体。B1/B2 分别为 legacy 和 mu_ln，后缀 1/2 指旧双 LN 和 A2。C1/C2 预先指定 legacy，改变学习率、衰减与冻结范围，不能拆成单因素解释。
- S0–S3 生成年龄融合的独立内折预测。每个内训练集再留 20% 早停，未看内验证标签。二层固定 L2 C=1。年龄为共同变量，受体和 Ki67 仅限探索，未证明均为术前资料。SVC 用原始间隔排序，训练内折分数校准概率。
- 患者级区间基于固定预测。SCAN 折外筛选后最高分存在选择偏倚。临床融合用各候选的独立输出，不把外部标签用于选模。分辨率 0.3 为固定口径，0.1、0.3、0.5、1 中最高 ARI 仅作描述。末轮细胞排序对比基于面板内归一化表达，Top20 是探索设置。未覆盖整队列的周期见 incomplete_cycles.tsv。所有配置和计算预算是本项目设定。
