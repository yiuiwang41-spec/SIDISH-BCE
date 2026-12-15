# v2 修改清单

| 文件 | 函数或入口 | 改动 |
|---|---|---|
| config.json、SIDISH/settings.py | config、bulk_input、wu_metadata、p1_contract | 统一解析路径与设备，动态对齐基因和供体，记录实际哈希，校验旧权重显式合同 |
| SIDISH/VAE_ARCHITECTURE.py、SIDISH/VAE.py | Encoder、VAE.forward、load_wu、optimizer、pretrain、train | dropout、逐维 minibatch Free bits、原始与优化 KL、分阶段优化器和衰减，写入 P1 配置与来源 |
| SIDISH/DEEP_BCE_ARCHITECTURE.py、SIDISH/DEEP_BCE.py | DeepBCE、fit | 支持两种患者头与可配置概率，保留历史层名称 |
| SIDISH/SIDISH.py | run、reload | 基于运行配置读取输入，保存终态模型身份、基因与供体顺序，加载旧格式并检查输入一致性 |
| scripts/init.py、scripts/dispatch.py、submit.sh | initialize、main、Slurm 作业链 | 生成 Donor/LowKL 和其他臂任务，显式映射 Main_BulkBN，动态 ARI 数组 |
| scripts/report.py、scripts/qc.py、scripts/perturb.py、followup_41042 | 指标、P1 QC、PPI 与终态 ARI | 配置路径和动态维度，按任务清单验证表格与配对，PPI 阶段校验 STRING |
| env.sh、scripts/run_local.sh、scripts/test_v2.py、requirements.txt | 本地和 CPU 验证入口 | 独立于 Slurm 的入口，合成数据测试与跨平台依赖说明 |

默认 VAE/患者头 dropout 为 0.1/0.2，Free bits 为 0.0。P1 使用全参数 AdamW，lr 1e-4，wd 0.01。反馈使用 Adam，lr 1e-4，wd 0。matrix_only 对矩阵衰减。新增分支默认与其各自的基线实现一致。原始 aux 脚本归档在 compare/legacy_tools。

预训练只保存 w0 和 P1 曲线。W1_matched 在外折内按真实剂量使用当前配置重建。提交脚本将扰动保留为独立入口，训练无需 STRING 数据。
