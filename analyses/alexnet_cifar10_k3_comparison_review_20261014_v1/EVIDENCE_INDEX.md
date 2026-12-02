# 关键证据位置

完整SHA256及读前后状态见evidence.json。以下为代码/配置事实，不等于服务器执行验收。

| 检查项 | 文件位置 |
|---|---|
| 原ResNet正式配置 | [run.json:8](D:/research/GitHubBaselines/WatermarkNN/artifacts/continual_codeword_full_k3_20260918_v1/run.json:8) |
| 4096维和严格架构接口 | [adapter.py:6](D:/research/GitHubBaselines/WatermarkNN/implementations/continual_codeword_alexnet_k3_20261009_v1/models/adapter.py:6) |
| PSP/TPA定义 | [core.py:36](D:/research/GitHubBaselines/WatermarkNN/implementations/continual_codeword_alexnet_k3_20261009_v1/method/core.py:36) |
| 混合损失和BN处理 | [core.py:92](D:/research/GitHubBaselines/WatermarkNN/implementations/continual_codeword_alexnet_k3_20261009_v1/method/core.py:92) |
| 冻结、继承和输入审计 | [pipeline.py:357](D:/research/GitHubBaselines/WatermarkNN/implementations/continual_codeword_alexnet_k3_20261009_v1/method/pipeline.py:357) |
| query统计范围 | [pipeline.py:463](D:/research/GitHubBaselines/WatermarkNN/implementations/continual_codeword_alexnet_k3_20261009_v1/method/pipeline.py:463) |
| 新运行密钥与代码字 | [pipeline.py:94](D:/research/GitHubBaselines/WatermarkNN/implementations/continual_codeword_alexnet_k3_20261009_v1/method/pipeline.py:94) |
| top-1唯一精确身份判定 | [protocol.py:60](D:/research/GitHubBaselines/WatermarkNN/implementations/continual_codeword_alexnet_k3_20261009_v1/method/protocol.py:60) |
| M0固定120epoch | [train_clean.py:14](D:/research/GitHubBaselines/WatermarkNN/implementations/clean_alexnet_m0_20261009_v1/train_clean.py:14) |
| M0待审查合同 | [train_clean.py:166](D:/research/GitHubBaselines/WatermarkNN/implementations/clean_alexnet_m0_20261009_v1/train_clean.py:166) |
| FedIPR随机初始化 | [run_extended_stage.py:150](D:/research/GitHubBaselines/FedIPR/deliverables/fedipr_ext3200_20260925_v1/FedIPR_ext3200/run_extended_stage.py:150) |
| FedIPR轮次和LR延续 | [run_extended_stage.py:267](D:/research/GitHubBaselines/FedIPR/deliverables/fedipr_ext3200_20260925_v1/FedIPR_ext3200/run_extended_stage.py:267) |
| FedIPR普通预处理 | [datasets.py:23](D:/research/GitHubBaselines/FedIPR/deliverables/fedipr_ext3200_20260925_v1/FedIPR_ext3200/utils/datasets.py:23) |
| FedIPR水印ToTensor | [datasets.py:165](D:/research/GitHubBaselines/FedIPR/deliverables/fedipr_ext3200_20260925_v1/FedIPR_ext3200/utils/datasets.py:165) |
| FedIPR实际呈现子集 | [accounting.py:122](D:/research/GitHubBaselines/FedIPR/deliverables/fedipr_ext3200_20260925_v1/FedIPR_ext3200/extension/accounting.py:122) |
| FedIPR拼接更新及优化器 | [trainer_private.py:108](D:/research/GitHubBaselines/FedIPR/deliverables/fedipr_ext3200_20260925_v1/FedIPR_ext3200/experiments/trainer_private.py:108) |
| FedIPR分区/理论预算 | [continual.py:48](D:/research/GitHubBaselines/FedIPR/deliverables/fedipr_ext3200_20260925_v1/FedIPR_ext3200/utils/continual.py:48) |
| FedIPR数据来源与评价边界 | [DATA_PLAN.md:1](D:/research/GitHubBaselines/FedIPR/deliverables/fedipr_ext3200_20260925_v1/FedIPR_ext3200/DATA_PLAN.md:1) |
