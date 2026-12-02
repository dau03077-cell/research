# WatermarkNN 受控多身份水印对照

新增入口 `run_controlled.py`，复用兄弟目录 `FedIPR/controlled_compare` 的共同配置、数据清单、预算、模型导出、评估和比较工具。完整配置差异、FileZilla 清单、AutoDL 命令、测试及未验证事项见 [共同交付说明](../FedIPR/CONTROLLED_COMPARISON.md)。

现有训练/评估入口和所有历史结果均未修改。实际模型仍来自本仓库原样的 `models/resnet.py`（PreActBlock ResNet18）。新入口预算为每轮合计 1000 次、每正式阶段 120 轮合计 120000 次。共同主表只使用图片识别率，代码字位置、汉明距离和链结果不混入。

本次没有训练、生成图片或执行真实 M0 核验。下一步仅安排共同无水印 M0 核验与 K=3 stage 1 两轮短程检查。新查询结果要求已有生成清单证明身份依据；任意池留出不称为独立身份查询。
