# 无水印 AlexNet M0：当前阻断与待确认方案

在本地WatermarkNN和FedIPR两项目检索并只读核验了51个checkpoint/资产候选，详见 `audit/M0_SEARCH.json`（含文件SHA256、受限加载状态、拒绝原因和读前后不变记录）。没有找到来源证据完整、架构匹配的无水印AlexNet M0。

`FedIPR/shared/M0.pth` 及preact交付中的同哈希副本是PreAct ResNet18，SHA256为 `86502e811e943e76eb717f758bb68f08fc36b27d34d161759d3cdf14c554508c`，其来源记录指向旧WatermarkNN ResNet M0，不可用于本包。其余FedIPR阶段模型有水印训练历史，不可作为clean M0。部分历史文件不被 `weights_only=True` 受限加载器接受；本轮没有放开反序列化，记录为未检查内部架构，不据文件名宣称已核实。

缺失证据：确切AlexNet无水印checkpoint及SHA256；其干净训练源码、配置、训练日志和完成记录；CIFAR/预处理/初始化来源；无水印呈现声明。哈希只能证明文件完整性，不能证明“从未嵌入水印”。

`M0_CONTRACT_BLOCKED.json` 会让preflight立即停止，不前向、不创建实验目录。模型不存在、不兼容或合同缺失时，不调用strict=False、不随机初始化回退。通过CPU测试不解除此门禁。

## 单独候选训练方案——尚未获准、未实现训练入口、未执行

建议在另一全新WatermarkNN目录，仅用CIFAR-10训练集训练同一确切AlexNet，采用本方法的Crop/Flip与mean/std。候选固定方案为seed=314159、batch=100、120轮、SGD lr=0.01、momentum=0.9、weight_decay=0.0005、无调度、无水印、无代理、无触发器；保存固定最后一轮，不按水印查询或触发效果选择。其普通样本预算6,000,000次，训练来源/数据哈希/初始化状态/实际预算/有限损失和保存重载完整记录。普通测试只报告，不据此搜索参数。

这是**待用户确认的独立干净训练方案**，不是已经优化的参数，也不是水印嵌入lr=0.0001的替代。此方案可能需要单独评估初始化质量；本次没有训练代码或执行命令绕过确认。也可提供已有来源可审查的同架构clean M0；若其归一化不同，先明确处理协议差异。

## 后续审查合同

批准并完成独立M0来源审查后，在包外创建合同，例如 `/root/autodl-tmp/WatermarkNN/m0_provenance/alexnet_clean_reviewed.json`。从 `M0_CONTRACT_TEMPLATE.json` 补全真实值；不能仅把status改成reviewed就把模型当作已验证。

必须包含四个来源角色 source/config/training_log/completion 对应的实际绝对路径，全部列入 evidence_sha256；checkpoint路径及固定SHA256；实际任务/输入/归一化；owner无水印声明；人工审查说明。模板不可运行，审核通过的合同独立于源码哈希，预检记录其哈希并在后续所有阶段重新检查。

即使架构相同，M0训练、初始权重、预处理或评估协议也可能不同，报告必须保留这一边界。正式实验必须重新从同一核验M0开始，不使用技术检查最终模型。
