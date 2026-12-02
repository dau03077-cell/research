# 连续代码字水印：独立 AlexNet K=3 交付

实验 ID：`continual_codeword_alexnet_k3_20261009_v1`。本包适配自己的连续水印方法，未引入 FedIPR 联邦训练、签名损失或客户端聚合。当前 **没有通过来源审查的无水印 AlexNet M0，正式启动被阻断**。本地仅执行合成张量测试；未进行正式训练、真实触发器优化或实验图片生成，未访问服务器。

## 已核对的接口与最小修改

| 项目 | 已完成 K=3 方法 | 本独立版本 |
|---|---|---|
| 实验入口 | `run_continual.py`，`method/pipeline.py` | 同名独立入口，必须从本包目录运行 |
| 模型 | PreAct ResNet18，512 维分类前特征 | **历史 ext3200 AlexNet**，4096 维分类前特征 |
| 分类头 | `linear: 512→10` | 原始 `classifier: 4096→10`；只读 `linear` 属性适配，不重复注册参数 |
| 架构 | ResNet 残差块 | Conv 3→64→192→384→256→256，pool 位于索引 1/3/7；4/5/6 为历史 PassportPrivateBlock |
| BN | 原模型 BN | 原 AlexNet 的三组 affine=False BN；原有 scale/bias 保持可训练，水印步冻结 BN 统计 |
| PSP/TPA | 分类前特征与身份×位置代理 | 公式不变，代理维度自然成为 4096；无额外投影层、辅助分类头或机制删除 |
| M0 | 已核验的 ResNet M0 | 独立 AlexNet M0 来源合同，未提供时拒绝；不加载 ResNet，不随机回退 |
| 保存/继承 | 最终 checkpoint、哈希、阶段、前缀及资产校验 | 保留全部校验，增加 architecture/experiment；严格参数名/尺寸/类型/有限值及共享参数别名校验 |

`models/alexnet.py` 和两个 block 文件与 `audit/BASELINE_PROVENANCE.json` 指向的 FedIPR ext3200 源文件逐字节相同。不是 torchvision AlexNet。历史配置 0/2 flag=false、4/5/6 flag=true；其 b/M 字段不参与这个 AlexNet 构造或 forward。仅复制模型，不调用 FedIPR 入口或改写 FedIPR 文件。

历史模型 `features.4/5/6.weight` 与 `.conv.weight` 是共享参数的两种 state_dict 名称；普通 strict=True 不能识别两份数值冲突，本包加载前额外拒绝这种冲突。仅允许一致的 `module.` 前缀整体去除。

## 固定协议与预算

基准为实际完成的 `artifacts/continual_codeword_full_k3_20260918_v1/run.json`，不是聊天中的近似值。保存于 `audit/BASELINE_PROVENANCE.json`，测试逐字段比较旧配置与新配置（只新增 architecture/experiment）。

- K=3，seed=314159，每阶段120轮，batch=100；SGD lr=0.0001、momentum=0.9、weight_decay=0.0005；每阶段新建优化器。
- 每轮普通样本50,000次、水印1,000次，10个混合步骤，保留原均匀身份/位置配额和余数轮换。
- 每阶段普通呈现6,000,000、水印120,000、优化器更新60,000；三阶段合计 **18,000,000 / 360,000 / 180,000**。
- 每身份16个代码符号、16个触发 patch、16个代理；每位置每 split 200张。embed_train/dev_query/final_query/trigger_opt 使用独立域；final_query 每身份3200张，最终K=3分母9600，dev_query同规模但分开报告。
- 原方案的独立运行随机密钥和 run_id 规则不变，因此新运行的具体代码字/图片不是历史 ResNet 图片的复用或配对。seed 控制模型训练与回放；秘密密钥由原协议独立生成。不得声称仅换模型而所有具体身份资产逐字节相同。
- PSP/TPA温度0.1，嵌入权重各0.1；输出间隔权重0.5、margin=1.0。触发器Adam lr=0.01，200步，每步16×8=128次，共25,600次/身份。初始化128次/身份；量化核验3200次/身份。参考M0前向5000次。以上独立计账，不混入嵌入预算。
- 普通评估每阶段10,000次；全部阶段合法dev/final查询合计38,400次，未注册查询19,200次；三阶段普通评估30,000次。重复阶段查询不算独立安全试验。

普通训练仍是随机Crop(32,padding=4)+Flip+原方法 Normalize；评估和水印使用确定性预处理。mean=[0.4914,0.4822,0.4465]，std=[0.2023,0.1994,0.2010]。历史FedIPR是另一套mean/std并含ColorJitter；本包不沿用其数据管道。**架构相同不代表初始化、训练和评估协议相同。** 若未来提供的 M0 采用不兼容归一化，门禁拒绝，需明确审查，不能悄悄换预处理。

## 冻结、继承与验证

固定 M0 的 eval 特征用于优化当前身份 patch/代理；旧 patch、旧代理及10个干净代理冻结。嵌入时当前模型可训练，代理全部冻结；旧身份按原uniform规则回放。阶段二/三只能继承本运行立即上一阶段最终模型及冻结资产。普通前向更新 BN，水印前向暂时冻结 BN，再恢复原状态。

独立查询只读取10类 top-1。逐位置投票，平票取最小符号；仅唯一精确匹配已激活注册身份时接受。输出全部位置票数、16位代码字、汉明距离、错误位置、唯一归因、全前缀恢复以及未注册实际试验分母。未增加阈值、未用查询选参数。

## 可复用与必须重建的资产

可复用同实例的原始 CIFAR-10 文件、协议/代码规则、数据域划分、训练调度和评估实现。必须新建经审查 AlexNet M0、M0干净代理、各身份学习 patch/代理、相应图片清单、阶段模型和结果。**旧ResNet特征代理和优化触发器不可直接加载**；旧模型、图片、源码包及结果保持原样。

阅读 `M0_STATUS_AND_PROPOSAL.md`、`FORMULA_MAPPING.md`、`AUTODL_COMMANDS.md` 和 `TESTING.md`。完整文件清单在 `FILE_LIST.txt`，校验在 `SHA256SUMS`；差异及上游未改动核验在 `audit/`。

本轮只交付K=3。单次未来运行不能证明统计显著性、密码学安全或方法优越性；与旧颜色协议及FedIPR写入验证不能直接排名。
