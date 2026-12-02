# 独立无水印 AlexNet M0

实验ID `clean_alexnet_m0_20261009_v1`。只实现用户确认的普通分类训练方案，不启动训练。本包不导入WatermarkNN水印训练模块，不读取触发器、代码字、代理或任何水印checkpoint，不执行FedIPR联邦训练。历史源码、模型、结果和服务器环境保持原样。

## 固定方案

| 项目 | 固定值 |
|---|---|
| 模型 | 历史FedIPR ext3200确切AlexNet，非torchvision AlexNet |
| 结构 | conv通道3→64→192→384→256→256；pool索引1/3/7；PassportPrivateBlock索引4/5/6；4096→10分类头 |
| 初始化 | seed=314159后调用原构造器，保存initial_random.pt及完整状态哈希；无输入checkpoint |
| 数据 | CIFAR-10原始50,000训练、10,000测试；唯一目录及标准文件MD5核验，另记SHA256 |
| 训练增强 | RandomCrop(32,padding=4)、RandomHorizontalFlip(p=0.5)、ToTensor、Normalize |
| 归一化 | mean=[0.4914,0.4822,0.4465]，std=[0.2023,0.1994,0.2010]，与新WatermarkNN AlexNet方法一致 |
| 更新 | batch=100，120epoch；SGD lr=0.01、momentum=0.9、weight_decay=0.0005；无调度，只有普通CE |
| 选择 | 固定第120轮final_m0.pt；不存best模型、不按测试或水印表现选择 |
| 测试 | 最后一轮保存及严格重载后仅评估一次；确定性ToTensor+Normalize，无增强，eval模式 |

每轮训练全量50,000样本且无重复/遗漏，epoch顺序由局部Generator(seed+epoch_index)生成；DataLoader num_workers=0。随机增强使用已记录种子建立的运行RNG流。保留BN普通训练行为，scale/bias按确切架构参与CE更新，没有任何签名损失。

原构造器及block文件的上游SHA256在 `audit/UPSTREAM.json`；模型适配层也原样复制自已交付AlexNet包。ConvBlock和Passport卷积按其原构造器初始化；Passport scale=1、bias=0，BN默认状态，分类头使用PyTorch Linear原初始化。源文件、PyTorch版本、初始化checkpoint及状态哈希一并保存。相同seed不承诺跨软件版本或GPU逐位复现。

## 预算与记录

预期训练 **6,000,000次普通样本呈现、60,000次optimizer.step**。最终普通测试 **10,000次前向**单独计数；训练预算不含评估。水印呈现始终为0。

`steps.jsonl`记录逐批loss、实际训练正确数、梯度范数、有限性、索引、标签、增强输入张量SHA256和学习率；`epochs.jsonl`记录每轮训练损失/在线增强条件下正确数/预算。该训练正确率来自不断更新的模型和随机增强，不等同于固定模型确定性训练池正确率。

`evaluation/top1.jsonl`保存普通测试逐图片target/prediction，`evaluation/inputs.jsonl`保存确定性输入摘要，`evaluation/result.json`给出正确数、总数、CE和模型/BN不变检查。未进行水印测试，未生成实验图片。

训练前保存 `initial_random.pt`、`initialization.json`；首个真实optimizer更新前后状态及非零梯度记录在 `first_update.json`。最终checkpoint要求所有张量名称/尺寸/类型精确匹配，有限值检查及共享权重别名一致性，strict=True加载并比对完整模型状态。无strict=False、无随机回退、无恢复旧checkpoint入口。

## 输出与来源合同

输出根目录默认为操作说明中的全新 `WatermarkNN/m0_runs/clean_alexnet_m0_20261009_v1`；后台任务日志放在独立 `m0_jobs/`。不覆盖已有目录，也不自动重启失败任务。完整来源包括源码逐文件快照、原配置、CIFAR哈希、环境、预检/测试来源、随机初始化、损失日志、输入轨迹、实际预算及模型/普通测试。

训练完成且所有核验通过才产生 `complete.json`，封存全部上述工件；随后在同级写 `<run_name>_pending_contract.json`，避免合同与完成标记互相引用造成哈希循环。合同四类角色source/config/training_log/completion指向实际文件，证据SHA256覆盖完整运行，状态为 **pending_manual_review**，owner_attests_unwatermarked=false，review_note为空。

它是机器生成的真实来源记录，**不是人工审查通过**。既有WatermarkNN AlexNet加载器会拒绝它。后续人工审查完成后，应另建经过明确审查的合同，保留原待审查合同及所有封存证据；本包没有自动批准命令，也不启动水印实验。

后台启动器只管理本次新建子进程，断开SSH不终止普通任务。成功需要进程返回0、运行完整性通过、待审查合同证据通过；记录 `exit.json`。非零退出保留失败目录。断电、SIGKILL等无法由Python写出退出记录，缺少exit.json表示“仍运行或中断，未确定完成”，绝不据PID文件宣称成功。

见 `AUTODL_COMMANDS.md` 的上传、校验、解压、独立环境、CPU测试、只读预检和后台执行步骤。服务器预检、GPU更新和真实训练本轮均未执行。
