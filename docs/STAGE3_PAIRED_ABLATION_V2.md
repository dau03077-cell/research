# 阶段三 uniform 输出间隔配对条件消融 v2

本次交付只实现、测试、打包；本地没有训练、模型参数更新、图片生成或 GPU 推理，没有修改历史源码包、实验结果或 FedIPR。服务器预检尚未执行。

## v2 父模型预检修复

历史 checkpoint 的 `parent_hash` 是协议字段，对照 manifest 的 stage2/id_1 记录；真实 ledger 没有该字段是正常历史格式。它不是紧邻父模型文件的 SHA256，不能与 `base_checkpoint_sha256` 混用。

v2 独立验证 checkpoint 的协议字段；ledger 的 `parent_hash` 可缺省，若存在则必须与 checkpoint/manifest 一致。checkpoint与ledger必须显式包含全部共享必需字段，缺失或null拒绝，不能因两侧get均为None而通过。共享字段、完整120轮epoch_records和source_provenance均比较；checkpoint独有的actual_lr独立核查，ledger独有checkpoint_sha256对照固定阶段二文件哈希。

两侧 `base_checkpoint_sha256` 必须相等且为已核验的阶段一最终模型文件哈希：

```text
73ffe22c729d1a60b381756633ec698063363b20710d3c03281cb32e49bbfd17
```

构建时只读重算本地阶段一、二模型字节哈希。服务器预检核验阶段二字节及上述固定继承记录，不加载阶段一模型。原validate_stage_lineage、固定阶段二SHA256、代码字、承诺、阶段、身份前缀、manifest路径和哈希校验全部保留；没有修改历史文件补字段。

如果pair目录存在但没有 `preflight_complete.json`，`all`明确提示预检失败或未完成、不启动训练、保留目录并换全新v2目录。**保留服务器v1失败目录；下面的新源码和输出路径全部为v2，不将v1失败目录用作pair-root。**

本次仅修复字段校验、失败提示并更新版本和测试/说明；训练函数、参数、配对数据规则、评估口径保持v1内容。`reference/stage2_ledger.json`是实际历史ledger的逐字节只读副本，用于回归测试；checkpoint元数据fixture按历史保存结构构造，不代表已经反序列化真实checkpoint。

本地已核对真实ledger、历史保存源码及模型文件哈希；本地未执行真实checkpoint反序列化、完整数据预检、GPU推理或训练。服务器v2上传、CUDA/依赖、数据、真实checkpoint元数据预检及训练/评估均尚未执行，须按下面命令验证。3项依赖torch/numpy的运行时测试因本地缺依赖而跳过。

## 实验定位与固定配置

这是**给定一个已经具有间隔训练历史的阶段二模型，只改变阶段三间隔项**的条件消融；不是从 M0 开始的全流程有/无间隔对比。历史阶段三只作参考，绝不充当本次 B 分支结果。query 是已使用过的开发诊断集；“独立查询”只表示不用于本次参数更新，不表示未接触的最终测试集。

两支唯一父模型为既有开发实验阶段二最终模型，实际 SHA256 必须是：

```text
96550c7d3ee823d926ea907a9b82eb3c26f025b6d4c1ceca62f8dd5d5d13c905
```

| 配置 | A | B |
|---|---:|---:|
| stage / identity | 3 / id_2 | 3 / id_2 |
| margin_weight | 0 | 0.5 |
| margin | 1.0（项关闭，不生效） | 1.0 |
| 轮数 / seed | 120 / 314159 | 120 / 314159 |
| lr / batch | 0.0001 / 100 | 0.0001 / 100 |
| 普通样本每轮 | 50,000 | 50,000 |
| 水印样本每轮 | 1,000 | 1,000 |
| 优化器 | 新建 SGD，momentum=0.9，weight_decay=0.0005 | 相同且独立新建 |

每个分支有500个普通批次/轮；第50、100、…、500个批次混合100张水印，水印 BN 统计冻结，损失沿用 `clean CE + watermark CE + weight × margin loss`。每普通批次更新一次，不额外添加水印优化器步。不新增学习率调度、损失、回放策略或区域隔离。

| 实际验收目标 | 单支 | 两支合计 |
|---|---:|---:|
| 普通样本呈现 | 6,000,000 | **12,000,000** |
| 水印样本呈现 | 120,000 | **240,000** |
| optimizer.step | 60,000 | 120,000 |
| 评估图片前向（另计） | 29,200 | **58,400** |

评估每支包括 train池9,600 + query9,600 + CIFAR-10测试10,000。预检没有模型前向。训练前向呈现预算与评估预算分开记录。每个身份阶段三水印总量40,000，两支共80,000；逐位置余数沿用原轮换规则。

## 唯一实例与输入定位

仅使用项目 `/root/autodl-tmp/WatermarkNN`：

- train：`data/codeword_k3_s314159_train_v2`
- query：`data/codeword_k3_s314159_query_v2`
- manifest：train内 `codeword_manifest.json`，query内副本也须通过原字节校验。
- CIFAR-10根：`data/cifar-10-python/cifar-10-python`，其下必须有 `cifar-10-batches-py/data_batch_1..5`、`test_batch`、`batches.meta`；按 torchvision 标准 MD5 校验，无自动下载。
- 历史实验名：`codeword_k3_s314159_uniform_margin_development_e120_20260917_v1`。

默认在项目根与 `runs` 下检查同名实验目录，必须恰有一个；缺失或同时存在两个就停止，不按日期选择。可由操作者人工确认后使用 `--experiment-root /绝对/实验目录`，不会降低哈希或元数据校验。

该实验的 `stage2/checkpoint` 必须恰有一个 `.t7/.pt/.pth`，`stage2/ledger` 必须恰有一个 `.jsonl`，`stage2/evaluation` 必须恰有一个 `.json`；歧义即停止。不读 stage3 权重、不读 M0 权重、不重训阶段一/二，不对 decoy 进行新推理。

固定 manifest SHA256：`61f044d619ab9d7d3e5d420a17d19170abd4beda06bb6e1ae5acfc6dc72ff200`。

阈值复用已核验的 stage2 评估文件（SHA256：`53bfe35cfabb955c2f981019344592762c7f63e869dea15d6af02ebf63951b29`）中原 M0-decoy 校准结果：`threshold=14`，严格 `<`。只读取已存在阈值记录，不重新校准，不用此次查询结果选择阈值。完整清单、checkpoint、ledger、数据文件、CIFAR文件与源码均记录哈希。

## 配对如何成立

1. **共同起点**：每支使用独立进程，从同一固定父 checkpoint 重新反序列化模型，按原阶段边界新建 SGD，初始 momentum state 必须为空。记录完整初始优化器配置/空状态、模型所有参数/缓冲状态摘要、CPU/CUDA RNG状态摘要、环境和源码哈希；第二支与第一支逐项核对。禁止继承另一分支模型或优化器。
2. **普通数据流隔离**：沿用既有 RandomCrop(32,padding=4)、RandomHorizontalFlip、ToTensor、Normalize 和4个worker；每轮给 DataLoader 独立的 `torch.Generator`，种子为 `314159+300000+epoch`（epoch从0开始）。worker里的 Python/numpy RNG按 `torch.initial_seed()` 初始化，torch worker RNG由DataLoader初始化；每轮重新创建worker。模型或间隔计算消耗主进程 RNG 不会推进这些数据流。相对于历史训练，改变的是明确隔离数据 RNG，不改变增强规则；因此旧 stage3 不是本次配对 B。
3. **实际输入记录**：每次实际成功更新记录普通图原始索引及顺序、目标标签、增强并归一化后的完整批次 tensor SHA256（包含dtype和shape），以及实际水印身份/图片池索引/位置/批次/目标标签和 tensor SHA256。保留索引及摘要，不落盘全部图片张量。记录发生在 `optimizer.step()` 返回后；第二支在 backward/step 前逐步核对另一支已完成记录，任何输入差异即停止。
4. **最终配对验收**：逐步trace摘要、初始模型/优化器状态、实际步数/预算、训练池呈现次数和确定性评估输入摘要都必须相同，才生成 `comparison_complete.json`。单支完成时只标记待配对或已对照现有peer，不把相同seed当作配对通过。
5. **CUDA边界**：请求严格确定性算法、关闭cudnn benchmark及TF32，设置CUBLAS工作区；不支持的确定性操作会报错停止，记录错误与环境版本。实际配对数据相同不意味着两支参数/结果相同，也不承诺跨硬件、驱动和版本的逐位复现。摘要计算和同步会增加运行开销，但不改变训练输入、梯度或更新公式。

`training_trace.jsonl` 每支60,000行；保存6,000,000个普通索引、120,000条水印引用和输入摘要，通常为数十到上百MB，另有模型和评估文件。需要为新输出留足空间。

## 范围有限的继承处理与源码复用

`train_codeword.py` 现有uniform函数本身支持weight=0，基础 `validate_stage_lineage` 不要求父子margin相等；历史开发验收脚本将所有阶段weight固定为0.5。**这些历史源码均未删改**。

新入口只接受 `ablation_id=stage3_paired_ablation_20260917_v2`、指定父哈希、父stage=2/id_1/120轮/weight=0.5/margin=1.0，以及子stage=3/id_2、A或B固定配置。仍执行原始 `validate_stage_lineage`，保留代码字、commitment、parent_hash、manifest路径及哈希、uniform父模型、激活身份前缀、预算等全部检查；父模型元数据不被伪造或改写。`transition` 明确记录仅子margin_weight变化。不能把新验收套到其他父模型、阶段或任意参数。

包内历史源码按字节复制，且须匹配父模型ledger的源码指纹。`paired_epoch.py` 由原uniform单轮函数机械插入4个审计回调位置生成；测试去掉这些回调后AST须与原函数相同。优化器、BN策略、CE/margin公式、十次混合位置和回放调度没有新实现。新增控制入口负责独立进程、既有函数调用、文件保护及验收。

## 上传、校验、解压

先使用原开发实验兼容的AutoDL Python环境，Python至少3.10，torch/torchvision/numpy/Pillow要求见包内requirements文件。不要为本次实验盲目升级原环境。

本地 Windows PowerShell（仅替换WatermarkNN实例的SSH连接信息）：

```powershell
Set-Location D:\research\GitHubBaselines\WatermarkNN
$PairHost = '替换为WatermarkNN实例SSH主机'
$PairPort = '替换为SSH端口'
scp -P $PairPort `
  .\deliverables\stage3_paired_ablation_20260917_v2.tar.gz `
  .\deliverables\stage3_paired_ablation_20260917_v2.tar.gz.sha256 `
  "root@${PairHost}:/root/autodl-tmp/WatermarkNN/"
```

AutoDL Bash，先完整执行以下解压步骤。源码与输出目录都不要预先创建；`mkdir`不带`-p`是为了拒绝覆盖。

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN
sha256sum -c stage3_paired_ablation_20260917_v2.tar.gz.sha256
PAIR_SRC=/root/autodl-tmp/WatermarkNN/src_stage3_paired_ablation_20260917_v2
mkdir "$PAIR_SRC"
tar -xzf stage3_paired_ablation_20260917_v2.tar.gz -C "$PAIR_SRC" --strip-components=1
cd "$PAIR_SRC"
sha256sum -c SHA256SUMS
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B -m unittest tests.test_paired_stage3_ablation tests.test_fixed_codeword_diagnostic -v
```

测试不训练、不生成图片；有torch/numpy时额外测试数值fixture的worker RNG隔离与eval状态保持。完整依赖下41项应全部通过；本地38项通过、3项因缺少torch/numpy而跳过。包中有实际测试输出，不将跳过称为通过。

## 预检：不训练、没有模型forward

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/src_stage3_paired_ablation_20260917_v2
sha256sum -c SHA256SUMS
python -B paired_stage3_ablation.py \
  --mode preflight \
  --project-root /root/autodl-tmp/WatermarkNN \
  --pair-root /root/autodl-tmp/WatermarkNN/runs/stage3_paired_ablation_20260917_v2
```

预检核验固定阶段二模型实际字节及元数据、现有清单、19,200张train/query图片的文件/像素完整性和实际标签/位置色条规则、CIFAR训练/测试/元数据文件、CUDA、源码及固定阈值。图像生成规则证据仅覆盖已检查的标记，不认证随机背景seed或原始生成器实际执行版本；哈希一致不代替标签语义核验。

实际模型和数据路径存入预检记录。后续每项操作重新核验记录及输入字节；目录出现新歧义也停止。若需要人工指定历史实验目录，只在上述预检加 `--experiment-root /已确认/历史实验目录`；后续命令使用已记录路径，`all`如首次创建预检也支持相同选项。

## 单分支命令

以下执行A的训练与评估；以预检已成功为前提。

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/src_stage3_paired_ablation_20260917_v2
python -B paired_stage3_ablation.py --mode train --branch A \
  --pair-root /root/autodl-tmp/WatermarkNN/runs/stage3_paired_ablation_20260917_v2
python -B paired_stage3_ablation.py --mode evaluate --branch A \
  --pair-root /root/autodl-tmp/WatermarkNN/runs/stage3_paired_ablation_20260917_v2
```

B的独立命令，以及两支均完成后的比较：

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/src_stage3_paired_ablation_20260917_v2
python -B paired_stage3_ablation.py --mode train --branch B \
  --pair-root /root/autodl-tmp/WatermarkNN/runs/stage3_paired_ablation_20260917_v2
python -B paired_stage3_ablation.py --mode evaluate --branch B \
  --pair-root /root/autodl-tmp/WatermarkNN/runs/stage3_paired_ablation_20260917_v2
python -B paired_stage3_ablation.py --mode compare \
  --pair-root /root/autodl-tmp/WatermarkNN/runs/stage3_paired_ablation_20260917_v2
```

允许B先运行；后运行者与已完成者比较，但仍各自从固定阶段二加载。不要并发启动两支。直接重复`train`、`evaluate`或`compare`会拒绝已有目录，不覆盖、不续写。

## 串行完成两支：可核验地跳过已完成步骤

选择以下命令代替手工单分支命令；也可在A已完整完成而B尚未创建时使用：

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/src_stage3_paired_ablation_20260917_v2
sha256sum -c SHA256SUMS
python -B paired_stage3_ablation.py \
  --mode all \
  --project-root /root/autodl-tmp/WatermarkNN \
  --pair-root /root/autodl-tmp/WatermarkNN/runs/stage3_paired_ablation_20260917_v2
```

`all`依次执行预检（不存在时）→A训练→A评估→B训练→B评估→配对比较。已完成步骤必须通过完成标记中的文件哈希后才跳过，绝不重新训练它。如果A完成而B失败，再执行`all`会保留并跳过A、在B不完整目录处报错；不会自动删除B或重跑A/B。评估失败也不会触发重训。失败目录保留 `*_failure.json` 或未完成trace，没有完成标记不能当作成功；恢复应先人工诊断，不能靠删除历史目录自动重试。

全部输出放在本次新pair根中，分支A/B分别独立。数据/历史模型/历史实验/源码目录受保护。技术验收失败停止，低准确率、低代码字恢复率本身不是技术错误。没有有效`comparison_complete.json`不能称两支配对已完成。

## 产物与解释

| 位置 | 证据 |
|---|---|
| pair根 `preflight.json` / `input_hashes.json` / `sample_inventory.jsonl` | 实际输入路径和哈希、数据完整性/语义证据、父状态、A/B配置、继承处理、源码、环境、原阈值 |
| `A`、`B` 下 `initial_state.json` / `config.json` | 独立初始模型与优化器状态、RNG、源码/配置哈希、有限范围的条件消融标记 |
| `training_trace.jsonl` / `epochs.jsonl` | 每次成功更新的实际普通索引/增强摘要、水印引用及摘要；逐轮预算、普通/水印CE、原始间隔损失、步数及有限性 |
| `presentation_counts.json` | 每身份3,200张训练池图片在**本次分支阶段三**实际呈现次数（不是跨阶段历史次数） |
| `final.t7` / `ledger.json` / `training_complete.json` | 新分支最终模型、父/模型/源码/配置哈希、实际预算、完整训练验收 |
| `evaluation/samples.jsonl` | 每支19,200行；完整logits、预测、目标减最大非目标logit、文件标识、阶段三呈现次数 |
| `evaluation/result.json` / `positions.csv` | 每支全部48位置×两split票数/正确率/logit分布；各身份代码字恢复、汉明距离、精确恢复、原统一归因判定；普通分类准确率；train池实际呈现/未呈现子集结果 |
| `evaluation/clean_predictions.jsonl` / `input_trace.json` | CIFAR测试逐图预测，train/query/普通测试全部确定性输入摘要 |
| `comparison/report.md` / `all_positions.csv` / `comparison.json` | 重点位置表、完整96行A/B位置表、全部身份结果、普通准确率、配对验收和预算 |
| `comparison/paired_samples.jsonl` | A→B逐样本正确转错误、错误转正确、目标logit差变化及本阶段呈现次数 |

重点位置编号均从1开始：id_0第5/11位，id_1第8/13位。train池使用与query相同的 CenterCrop(32)、ToTensor、固定Normalize；关闭随机增强，eval/inference_mode，前后完整模型状态哈希必须一致。**train池评估不等于训练时增强条件下准确率**；未在本阶段呈现不意味着在阶段一/二也从未呈现，不能混淆。

A的训练 `wm_margin_loss_mean=0` 是既有实现“关闭该项”的记录，不声称A样本已经满足margin，也不是重新测得的原始间隔损失；两支真实logit差由评估单独计算。logit差不是概率或校准置信度。

归因判定复用 `eval_codeword._candidate_result` → `codeword_decision.decide_identity`：逐位置多数票、平票取较小符号，固定距离条件与唯一精确代码字匹配及激活身份范围共同判断。密码学绑定仍未验证；不报告未运行的decoy假阳性或完整链试验结果。

本次单次配对只提供给定父模型条件下的A/B描述性效果。不能用它宣称统计显著性、完整方法优越性、梯度冲突机制或必须加入区域隔离；不根据query选择参数。

## 本地测试边界

本地测试只执行纯计算、文件fixture和控制流审计；验证了原函数数值体不变、父继承保护、完整120轮调度预算、增强摘要/采样不匹配停止、输出防覆盖、已完成A不重训、固定归因规则和评估数学。无GPU运行依赖，因此worker RNG运行时测试及两个eval状态测试跳过。没有在本地反序列化真实checkpoint或执行真实数据预检/训练/评估。归档完整性及命令Bash语法另行核验。

`FILE_LIST.txt`为完整包清单；`ABLATION_BUNDLE.json`记录源码版本、逐文件哈希、原uniform函数及生成插桩函数哈希；`TEST_RESULTS.txt`保存实际测试输出。包内附原函数到观察版本的diff供审阅。现有源码按字节复制到新包，不覆盖旧包。
