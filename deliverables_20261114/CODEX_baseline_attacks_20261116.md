# 任务：对 FedIPR 和 BlackMarks 的 K=3 模型做微调攻击和剪枝攻击

## 目标

对两个基线已经训好的 CIFAR-10 · PreAct ResNet18 · K=3 最终模型，做和本文方法**完全相同**的两种去水印攻击，记录每个攻击点的普通准确率和每个身份的验证结果。结果要能和本文方法的攻击结果画在同一张图上。

本文方法的攻击脚本是 `WatermarkNN/implementations/robustness_attacks_20261115_v1/attack.py`，设置以它为准。先读一遍。

## 攻击对象（先确认，找不到就停下来问，不要猜）

1. **BlackMarks**：`BlackMarks/blackmarks_k3_resnet_20261029_v1` 的正式输出目录（服务器上默认 `/root/autodl-tmp/blackmarks_runs/k3_resnet_formal_20261029_v1`）。里面有 `final.pt`、`keys.pt`、`grouping.json`、`signatures.json`、`result.json`。每个身份 54 位，每位 1 张密钥图，top-1 类别经 `grouping` 映射成比特，见 `baseline.py` 的 `decode_top1`。
2. **FedIPR**：`fedipr_codeword_protocol_20261027_v1` 在 resnet 后端、K=3 下的正式输出，即 `outputs_codeword/cw_k3_resnet_<时间戳>/` 的第 3 阶段目录，里面有 `final_model.pth` 和 `codeword_evaluation.json`。模型用该包 `run_codeword_stage.py` 的 `build_model` / FedIPR 的 `extension.model.build_from_state` 重建。查询集是 `final_query`，每位置 200 张，16 位逐位多数票，精确匹配，见 `codeword_eval.py`。

两个基线的模型构建、归一化、查询图片预处理、判定规则都**必须调用各自原代码**，不要重写，也不要换成本文方法的归一化（FedIPR 用 mean 0.507/0.487/0.441、std 0.267/0.256/0.276；BlackMarks 用上游 `method/core.py` 的 `normalize_pixels`）。

## 第 0 步：重现未攻击结果（硬性门槛）

攻击前，先用你的评估代码测未攻击的最终模型，要求普通分类正确数、每个身份的正确位数和是否精确匹配，与该基线已封存的 `result.json` / `codeword_evaluation.json` **完全相等**。不相等就报错退出，不要继续攻击，也不要调整评估代码去凑数。

## 攻击设置（与本文方法逐项一致，不许改）

**攻击者数据**：CIFAR-10 训练集中各类均匀抽取的 10%，共 5000 张。抽取方法照抄 `attack.py`：`torch.randperm(50000, generator=torch.Generator().manual_seed(20261115))`，按这个顺序每类取前 500 张，最后排序。把索引写进 `attacker_subset.json`，并和本文方法服务器上的 `/root/autodl-tmp/WatermarkNN/attacks/resnet_k3_v1/attacker_subset.json` 逐项比较，必须完全相同。训练时的数据增强用 RandomCrop(32, padding=4) + RandomHorizontalFlip，归一化用该基线自己的归一化。

**微调**：训练全部参数，损失只用交叉熵。优化器 SGD，momentum 0.9，weight_decay 5e-4，lr 恒定。lr 分别取 1e-3 和 1e-2，每个 lr 都从未攻击的模型重新开始，各训 20 轮，batch 100，shuffle 种子 314159，在第 5、10、15、20 轮结束时各评估一次。

**剪枝**：取所有 Conv2d 和 Linear 层的 `weight`，按绝对值做全局排序，阈值为 `torch.kthvalue(所有权重绝对值, int(rate × 总数))`，把绝对值不超过阈值的权重置零，剪完不再训练。剪枝率取 0.1、0.3、0.5、0.7、0.9，每个剪枝率都从未攻击的模型重新开始。FedIPR 的 passport 层如果不是标准 Conv2d，把它实际做卷积用的权重也算进去，并在报告里写明具体包含了哪些参数。

**评估**：普通准确率用 CIFAR-10 测试集全部 10000 张；水印验证用各基线自己的查询集和判定规则。测试集只用于评估，不能用于攻击。

## 输出

每个基线一个全新的输出目录，已存在就拒绝运行，不覆盖。目录里包含：

- `settings.json`：上面全部设置、攻击对象 checkpoint 的 SHA256、脚本的 SHA256。
- `attacker_subset.json`
- `results.jsonl`：一行一个攻击点，共 14 行（未攻击 1 行、微调 8 行、剪枝 5 行），字段如下：
  `attack`（none / finetune / prune）、`strength`、`ordinary_correct`、`ordinary_count`，
  以及 `identities`：每个身份一项，包含 `identity`、`bits_correct`、`bits_total`（FedIPR 为 16，BlackMarks 为 54）、`exact_match`。
- 运行日志里每个攻击点打印一行，格式和 `attack.py` 相同：`finetune lr=0.01 ep=10 acc=xx.xx% id_0:a/b id_1:a/b id_2:a/b`。

## 流程

1. 先写 CPU 合成数据单测：子集抽取、剪枝比例（剪完零值比例约等于 rate）、结果行格式。
2. 每个基线加一个 `--smoke` 模式：微调只训 1 轮 20 个 batch，剪枝只做 0.5。先在服务器上跑通 smoke，再跑正式实验。
3. 给出 AutoDL 上的完整命令（解压、校验、smoke、正式运行、查看进度），写成中文。

## 禁止

- 不改两个基线和本文方法的任何已有文件，只新增文件。
- 不调参，不挑 checkpoint，不重试后只报好结果。某个基线出错或第 0 步对不上时，保留现场，停下来报告。
- 不写方法之间的比较结论，只输出实测数字。

## 补充：统计检验 p 值（每个攻击点、每个身份都要算）

本文方法的验证除了精确匹配，还报告精确 p 值，门槛 p < 0.001（事先固定）。基线用对应的检验，同样报告：

- **FedIPR（码字协议版）**：与本文方法相同，16 位、每位 0–9。直接调用本目录下的 `pvalue_for_codex.py` 中的 `exact_pvalue(hist, codeword)`，其中 `hist[p][s]` 是第 p 个位置 top-1 为类别 s 的查询图数量（每个位置 10 个计数）。先运行 `python pvalue_for_codex.py`，确认打印 `pvalue self-test ok`。
- **BlackMarks**：54 位二进制，每位 1 张密钥图。p = P(Binomial(54, 0.5) ≥ 正确位数)，用 `fractions.Fraction` 或 `math.comb` 精确计算，不要用正态近似。

`results.jsonl` 每个身份增加字段 `p_value`；FedIPR 再加 `hist`（16×10 的票数）。日志每个身份打印成 `id_0:a/b,p=1.2e-04`。不同基线、不同攻击点都用同一个门槛，不许改。
