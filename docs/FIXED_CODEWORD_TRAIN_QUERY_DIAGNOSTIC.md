# 固定阶段二/三模型：train/query 开发诊断 v1

本包依据 `analyses/uniform_margin_k3_remaining_errors_20260917_v1/report.md`，仅对既有模型和图片做只读诊断。它不训练、不调用优化器或 backward、不更新模型参数、不生成图片、不选择超参数；不加载 M0、decoy 或普通分类数据，不包含区域隔离，也不代表完整方法。密码学所有权绑定仍未验证。

## 输入、范围与硬性停止条件

仅使用 WatermarkNN 实例 `/root/autodl-tmp/WatermarkNN`：

- train：`data/codeword_k3_s314159_train_v2`
- query：`data/codeword_k3_s314159_query_v2`
- manifest：两个目录各自的 `codeword_manifest.json`，字节必须等于下述已核验 SHA256。
- 实验名：`codeword_k3_s314159_uniform_margin_development_e120_20260917_v1`。
- 默认只检查项目根目录和 `runs` 下的同名实验目录，必须恰有一个存在。找不到或同时存在两个即报错；绝不挑“最新”目录。非标准位置或确认重复副本后，可由操作者明确给出 `--experiment-root /绝对/实验目录`，预检与执行均须使用相同参数。
- 每个 `stage2`、`stage3` 中的 `checkpoint` 目录必须恰有一个 `.t7/.pt/.pth` 文件，`ledger` 必须恰有一个 `.jsonl`。目录不唯一时不能靠文件日期自动选择。

| 证据 | 固定 SHA256 |
|---|---|
| stage2 最终 checkpoint | `96550c7d3ee823d926ea907a9b82eb3c26f025b6d4c1ceca62f8dd5d5d13c905` |
| stage3 最终 checkpoint | `ec04cfbaf3667afb3ba361e9c53582795027b9d420652dfde5c164624ad58842` |
| manifest | `61f044d619ab9d7d3e5d420a17d19170abd4beda06bb6e1ae5acfc6dc72ff200` |

实际 checkpoint 字节先通过固定 SHA256，再进行可信历史文件的 `torch.load(weights_only=False)`。同时比对 ledger、checkpoint 内阶段/身份/代码字/120轮/uniform/间隔参数/激活身份记录，并确认 stage3 的实际父哈希等于固定 stage2 哈希。间隔参数仅校验历史值 `margin_weight=0.5, margin=1.0`，诊断不改变它们。

包内既有模型架构、加载器、协议及其运行依赖的源码哈希还须与两个阶段 ledger 的 `source_provenance.runtime_sha256` 一致；本次独立诊断源码由自己的包清单记录，不冒充历史训练源码。

预期每个 split：3 身份 × 16 位置 × 200 张 = **9,600 张**。两个 split 共 **19,200 张不同输入**，分别通过两个固定模型，共 **38,400 次模型—图片推理**。stage2 的 id_2 明确标为未激活身份诊断，不解释为保持失败。

使用现有兼容的 AutoDL Python/CUDA 环境；Python 至少 3.10，运行依赖在 `requirements-fixed-codeword-diagnostic.txt`。不建议为本诊断替换已完成开发实验的 torch/torchvision 配对。预检记录实际依赖版本；缺依赖或 CUDA 不可用时停止，不自动安装、不自动降级到 CPU。

## 核查证据的边界

1. **文件完整性**：读取实际 PNG，核对 manifest 中逐文件 MD5、解码像素 MD5、split 汇总哈希、文件数量与唯一性，另记每个文件 SHA256。结束前复查输入字节。manifest 历史 `datasets.*.root` 只记录为来源；按固定当前目录加 manifest 相对路径解析，不改写 manifest，不跳过校验。
2. **标签绑定**：核对 manifest 身份目录/代码字/逐文件顺序，文件名 `pos_00..15_sample_000..199.png`、`labels.txt`、实际 `ImageFolderCustomClass.imgs` 标签及推理批次加载标签；报告位置为 **1 起始**。
3. **生成规则一致性**：只读取已有 32×32 RGB 图片。按仓库生成器的规则检查对应位置顶部色条的全部像素及底部白色位置框，独立解码色条符号并核对目标标签。生成器源码以 `reference/make_codeword_trigger_sets.py.txt` 作为只读规则参考，既不导入也不执行。没有生成对照图片。
4. 第3项的通过仅支持已检查的**位置/符号标记**一致，不证明随机背景和 seed 的完整生成规则，不认证该源码修订就是当时实际执行版本。随机背景/原始生成器执行版本仍标记未验证。文件哈希不能代替语义核查。

校验失败、歧义、缺文件、非有限 logits、形状错误、样本数不符、模型状态改变均停止。识别率低或全部预测错误不是技术失败，工具不设识别率门槛。失败输出保留 `failure.json`；只有 `completion.json` 的 `passed=true` 且 `inference_executed=true` 才代表本次推理完成。`preflight.json` 通过本身不代表后续推理成功。

## 完整上传及服务器操作

### 1. 本地 Windows PowerShell 上传

先把下列连接信息替换为 **WatermarkNN 实例**控制台给出的实际 SSH 信息。两个文件必须一起上传；不要上传权重或重新生成数据。

```powershell
Set-Location D:\research\GitHubBaselines\WatermarkNN
$DiagHost = '替换为WatermarkNN实例SSH主机'
$DiagPort = '替换为SSH端口'
scp -P $DiagPort `
  .\deliverables\fixed_codeword_diagnostic_20260917_v1.tar.gz `
  .\deliverables\fixed_codeword_diagnostic_20260917_v1.tar.gz.sha256 `
  "root@${DiagHost}:/root/autodl-tmp/"
```

### 2. AutoDL：校验、解压到全新目录、进入目录

在已启用原实验 Python 环境的 Bash 终端完整执行；这一步明确包含解压。`mkdir` 故意不带 `-p`，已有源码目录即停止，避免覆盖。

```bash
set -euo pipefail
cd /root/autodl-tmp
sha256sum -c fixed_codeword_diagnostic_20260917_v1.tar.gz.sha256
DIAG_SRC=/root/autodl-tmp/WatermarkNN/src_fixed_codeword_diagnostic_20260917_v1
mkdir "$DIAG_SRC"
tar -xzf fixed_codeword_diagnostic_20260917_v1.tar.gz -C "$DIAG_SRC" --strip-components=1
cd "$DIAG_SRC"
sha256sum -c SHA256SUMS
export PYTHONDONTWRITEBYTECODE=1
python -B -m unittest tests.test_fixed_codeword_diagnostic -v
```

服务器已有 torch/numpy 时，测试应为 **20项全部通过**，包括两个很小的 CPU 数值测试（非图片数据），用来检查 BN/参数保持和训练模式拒绝。若这两项跳过，说明环境依赖不齐，应修复所选环境后再继续。测试不读取真实模型、不进行 GPU 推理。

### 3. AutoDL：预检（无模型 forward）

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/src_fixed_codeword_diagnostic_20260917_v1
sha256sum -c SHA256SUMS
python -B diagnose_fixed_codeword_models.py \
  --mode preflight \
  --project-root /root/autodl-tmp/WatermarkNN \
  --device cuda --batch-size 100 \
  --out /root/autodl-tmp/WatermarkNN/diagnostics/fixed_codeword_train_query_20260917_v1_preflight
```

预检会读取并审计19,200张现有图片、核对源码、检查 CUDA 可用性，并在 CPU 反序列化两个已匹配哈希的模型。**不执行模型 forward，不证明 GPU 推理已成功**。输出 `preflight.json`、`sample_audit.jsonl`、`data_audit.json` 和 `completion.json`。CUDA/依赖或数据失败时停止处理，不修改输入。此处目录不能提前创建。

### 4. AutoDL：固定模型推理

确认预检命令成功后执行。此命令仍会重新预检，不信任过期的预检结果。

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/src_fixed_codeword_diagnostic_20260917_v1
python -B -c 'import json; from pathlib import Path; p=Path("/root/autodl-tmp/WatermarkNN/diagnostics/fixed_codeword_train_query_20260917_v1_preflight/completion.json"); d=json.loads(p.read_text()); assert d["passed"] is True and d["inference_executed"] is False'
sha256sum -c SHA256SUMS
python -B diagnose_fixed_codeword_models.py \
  --mode run \
  --project-root /root/autodl-tmp/WatermarkNN \
  --device cuda --batch-size 100 \
  --out /root/autodl-tmp/WatermarkNN/diagnostics/fixed_codeword_train_query_20260917_v1
```

如果工具报告两个候选实验目录，先人工确认实际路径，再在**预检、执行两个命令**中都加 `--experiment-root /你确认的绝对实验目录`。数据仅接受上述明确的当前 train/query 路径，不搜索同名副本。不要删除或改名原始模型以绕过 checkpoint 歧义。

每次输出必须是全新目录；已有目录即使为空也拒绝。若失败后重试，为预检和推理分别选择新的版本后缀，并同步修改第4步检查的预检完成文件路径；保留原失败目录。不要把输出指定在源码、data、checkpoint 或本实验目录内部。

## 推理和产物解释

两模型收到**同一批相同 tensor**，无随机增强、无打乱、workers=0。现有确定性预处理为 PIL RGB → CenterCrop(32) → ToTensor → Normalize(mean=(.4914,.4822,.4465), std=(.2023,.1994,.2010))。模型 `eval()`，参数 `requires_grad=False`，forward 使用 `torch.inference_mode()`；禁用 TF32，启用确定性算法。全部参数及 buffers（包含 BN running_mean/var/counter）前后状态哈希必须一致，磁盘模型字节也须不变。

**train 图片使用确定性评估预处理，所得结果不等同于训练时增强条件下的准确率**，也不等同于历史在线训练样本子集、变化中的模型统计。query 仍是已使用过的开发诊断集，不是未接触的最终测试集。

| 输出 | 内容 |
|---|---|
| `sample_audit.jsonl` | 19,200行：身份、1起始位置、split、相对文件标识、实际/manifest哈希、实际加载/文本/目标标签、分开的完整性与标记证据 |
| `samples.jsonl` | 19,200个配对样本行，每行保存两个模型的完整10类logits、预测、正确性、目标差值和配对变化；相当于38,400组logits |
| `positions.csv` / `summary.json` | 96组（全部48位置 × 两split），每组200张；阶段准确率、logit差及配对变化；JSON另含分布、完整类别票数 |
| `train_query_comparison.csv` | 全部48位置的两split准确率/退化比较、正确转错误比例和描述性证据 |
| `report.md` | 自动生成的重点表：id_0第5/11位，id_1第13/8位；train/query退化及logit对比和解释边界 |
| `preflight.json` | 实际路径、模型/父模型/清单/源码哈希、历史间隔参数、依赖版本、设备和预处理 |
| `completion.json` | 实际推理总数及输出文件SHA256；状态不变的证据在summary中 |

三个数值定义：

- `target_minus_max_nontarget = z[target] - max(z[j], j != target)`。
- `target_minus_id2_symbol = z[target] - z[id_2同位置符号]`；只在目标符号不同的位置统计。相同符号时保存 `null`、从汇总排除，不能当0混入均值；id_2自身全部不适用。
- 配对 delta 为 S3−S2；准确率变化以百分点记录。正确转错误同时报告“占全部200张”和“占S2原本正确图片”两个分母。S2无正确图片时后者为 `null`。

logits 差是未校准的原始分数差，**不是概率或经过校准的置信度**。JSON中的准确率/比例采用0..1，报告表中显示百分比。全量分布含均值、中位数、p10/p90、最小/最大及≤0比例，零分数差可能是平票，不自动等同于错误；top1平票取较小类别。

train和query均退化支持“既有训练样本也存在保持不足”的描述；query退化而train不退化支持“查询泛化不足”的描述。这些都是固定样本的统计证据，不区分所有潜在机制，不构成因果结论。连续logit变化应与准确率共同观察；低准确率本身不自动指向区域隔离。此次不做梯度冲突诊断，不新增训练模块。

## 本地验证状态

本地纯标准库测试18项通过；另2项依赖torch/numpy的CPU状态保持测试因本地无运行依赖而跳过。包内 `TEST_RESULTS.txt` 保存实际输出，构建器还校验Python语法、文件清单及包内容哈希。没有在本地运行真实checkpoint反序列化、真实图片审计或GPU推理；**服务器预检和GPU推理尚未执行**，不因路径或历史哈希已找到就声称本次数据/环境验证通过。

完整包文件清单见 `FILE_LIST.txt`，源码指纹与参考来源见 `DIAGNOSTIC_BUNDLE.json`。已有运行依赖源码按原字节复制，仅新增独立诊断入口、测试、说明和构建产物；未修改历史源码/清单/结果。
