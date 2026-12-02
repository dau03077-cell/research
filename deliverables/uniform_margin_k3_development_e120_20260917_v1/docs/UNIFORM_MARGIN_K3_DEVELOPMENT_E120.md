# K=3 均匀回放＋输出间隔：三阶段开发实验

本交付只准备源码、测试、上传包及命令。本轮未启动训练、未生成图片、未修改 FedIPR、历史结果或短程结果；新的三阶段服务器预检尚未执行。

用户报告三轮短程已通过预算、有限损失和溯源验收，id_0 恢复 5/16 位、汉明距离 11。此结果只作为运行检查，不用于改变间隔参数、种子、学习率或挑选模型。历史 uniform 的 stage2→stage1 v2、stage3→stage2 继承已由用户确认，本次新实验与这些历史模型分开。

## 固定实验设计

本次是**开发实验**。已有查询集已用于诊断，不称为未接触的最终测试集。区域隔离未实现，不称为完整方法。密码学绑定仍为 `unverified`，没有完整链攻击试验，完整链误归因仍标为未测试，不因单身份统计为零而声称完整链安全。

| 项目 | 固定设置 |
|---|---|
| K / 阶段 | K=3，依次 stage1 / stage2 / stage3 |
| 当前身份 | id_0 / id_1 / id_2 |
| 均匀回放激活集合 | [id_0] / [id_0,id_1] / [id_0,id_1,id_2] |
| 每阶段轮数 | 120，均使用最终模型；不按查询指标挑选中间 checkpoint |
| 原始父模型 | stage1 从原始 M0 重新开始，不继承三轮短程；stage2 从本次 stage1 最终模型；stage3 从本次 stage2 最终模型 |
| 训练参数 | seed=314159，lr=0.0001，batch=100 |
| 间隔参数 | margin_weight=0.5，margin=1.0，三阶段一致，未声称已优化 |
| 水印数据 | 每身份每位置 200 张，16 位置，共 3200 张 |
| 总水印预算 | 每轮全部激活身份合计 1000 次呈现，每阶段 120000，三阶段 360000 |
| 分身份预算 | stage1：1000；stage2：500/500；stage3：333/333/334，余数随轮次轮换 |
| 干净样本 | 每轮 CIFAR-10 50000 张 / 500 个 batch；每阶段 6000000 次样本呈现 |
| 评估 | 每个阶段最终模型评估一次全部三个合法身份及全部诱骗；固定 M0、membership-fpr=0.05 |

直接调用已通过短程运行检查的 `train_codeword.py` 与 `eval_codeword.py`，两者源码及训练调度、损失、优化器、BN 策略均不改。本交付新增的 shell 只组织预检、原入口调用和技术验收，不实现另一套训练算法。每阶段沿用原入口创建新的 SGD 优化器（momentum=0.9、weight_decay=5e-4），继承模型参数与缓冲区，不继承优化器动量。无学习率搜索、早停或参数调整。

## 仅使用 WatermarkNN 实例

| 资源 | 实际路径 |
|---|---|
| 项目 | `/root/autodl-tmp/WatermarkNN` |
| 原始 M0 | `/root/autodl-tmp/WatermarkNN/checkpoint/model_nowm_smoke.t7` |
| CIFAR-10 根目录 | `/root/autodl-tmp/WatermarkNN/data/cifar-10-python/cifar-10-python` |
| train | `/root/autodl-tmp/WatermarkNN/data/codeword_k3_s314159_train_v2` |
| query | `/root/autodl-tmp/WatermarkNN/data/codeword_k3_s314159_query_v2` |
| decoy | `/root/autodl-tmp/WatermarkNN/data/codeword_k3_s314159_decoy_v2` |
| manifest | `/root/autodl-tmp/WatermarkNN/data/codeword_k3_s314159_train_v2/codeword_manifest.json` |

M0 实际 SHA256 必须为 `d21b9e5a9d05d70249c68371399be14ebfa1e973d1541419378f5bd9e918fbfc`。WatermarkNN 与 FedIPR 在不同实例，本包不访问其他实例，不使用其他项目的数据或路径。

资源预检沿用短程版：核验源码字节哈希、M0 实际哈希与反序列化兼容性、CUDA、三份 manifest 的字节一致性、代码字与承诺一致性、每张已有图片的文件/像素 MD5、标签与位置顺序、汇总哈希、跨 split 重复和 CIFAR-10 训练/测试文件及数量。只读取已有图片，不生成图片、不修改清单。manifest 中历史绝对路径只作记录，显式 split 路径用于读取。CIFAR-10 根目录下须具有 torchvision 的 `cifar-10-batches-py` 布局；不自动改路径或下载修复。

## 上传、校验、解压和预检

用 FileZilla/SFTP 连接 **WatermarkNN 实例**，将以下两个本地交付文件上传至 `/root/autodl-tmp/WatermarkNN/`：

- `uniform_margin_k3_development_e120_20260917_v1.tar.gz`
- `uniform_margin_k3_development_e120_20260917_v1.tar.gz.sha256`

该 development v1 是新的包名，与短程 v1/v2 无重名。不要覆盖项目原源码，不要覆盖已上传的短程包。执行：

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN
sha256sum -c uniform_margin_k3_development_e120_20260917_v1.tar.gz.sha256

SRC=/root/autodl-tmp/WatermarkNN/src_uniform_margin_k3_development_e120_20260917_v1
test ! -e "$SRC"
mkdir "$SRC"
tar -xzf uniform_margin_k3_development_e120_20260917_v1.tar.gz -C "$SRC"
cd "$SRC"
sha256sum -c SHA256SUMS

# 使用已完成短程实验的 Python/CUDA 环境
python -B -c 'import sys,torch,torchvision,numpy,PIL; print(sys.executable); print(torch.__version__,torchvision.__version__,numpy.__version__,PIL.__version__); print("CUDA:",torch.cuda.is_available())'
bash run_autodl_uniform_margin_development.sh preflight
```

脚本支持 `RUN_PYTHON` 指定原短程环境解释器；默认 `python`。继续使用短程已验证环境，无需安装新第三方依赖；全部依赖仍为 torch、torchvision、numpy、Pillow，范围见 `requirements-uniform-margin.txt`，每阶段保存 `pip freeze`。无参数等同于 `preflight`，只检查资源，不训练或创建实验输出目录。

**路径已找到和短程已通过，不代表这份新包在服务器上已预检通过。必须实际运行上述命令，报错即停止。**

## 阶段一完整启动命令

上传、解压并通过预检后，在同一 Python/CUDA 环境中执行以下命令。这里以及后续命令均是供用户后续执行，本轮没有执行：

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/src_uniform_margin_k3_development_e120_20260917_v1
sha256sum -c SHA256SUMS
bash run_autodl_uniform_margin_development.sh 1
```

一次阶段调用依次做：保留全新阶段目录 → 完整资源预检 → 实际父模型与前阶段验收 → 120 轮训练 → checkpoint/ledger 技术验收 → 最终模型评估 → 原始预测重算与阶段验收。不自动启动下一阶段。

阶段一的实际训练调用如下，已完整嵌入脚本；不要在阶段脚本成功后再重复执行此段：

```bash
WORK_ROOT=/root/autodl-tmp/WatermarkNN
EXPERIMENT=codeword_k3_s314159_uniform_margin_development_e120_20260917_v1
RUN_NAME="${EXPERIMENT}_stage1"
RUN_DIR="$WORK_ROOT/runs/$EXPERIMENT/stage1"
CLEAN_ROOT="$WORK_ROOT/data/cifar-10-python/cifar-10-python"
python -B train_codeword.py \
  --base-checkpoint "$WORK_ROOT/checkpoint/model_nowm_smoke.t7" \
  --manifest "$WORK_ROOT/data/codeword_k3_s314159_train_v2/codeword_manifest.json" \
  --train-root "$WORK_ROOT/data/codeword_k3_s314159_train_v2" \
  --query-root "$WORK_ROOT/data/codeword_k3_s314159_query_v2" \
  --decoy-root "$WORK_ROOT/data/codeword_k3_s314159_decoy_v2" \
  --dataset cifar10 --train-db-path "$CLEAN_ROOT" --test-db-path "$CLEAN_ROOT" \
  --stage 1 --identity id_0 --stage-epochs 120 --seed 314159 \
  --lr 0.0001 --batch-size 100 --wm-budget 1000 --samples-per-position 200 \
  --replay-mode uniform --margin-weight 0.5 --margin 1.0 --device cuda \
  --save-dir "$RUN_DIR/checkpoint" --log-dir "$RUN_DIR/log" --results-dir "$RUN_DIR/ledger" \
  --runname "$RUN_NAME" --require-new-output-dirs
```

推荐执行上面的阶段脚本启动命令，因为它包含全部前后验收、日志与评估；裸训练命令仅展示准确参数，不替代技术验收流程。

## 阶段二、三命令与继承

stage1 成功生成 `stage1/stage_check.json` 后执行 stage2：

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/src_uniform_margin_k3_development_e120_20260917_v1
sha256sum -c SHA256SUMS
bash run_autodl_uniform_margin_development.sh 2
```

stage2 成功生成 `stage2/stage_check.json` 后执行 stage3：

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/src_uniform_margin_k3_development_e120_20260917_v1
sha256sum -c SHA256SUMS
bash run_autodl_uniform_margin_development.sh 3
```

| 阶段 | 原入口 stage / identity | 精确父模型路径（相对项目 runs） |
|---|---|---|
| stage2 | 2 / id_1 | `codeword_k3_s314159_uniform_margin_development_e120_20260917_v1/stage1/checkpoint/M_1_codeword_k3_s314159_uniform_margin_development_e120_20260917_v1_stage1.t7` |
| stage3 | 3 / id_2 | `codeword_k3_s314159_uniform_margin_development_e120_20260917_v1/stage2/checkpoint/M_2_codeword_k3_s314159_uniform_margin_development_e120_20260917_v1_stage2.t7` |

完整训练及评估参数见 `run_autodl_uniform_margin_development.sh`；只有 stage、identity、父模型和各阶段新目录随阶段改变，其他训练设置保持不变。

启动下一阶段前，验收工具重新计算前阶段模型文件实际 SHA256，递归核对前阶段 checkpoint、ledger、原始预测重算结果与已保存的 stage_check。它要求前阶段完整 120 轮、相同 seed/lr/batch/预算、相同间隔参数和相同源码包。原 `validate_stage_lineage` 仍检查立即前驱的 stage、identity、codeword、commitment、manifest 路径/哈希和激活前缀；不削弱历史校验。短程模型、跳过阶段、缺失验收、修改过的模型或不一致间隔参数都会停止。

## 输出、记录和验收边界

新实验根目录：

```text
/root/autodl-tmp/WatermarkNN/runs/codeword_k3_s314159_uniform_margin_development_e120_20260917_v1/
  stage1/
  stage2/
  stage3/
```

stage1 要求整个实验根目录不存在；stage2/3 要求本阶段目录不存在，即使空目录或失败运行残留也拒绝复用。不会删除或覆盖任何历史/短程目录。未设计自动续训；遇到技术失败保留现场，修复后使用新的实验版本和路径，不移除验收步骤或把失败结果伪装成成功。

每个 stageN 保存：

- `preflight.json`：实际资源与源码核验、Python/CUDA 版本。沿用短程资源核验工具，其中 scope 仅说明资源/运行检查范围；本开发实验性质另由 parent_audit 和 stage_check 明确记录。
- `parent_audit.json`：实际父模型路径/哈希、原始 M0 哈希、manifest 哈希、源码版本及开发实验限制。
- `environment.txt` 和各步骤 `*.console.log`：实际依赖版本、训练/评估输出。
- `checkpoint/M_N_<实验名>_stageN.t7`：该阶段最终模型、原入口配置与逐轮记录。
- `ledger/ledger_<实验名>_stageN.jsonl`、`log/log_<实验名>_stageN.txt`：120 轮实际预算、分身份/位置用量、clean/watermark CE、原始间隔损失均值/总和与 margin_weight=0.5。实际加权间隔贡献为原始间隔损失乘以 0.5。
- `training_check.json`：模型/ledger 的预算、有限损失、参数和溯源验收，成功后才评估。
- `evaluation/<实验名>_stageN_eval.json`：三个合法身份逐图片 top-1、M0/模型诱骗逐图片 top-1、位置预测/直方图、代码字、汉明距离、统一修正版身份判定、诱骗新统计、M0/当前普通准确率。
- `stage_check.json`：最终技术验收与易读指标汇总，后续阶段必需。包括全部三个身份的 `identity_metrics`、普通准确率及变化、诱骗统计、120000 次实际水印用量和逐轮间隔损失。

`identity_metrics` 明确区分：逐图片查询正确率 `query_image_correct/3200`、代码字位置正确率 `(16−汉明距离)/16`、`exact_recovery`（整段代码字完全相同）、`single_identity_accepted`（修正版统一判定）。所有阶段均记录全部三个身份，并用 `active` 区分当前前缀；不把未来未激活身份的拒绝当作训练失败。普通准确率是 0–100 百分数，变化为百分点；查询/代码字正确率是 0–1 比例。

预检、继承校验、训练、评估或技术验收任一步非零退出，`set -euo pipefail` 即停止本阶段后续动作；不能因已有模型文件就启动下一阶段。非有限损失、预算漂移、缺失预测、原始预测与判定不一致、源码或模型哈希变化是技术错误。

**低识别率本身不是程序错误。** 没有最低准确率、最高汉明距离、精确恢复成功数、诱骗通过率或 clean accuracy 保持率门槛。即使再次只有 5/16 位或完全无法恢复，只要原始预测、指标和技术记录自洽，也可通过技术验收进入后续开发阶段；这不等于方法有效。禁止据此改参数、选择中间模型、替换数据或提前停止挑选最好结果。

## 本地测试与局限

`TEST_RESULTS.txt` 保存隔离包内执行的测试输出；新增测试覆盖三阶段实际调度的 360 轮预算、间隔不一致/短程模型/错误父哈希拒绝、NaN/预算漂移/缺失轮次拒绝、5/16 低识别率通过技术验收、逐图片与代码字指标区别、原始预测/判定不一致拒绝及递归三阶段父哈希核验。测试只用人工构造的元数据和预测，不训练、不模型前向、不生成图片。模拟 checkpoint 字节不是模型，更不是服务器实测证据。

本地缺少 NumPy/PyTorch，已有一个依赖测试会明确跳过；CUDA、实际 checkpoint 加载和服务器资源预检未在本轮执行。包内保留来源盲的统一判定测试与既有预算/继承测试，全部文件哈希见 `SHA256SUMS` 和 `SOURCE_BUNDLE.json`，文件用途见 `FILE_LIST.txt`。
