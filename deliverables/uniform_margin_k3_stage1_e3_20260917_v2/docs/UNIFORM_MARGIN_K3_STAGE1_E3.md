# K=3 uniform＋输出间隔：阶段一三轮运行检查包 v2

v2 仅修正服务器路径与交付版本。WatermarkNN 与 FedIPR 位于不同 AutoDL 实例，不共享文件；本包仅使用 WatermarkNN 实例。v1 包及其校验文件保留，不覆盖。服务器预检尚未执行，路径已由用户找到并确认不等于数据、M0、CUDA 或环境验证通过。

本轮只准备源码、只读预检、测试与命令；未训练、未生成图片、未访问 AutoDL 实际资源。直接使用 `train_codeword.py` 的现有 uniform＋margin 分支，不包含也不调用 `run_controlled.py`，不依赖 FedIPR 源码。

2026-09-17 用户确认历史 uniform 的 stage2 继承 stage1 v2、stage3 继承 stage2，checkpoint / ledger / manifest 一致。只更新新增溯源说明，不改任何历史结果或清单。该文件一致性核验不替代黑盒输出的密码学绑定验证。

## 固定配置与解释范围

| 项目 | 本次固定值 |
|---|---|
| 注册表 / 激活范围 | K=3 / stage=1 / 仅 id_0 |
| 训练 | 3 轮；seed=314159；SGD lr=0.0001；batch=100 |
| 水印预算 | 每轮总计 1000 次呈现，3 轮实际应为 3000 次；每轮 10 个水印混合批次 |
| 数据 | 每身份每位置 200 张，16 位置，共 3200 张；每轮每位置使用 62 或 63 张 |
| 输出间隔 | margin_weight=0.5，margin=1.0；固定运行检查参数，未优化 |
| 损失 | 原 clean CE + watermark CE + 0.5 × max(0, 1.0 − (目标 logit − 最大非目标 logit)) 的样本均值 |
| BN | 沿用水印 forward 冻结 BN 统计的策略 |
| 评估 | 修正后的 codeword-output-decision-v2；membership-fpr=0.05；阈值仅由 M0 诱骗观测校准 |

“每轮 1000 次”指水印样本呈现次数，不是 1000 个优化器步骤。普通 CIFAR-10 完整训练集每轮 50000 张、500 个 batch，三轮共 150000 次普通样本呈现。第一阶段只有 id_0，uniform 的激活集合只有一个身份；没有旧身份可供检验抗遗忘。

这三轮仅检查运行、实际预算、损失与指标，不证明抗遗忘或完整方法有效。已有 query 数据已经用于诊断，不是未接触的最终测试集，也不用于选择间隔参数。区域隔离仍未实现，不称为完整方法。密码学绑定仍为 `unverified`，完整链误归因仍为未测试，而非零错误率。

## WatermarkNN 实例路径与清单兼容

| 资源 | 实际路径 |
|---|---|
| 工作根目录 | `/root/autodl-tmp/WatermarkNN/` |
| M0 | `/root/autodl-tmp/WatermarkNN/checkpoint/model_nowm_smoke.t7` |
| 训练集 | `/root/autodl-tmp/WatermarkNN/data/codeword_k3_s314159_train_v2/` |
| 查询集 | `/root/autodl-tmp/WatermarkNN/data/codeword_k3_s314159_query_v2/` |
| 诱骗集 | `/root/autodl-tmp/WatermarkNN/data/codeword_k3_s314159_decoy_v2/` |
| 主 manifest | `/root/autodl-tmp/WatermarkNN/data/codeword_k3_s314159_train_v2/codeword_manifest.json` |
| 普通 CIFAR-10 | `/root/autodl-tmp/WatermarkNN/data/cifar-10-python/cifar-10-python` |

M0 SHA256 必须为 `d21b9e5a9d05d70249c68371399be14ebfa1e973d1541419378f5bd9e918fbfc`。

源码兼容性已核对：读取数据时使用显式提供的 split 根目录加 manifest 的相对 `directory`，不使用 `datasets.*.root` 的历史绝对路径定位图片。预检明确记录 historical_root → effective_project_root 映射，不编辑 manifest。仅兼容迁移根目录，不改变身份、样本、标签、代码字或继承校验。stage1 仍要求实际 M0 哈希等于 manifest parent_hash；没有放宽 stage2/3 的旧路径校验。

服务器预检会读取三份 manifest 并要求字节哈希相同；检查完整 K=3 注册表、承诺与代码字的一致性；校验每张已有图片的文件 MD5、像素 MD5、标签和位置顺序、split 汇总哈希及跨 split 重复；要求每位置 200 张；检查 CIFAR-10 原文件 MD5 和 50000/10000 数量。像素哈希读取不生成图片。服务器资源尚未在本地核验，不能把源码兼容检查写成服务器预检已通过。

传入的 CIFAR-10 根目录固定为上表的双层 `cifar-10-python/cifar-10-python`。预检仍要求 torchvision 标准的 `cifar-10-batches-py/data_batch_1` 至 `data_batch_5`、`test_batch` 和元数据文件位于该根目录之下；若布局不符就报错，不自动改路径、搬文件或下载数据。

任一文件缺失、manifest 副本不同、哈希/顺序/数量不符即停止；不得修改历史清单、自动猜测替代文件或绕过预检。普通 CIFAR-10 只读取；预检显式 `download=False`，确认完整后才调用已有训练 loader。预检反序列化 M0 到 CPU 检查兼容性，不做模型 forward。

## 上传、解压、依赖与只读预检

使用 FileZilla/SFTP 连接 **WatermarkNN 实例**，将本地 `deliverables/` 下的 `uniform_margin_k3_stage1_e3_20260917_v2.tar.gz` 和 `uniform_margin_k3_stage1_e3_20260917_v2.tar.gz.sha256` 上传到 `/root/autodl-tmp/WatermarkNN/`。不要连接另一台 FedIPR 实例。包只含源码、测试、文档与文件哈希，不含数据、checkpoint、历史结果或图片。

在 WatermarkNN 实例已有、可读取原 M0 的 CUDA Python 环境中执行。推荐直接沿用已安装的兼容 torch/torchvision；外部依赖仅 torch、torchvision、numpy、Pillow，全部列在 `requirements-uniform-margin.txt`。这里的版本范围表示依赖要求，不表示本地验证过每个版本组合；实际版本在预检及运行日志中记录。

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN
sha256sum -c uniform_margin_k3_stage1_e3_20260917_v2.tar.gz.sha256
SRC=/root/autodl-tmp/WatermarkNN/src_uniform_margin_k3_stage1_e3_20260917_v2
test ! -e "$SRC"
mkdir "$SRC"
tar -xzf uniform_margin_k3_stage1_e3_20260917_v2.tar.gz -C "$SRC"
cd "$SRC"
sha256sum -c SHA256SUMS
python -B -c 'import sys, torch, torchvision, numpy, PIL; print(sys.version); print(torch.__version__, torchvision.__version__, numpy.__version__, PIL.__version__); print("CUDA:", torch.cuda.is_available())'
bash run_autodl_uniform_margin.sh preflight
```

如果现有环境缺少依赖，可在独立的新环境中安装；不修改 FedIPR 环境。已有满足依赖范围的 CUDA torch/torchvision 会通过 system-site-packages 复用：

```bash
cd /root/autodl-tmp/WatermarkNN/src_uniform_margin_k3_stage1_e3_20260917_v2
ENV_DIR=/root/autodl-tmp/WatermarkNN/env_uniform_margin_k3_stage1_e3_20260917_v2
test ! -e "$ENV_DIR"
python -m venv --system-site-packages "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install -r requirements-uniform-margin.txt
export RUN_PYTHON="$ENV_DIR/bin/python"
bash run_autodl_uniform_margin.sh preflight
```

不兼容的 torch/torchvision 或无 CUDA 会在预检中报错；不静默退回 CPU。当前包不附带第三方二进制 wheel。

## 后续由用户启动三轮训练与评估

以下命令本轮未执行。它会先再次完整预检，成功后调用 `train_codeword.py`，随后调用 `eval_codeword.py`，最后检查实际预算与指标记录：

```bash
cd /root/autodl-tmp/WatermarkNN/src_uniform_margin_k3_stage1_e3_20260917_v2
bash run_autodl_uniform_margin.sh run
```

完整显式训练/评估参数位于随包的 `run_autodl_uniform_margin.sh`，没有隐藏配置。默认不传参数等同于 preflight，不会训练。`set -euo pipefail` 保证预检、训练或评估失败时停止后续步骤；不能把失败运行的残留目录作为新运行复用。

新输出根目录固定为：

```text
/root/autodl-tmp/WatermarkNN/runs/codeword_k3_s314159_uniform_margin_stage1_e3_w05_m10_20260917_v2/
  preflight.json                 # 实际资源与源码哈希、旧/新路径映射、运行限制
  environment.txt                # pip freeze
  preflight.console.log
  train.console.log
  eval.console.log
  checkpoint/M_1_codeword_k3_s314159_uniform_margin_stage1_e3_w05_m10_20260917_v2.t7
  log/log_codeword_k3_s314159_uniform_margin_stage1_e3_w05_m10_20260917_v2.txt
  ledger/ledger_codeword_k3_s314159_uniform_margin_stage1_e3_w05_m10_20260917_v2.jsonl
  evaluation/codeword_k3_s314159_uniform_margin_stage1_e3_w05_m10_20260917_v2_eval.json
  run_check.json                 # 仅所有检查通过后生成
```

运行根目录已存在（即使为空）就拒绝启动；训练的 checkpoint/log/ledger 和评估目录也须不存在。本包的命令不输出到历史 artifacts/results 目录。需要重跑时另建版本与新目录，不删除或覆盖失败/历史运行。

checkpoint、ledger、训练日志记录基础 git 提交、实际源码 SHA256、源码包清单 SHA256、父模型/manifest 哈希、种子、间隔参数、每轮实际身份及位置预算、损失与总计 3000 次水印预算。基础 git 提交不代表工作树干净；本包包含此前未提交的统一评估修正，实际文件哈希才是精确源码标识。非有限总损失在 backward/optimizer.step 前报错，非有限轮级损失拒绝保存成功 checkpoint；JSON 不允许 NaN/Infinity。

评估保留 candidate/query、M0/decoy、candidate/decoy 的完整逐图片 top-1 预测、位置直方图与多数票恢复代码字，保留距离接受、唯一精确匹配、激活范围和新单身份诱骗错误接受统计。统计单元仍是代码字挑战，不把 3200 张图片当作 3200 个独立身份试验。评估 JSON 同时记录训练/评估源码、输入哈希、间隔参数与训练实际预算/损失。

## 测试与文件清单

`TEST_RESULTS.txt` 保存本轮实际测试输出和局限；`FILE_LIST.txt` 是文件用途清单；`SHA256SUMS` 及 `SOURCE_BUNDLE.json` 记录包内文件的字节哈希。源码包验证不需要训练或生成图片。

本地复核命令（只运行指定的逻辑/文本测试，不运行图片生成测试类）：

```bash
python -B -m unittest tests.test_codeword_decision tests.test_codeword_protocol.TestCodewordProtocol tests.test_codeword_training.TestCodewordTrainingContract tests.test_uniform_margin_delivery -v
bash -n run_autodl_uniform_margin.sh
```

本机 Python 缺少 NumPy/PyTorch，训练入口的一个依赖测试会明确跳过；没有执行 CUDA、真实数据预检、checkpoint 加载、模型前向或训练。包内只读预检是对 WatermarkNN 实例这些条件的必要实际检查，不能省略。
