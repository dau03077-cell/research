# 本次下一步：已有CIFAR-10 clean AlexNet M0包

本文件是2026-10-14审查形成的操作索引和原指令副本，不是新训练版本。原包不变，M0固定120epoch。所有训练命令仅交付，不由本轮执行。

先在WatermarkNN实例运行以下只读状态检查。发现已有运行或合同时，先核验，不创建同名输出、不删除失败目录，也不自动另起训练：

```bash
PROJECT=/root/autodl-tmp/WatermarkNN
for ITEM in \
  "$PROJECT/m0_runs/clean_alexnet_m0_20261009_v1" \
  "$PROJECT/m0_runs/clean_alexnet_m0_20261009_v1_pending_contract.json" \
  "$PROJECT/m0_jobs/clean_alexnet_m0_20261009_v1"; do
  if [ -e "$ITEM" ]; then
    printf 'EXISTS: %s\n' "$ITEM"
    ls -ld "$ITEM"
  else
    printf 'NOT FOUND: %s\n' "$ITEM"
  fi
done
```

若已完成，按下方第6节只读核验并带回来源材料，不要重新训练。若未开始，从第1节顺序操作；源码目录或环境已存在时先核对包内SHA256，不能覆盖解压。CPU测试及preflight输出同样拒绝覆盖；已成功的原记录可核对使用，失败目录保留。当前未连接服务器，无法确认其进度。

以下复制自原M0包说明。路径仍是WatermarkNN实例；FedIPR对照仅为report.md中的待实施方案，不能在旧FedIPR入口上添加虚构的M0参数。

---

# AutoDL逐步命令

仅面向WatermarkNN实例 `/root/autodl-tmp/WatermarkNN`。本轮未执行以下服务器命令，尤其未启动训练。禁止在正在运行FedIPR K=5的共享环境中安装、升级、停止或重启任何东西。

## 1. 上传（本地PowerShell）

替换真实WatermarkNN实例SSH地址、端口；不要使用FedIPR实例地址。

```powershell
$AutoDLHost = 'YOUR_WATERMARKNN_AUTODL_HOST'
$AutoDLPort = 'YOUR_SSH_PORT'
$Delivery = 'D:\research\GitHubBaselines\WatermarkNN\deliverables'
$Bundle = 'clean_alexnet_m0_20261009_v1.tar.gz'
scp -P $AutoDLPort "$Delivery\$Bundle" "$Delivery\$Bundle.sha256" "root@${AutoDLHost}:/root/autodl-tmp/WatermarkNN/"
ssh -p $AutoDLPort "root@$AutoDLHost"
```

如服务器已有同名上传文件，先核对哈希，不覆盖不同文件。

## 2. 校验、解压、进入新目录（服务器Bash）

```bash
set -euo pipefail
PROJECT=/root/autodl-tmp/WatermarkNN
NAME=clean_alexnet_m0_20261009_v1
cd "$PROJECT"
sha256sum -c "$NAME.tar.gz.sha256"
mkdir -p "$PROJECT/implementations"
SOURCE="$PROJECT/implementations/$NAME"
test ! -e "$SOURCE"
tar -xzf "$PROJECT/$NAME.tar.gz" -C "$PROJECT/implementations" --keep-old-files
cd "$SOURCE"
sha256sum -c SHA256SUMS
```

## 3. 独立环境与CPU测试

以WatermarkNN已有CUDA PyTorch为基础创建独立venv，不改动已有Python环境。以下不安装、不升级任何包。若依赖缺失先停止；需安装时仅对新venv处理匹配的PyTorch/CUDA依赖，不能改动共享环境。

```bash
VENV="$PROJECT/.venv_clean_alexnet_m0_20261009_v1"
test ! -e "$VENV"
python -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
python -c 'import torch, torchvision, numpy, PIL; print("torch", torch.__version__, "torchvision", torchvision.__version__, "CUDA", torch.version.cuda)'
CHECKS="$PROJECT/diagnostics/clean_alexnet_m0_checks_20261009_v1"
mkdir -p "$PROJECT/diagnostics"
test ! -e "$CHECKS"
mkdir "$CHECKS"
python train_clean.py test --output "$CHECKS/runtime_tests.json" 2>&1 | tee "$CHECKS/runtime_tests.log"
```

测试只用合成CPU张量，实际经过AlexNet前向、CE、backward和SGD；还测试生产训练引擎的极小临时合成数据、严格重载、eval、预算及合同，不加载真实CIFAR训练，不写实验PNG。

## 4. 只读服务器预检

```bash
nvidia-smi
```

先检查GPU占用。若同实例设备上有正在运行的FedIPR任务或其他用户任务，**不要启动本训练，不杀进程、不更改其环境，等待设备空闲**。仅在确认专用空闲设备后设置本终端可见设备（下例0需按实际确认）：

```bash
export CUDA_VISIBLE_DEVICES=0
python train_clean.py preflight \
  --project "$PROJECT" --tests "$CHECKS/runtime_tests.json" \
  --output "$CHECKS/preflight.json"
```

预检不初始化模型、不运行模型前向或训练。校验源码/固定配置、同环境CPU测试、CUDA可用性、CIFAR的训练和测试标准MD5及SHA256。数据根目录固定为 `$PROJECT/data/cifar-10-python/cifar-10-python`，支持其唯一 `cifar-10-batches-py` 子目录；缺失或多个候选报错。预检未代替GPU运行验证，也不把已知路径当作数据检查通过。

本轮到此也只是提供命令。下面启动段仅供用户以后明确执行。

## 5. 后台启动固定120轮（本轮不执行）

```bash
RUN="$PROJECT/m0_runs/clean_alexnet_m0_20261009_v1"
JOB="$PROJECT/m0_jobs/clean_alexnet_m0_20261009_v1"
test ! -e "$RUN"
test ! -e "$JOB"
python background.py launch \
  --project "$PROJECT" --run "$RUN" \
  --preflight "$CHECKS/preflight.json" --job "$JOB"
```

启动器使用独立session，SSH断开不影响其运行；继承当前venv解释器及CUDA_VISIBLE_DEVICES。无需额外nohup，也不要再执行前台train导致重复尝试。没有resume或自动重试；失败目录保留，先查原因。

若选择前台方式，则用下面命令**代替**后台启动，而不是再运行一次：

```bash
python train_clean.py train --project "$PROJECT" --run "$RUN" --preflight "$CHECKS/preflight.json"
```

前台也记录全部结构化工件，但退出码由当前shell管理；需要后台日志及持久退出状态时使用推荐的background入口。

## 6. 查看状态、核验及待审查交付

新终端先重新定义路径并激活独立venv：

```bash
PROJECT=/root/autodl-tmp/WatermarkNN
SOURCE="$PROJECT/implementations/clean_alexnet_m0_20261009_v1"
RUN="$PROJECT/m0_runs/clean_alexnet_m0_20261009_v1"
JOB="$PROJECT/m0_jobs/clean_alexnet_m0_20261009_v1"
cd "$SOURCE"
source "$PROJECT/.venv_clean_alexnet_m0_20261009_v1/bin/activate"
tail -n 30 "$JOB/training.log"
python background.py status --job "$JOB"
```

`exit.json`不存在不表示成功；查看process.json中的PID及日志，不能直接重启。后台退出成功后再核验全部输出：

```bash
test -f "$JOB/exit.json"
python background.py status --job "$JOB"
python train_clean.py verify --run "$RUN"
sha256sum "$RUN/final_m0.pt" "$RUN/complete.json"
python -c 'import json,sys; from pathlib import Path; r=Path(sys.argv[1]); print(json.loads((r/"actual_budget.json").read_text())); print(json.loads((r/"evaluation/result.json").read_text()))' "$RUN"
CONTRACT="${RUN}_pending_contract.json"
test -f "$CONTRACT"
python -c 'import json,sys; c=json.load(open(sys.argv[1])); print("status:",c["status"],"owner_attests_unwatermarked:",c["owner_attests_unwatermarked"],"checkpoint_sha256:",c["checkpoint_sha256"])' "$CONTRACT"
```

预期预算为训练6,000,000、optimizer_steps=60,000、评估10,000、水印0；模型固定最后一轮，普通准确率低本身不等同于技术故障，不据其自动延长训练或调参。

完整保留/下载 `$RUN/`、`$JOB/`、`${RUN}_pending_contract.json`、`$CHECKS/` 以及源码包。待审查合同引用服务器绝对路径；本地下载后不改写原合同。人工审查来源后另建reviewed合同，**不要把原pending状态直接改写为通过**。本包不提供启动水印实验、K=5或修改FedIPR的命令。
