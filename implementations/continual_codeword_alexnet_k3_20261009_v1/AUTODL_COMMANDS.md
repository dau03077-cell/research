# AutoDL完整步骤（本轮未在服务器执行）

仅使用WatermarkNN实例 `/root/autodl-tmp/WatermarkNN`。本包不需要服务器FedIPR文件，不操作其正在运行的K=5。以下第1–3步可先执行；第4–5步必须等待clean AlexNet M0审查通过。默认M0合同明确阻断，不能把失败当作通过。

## 1. 本地上传（PowerShell，替换实际SSH主机和端口）

```powershell
$AutoDLHost = 'YOUR_WATERMARKNN_AUTODL_HOST'
$AutoDLPort = 'YOUR_SSH_PORT'
$Delivery = 'D:\research\GitHubBaselines\WatermarkNN\deliverables'
$Bundle = 'continual_codeword_alexnet_k3_20261009_v1.tar.gz'
scp -P $AutoDLPort "$Delivery\$Bundle" "$Delivery\$Bundle.sha256" "root@${AutoDLHost}:/root/autodl-tmp/WatermarkNN/"
ssh -p $AutoDLPort "root@$AutoDLHost"
```

若同名上传文件已存在，先核对其SHA256；不要覆盖不同内容的文件。下述源码解压及所有输出使用独立目录，拒绝已有目录。失败目录保留，排查后另取明确的新目录，不能自动删除重跑。

## 2. 校验、解压、进入独立目录（服务器Bash）

```bash
set -euo pipefail
PROJECT=/root/autodl-tmp/WatermarkNN
BUNDLE=continual_codeword_alexnet_k3_20261009_v1
cd "$PROJECT"
sha256sum -c "$BUNDLE.tar.gz.sha256"
mkdir -p "$PROJECT/implementations"
SOURCE="$PROJECT/implementations/$BUNDLE"
test ! -e "$SOURCE"
tar -xzf "$PROJECT/$BUNDLE.tar.gz" -C "$PROJECT/implementations" --keep-old-files
cd "$SOURCE"
sha256sum -c SHA256SUMS
```

以上包含解压步骤；不要在WatermarkNN根目录直接运行同名旧入口。

## 3. 独立环境、CPU测试和只读预检

使用实例已有可用CUDA PyTorch创建独立venv，不升级/改动共享环境。依赖检查不安装软件。如缺依赖，在这个独立venv里按匹配的PyTorch/CUDA版本安装 `requirements.txt`；不要在FedIPR环境中安装或升级。

```bash
VENV="$PROJECT/.venv_continual_alexnet_k3_20261009_v1"
test ! -e "$VENV"
python -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
python -c 'import torch, torchvision, numpy, PIL; print("torch", torch.__version__, "torchvision", torchvision.__version__, "CUDA", torch.version.cuda, "available", torch.cuda.is_available())'
CHECKS="$PROJECT/diagnostics/continual_alexnet_k3_checks_20261009_v1"
mkdir -p "$PROJECT/diagnostics"
test ! -e "$CHECKS"
mkdir "$CHECKS"
python run_continual.py test --output "$CHECKS/runtime_tests.json" 2>&1 | tee "$CHECKS/runtime_tests.log"
python run_continual.py preflight \
  --project "$PROJECT" --device cuda \
  --tests "$CHECKS/runtime_tests.json" \
  --m0-contract "$SOURCE/M0_CONTRACT_BLOCKED.json" \
  --output "$CHECKS/preflight_blocked.json"
```

当前最后一条**预期以BLOCKED非零退出**，不写成功记录，不运行模型前向或训练。这不是服务器数据/CUDA预检已经通过：M0门禁失败后尚未继续核对CIFAR/CUDA。不要在这段后面无条件接训练命令。CPU测试仅临时合成张量更新，不生成实验PNG；已有本地测试记录不能代替服务器运行环境的测试。

当用户认可并取得clean M0后，在新终端重新进入本包并激活同一venv；实际合同必须已审查，不能改写包内blocked模板冒充通过：

```bash
set -euo pipefail
PROJECT=/root/autodl-tmp/WatermarkNN
SOURCE="$PROJECT/implementations/continual_codeword_alexnet_k3_20261009_v1"
CHECKS="$PROJECT/diagnostics/continual_alexnet_k3_checks_20261009_v1"
CONTRACT="$PROJECT/m0_provenance/alexnet_clean_reviewed.json"
cd "$SOURCE"
source "$PROJECT/.venv_continual_alexnet_k3_20261009_v1/bin/activate"
test -f "$CONTRACT"
python run_continual.py preflight \
  --project "$PROJECT" --device cuda \
  --tests "$CHECKS/runtime_tests.json" --m0-contract "$CONTRACT" \
  --output "$CHECKS/preflight_reviewed.json"
```

预检只读模型/证据/数据/源码，写全新预检结果，不前向；核验checkpoint固定SHA256、确切架构及参数、四类M0来源证据、归一化、CIFAR训练/测试文件校验、CUDA可用性、源码清单及匹配CPU测试。CIFAR路径为 `$PROJECT/data/cifar-10-python/cifar-10-python`（内部存在唯一标准CIFAR目录时按原检测器处理；多候选报错）。预检成功后仍未证明GPU运行时正确。

## 4. 用户执行极短GPU跨阶段技术检查（本轮不执行）

这一步将实际优化技术检查触发器、生成其独立图片并进行极短更新，**本轮只提供命令**。只有用户决定执行后才运行。三阶段各1轮、每轮1000普通+100水印、10次优化器更新；每身份2次触发更新、每次32张；每位置4张。它检查梯度/保存/继承/预算/评估，不用于选参数或宣称效果。

```bash
TECH="$PROJECT/runs/continual_codeword_alexnet_k3_technical_20261009_v1"
test ! -e "$TECH"
python run_continual.py init \
  --project "$PROJECT" --device cuda --config configs/technical.json \
  --tests "$CHECKS/runtime_tests.json" --preflight "$CHECKS/preflight_reviewed.json" \
  --run "$TECH"
python run_continual.py all --device cuda --run "$TECH"
test -f "$TECH/complete.json"
```

成功标记由程序核验所有阶段/冻结文件、训练预算、有限损失和eval状态后产生。程序启用确定性算法；不支持的CUDA算子报错，不能关闭检查强行通过。不保证跨硬件、驱动或PyTorch版本逐位重现。

## 5. 用户在技术检查通过后启动正式K=3（本轮不执行）

```bash
FULL="$PROJECT/runs/continual_codeword_alexnet_k3_full_20261009_v1"
test ! -e "$FULL"
python run_continual.py init \
  --project "$PROJECT" --device cuda --config configs/k3.json \
  --tests "$CHECKS/runtime_tests.json" --preflight "$CHECKS/preflight_reviewed.json" \
  --prerequisite "$TECH" --run "$FULL"
python run_continual.py all --device cuda --run "$FULL"
test -f "$FULL/complete.json"
```

init引用技术检查成功记录作为门禁，但**从合同绑定的clean M0重新加载**，新建run_id、身份密钥、代理、触发器和优化器，不继承技术检查模型。阶段二、三由all自动继承本正式运行的立即上一阶段最终checkpoint。

也可用下面命令代替最后的all，按阶段串行；两种方式择一，不是重复训练：

```bash
python run_continual.py references --run "$FULL" --device cuda
for STAGE in 1 2 3; do
  python run_continual.py prepare --run "$FULL" --stage "$STAGE" --device cuda
  python run_continual.py materialize --run "$FULL" --stage "$STAGE" --device cuda
  python run_continual.py train --run "$FULL" --stage "$STAGE" --device cuda
  python run_continual.py evaluate --run "$FULL" --stage "$STAGE" --device cuda
done
python run_continual.py finish --run "$FULL" --device cuda
```

已完成阶段仅核验、不会覆盖；存在无成功标记的失败目录则停止。不得删标记、补字段或更换M0继续原运行。任何源码/配置/环境/M0输入变化均需明确的新实验；不按识别率高低判定程序故障。无K=5命令。
