# AutoDL完整操作命令

以下命令交付供用户执行，本轮没有启动。上传目标统一为WatermarkNN实例 `/root/autodl-tmp/WatermarkNN/`。`<端口>`、`<WatermarkNN主机>` 替换为该实例SSH信息，不能换成FedIPR实例。

## 1. Windows上传（PowerShell）

```powershell
Set-Location D:\research\GitHubBaselines\WatermarkNN
scp -P <端口> .\deliverables\continual_codeword_20260918_v1.tar.gz .\deliverables\continual_codeword_20260918_v1.tar.gz.sha256 root@<WatermarkNN主机>:/root/autodl-tmp/WatermarkNN/
```

亦可用AutoDL文件上传将这两个文件放入相同目录。此包不包含任何图片、秘密key、模型或历史实验结果。

## 2. 服务器校验、解压、进入目录

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN
sha256sum -c continual_codeword_20260918_v1.tar.gz.sha256
test ! -e /root/autodl-tmp/WatermarkNN/continual_codeword_20260918_v1
tar -xzf continual_codeword_20260918_v1.tar.gz -C /root/autodl-tmp/WatermarkNN
cd /root/autodl-tmp/WatermarkNN/continual_codeword_20260918_v1
sha256sum -c SHA256SUMS
python -c 'import torch, torchvision, numpy, PIL; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())'
```

如缺依赖，先按该服务器已有CUDA环境安装匹配torch/torchvision及requirements中的NumPy/Pillow，再继续。不要把真实训练当作依赖测试。

## 3. CPU运行时测试与只读服务器预检

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/continual_codeword_20260918_v1
CHECK=/root/autodl-tmp/WatermarkNN/continual_codeword_checks_20260918_v1
test ! -e "$CHECK"
mkdir "$CHECK"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python run_continual.py test --output "$CHECK/runtime_tests.json" 2>&1 | tee "$CHECK/runtime_tests.log"
python run_continual.py preflight \
  --project /root/autodl-tmp/WatermarkNN --device cuda \
  --tests "$CHECK/runtime_tests.json" --output "$CHECK/preflight.json"
```

测试写临时合成张量checkpoint并自动清理，不接触M0/CIFAR或实验图片；preflight读M0并核对SHA256/结构、CIFAR官方文件、CUDA、环境及源码，无真实模型前向。路径歧义、依赖/测试/哈希失败即停止，不写成功标记。

## 4. 用户显式启动极短三阶段技术检查

**这一节才会在服务器优化技术patch、生成技术图片并训练极短技术模型；本轮未执行。**

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/continual_codeword_20260918_v1
CHECK=/root/autodl-tmp/WatermarkNN/continual_codeword_checks_20260918_v1
TECH=/root/autodl-tmp/WatermarkNN/runs/continual_codeword_technical_k3_20260918_v1
test ! -e "$TECH"
python run_continual.py init --run "$TECH" --config configs/technical.json \
  --project /root/autodl-tmp/WatermarkNN --device cuda \
  --tests "$CHECK/runtime_tests.json" --preflight "$CHECK/preflight.json"
bash run_chain.sh "$TECH"
python -c 'import json; p="/root/autodl-tmp/WatermarkNN/runs/continual_codeword_technical_k3_20260918_v1/complete.json"; r=json.load(open(p)); assert r["passed"] and r["chain_complete"]; print("Technical chain completed; effectiveness NOT validated")'
```

不要根据技术查询恢复率换参数。哈希/预算/非有限损失/加载错误须停止；保留失败目录。`all`重进已完成步骤只验证并跳过，遇到失败步骤目录不自动删除/重训。

## 5. 技术检查成功后，用户启动正式K=3（全新M0）

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/continual_codeword_20260918_v1
CHECK=/root/autodl-tmp/WatermarkNN/continual_codeword_checks_20260918_v1
TECH=/root/autodl-tmp/WatermarkNN/runs/continual_codeword_technical_k3_20260918_v1
K3=/root/autodl-tmp/WatermarkNN/runs/continual_codeword_full_k3_20260918_v1
test ! -e "$K3"
python run_continual.py init --run "$K3" --config configs/k3.json \
  --project /root/autodl-tmp/WatermarkNN --device cuda \
  --tests "$CHECK/runtime_tests.json" --preflight "$CHECK/preflight.json" --prerequisite "$TECH"
bash run_chain.sh "$K3"
```

## 6. 正式K=3完成后，独立K=5（仍从M0）

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/continual_codeword_20260918_v1
CHECK=/root/autodl-tmp/WatermarkNN/continual_codeword_checks_20260918_v1
K3=/root/autodl-tmp/WatermarkNN/runs/continual_codeword_full_k3_20260918_v1
K5=/root/autodl-tmp/WatermarkNN/runs/continual_codeword_full_k5_20260918_v1
test ! -e "$K5"
python run_continual.py init --run "$K5" --config configs/k5.json \
  --project /root/autodl-tmp/WatermarkNN --device cuda \
  --tests "$CHECK/runtime_tests.json" --preflight "$CHECK/preflight.json" --prerequisite "$K3"
bash run_chain.sh "$K5"
```

## 单阶段分步命令（替代all，不与all并发）

在新run已init之后，可用下列命令检查每一部分。`prepare`仅当前新身份触发/代理；`materialize`只物化其固定split并审计；train仅当前阶段。阶段二、三必须等立即前阶段evaluation完成。全部阶段完毕后`finish`封存根目录。

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/continual_codeword_20260918_v1
RUN=/root/autodl-tmp/WatermarkNN/runs/continual_codeword_full_k3_20260918_v1
python run_continual.py references --run "$RUN" --device cuda
python run_continual.py prepare --run "$RUN" --stage 1 --device cuda
python run_continual.py materialize --run "$RUN" --stage 1 --device cuda
python run_continual.py train --run "$RUN" --stage 1 --device cuda
python run_continual.py evaluate --run "$RUN" --stage 1 --device cuda
for STAGE in 2 3; do
  python run_continual.py prepare --run "$RUN" --stage "$STAGE" --device cuda
  python run_continual.py materialize --run "$RUN" --stage "$STAGE" --device cuda
  python run_continual.py train --run "$RUN" --stage "$STAGE" --device cuda
  python run_continual.py evaluate --run "$RUN" --stage "$STAGE" --device cuda
done
python run_continual.py finish --run "$RUN" --device cuda
```

预检、runtime、技术运行、正式K3、K5当前都不能因路径已知而宣称服务器验证通过。失败请保留原目录与日志；不运行清理命令，不自动重新初始化已完成阶段，不切换到历史uniform/margin模型。
