# 阶段三 v2 缺失导入修复及保留 A 的恢复

交付版本 `stage3_paired_recovery_20260918_v1`。本轮不运行真实训练、不生成图片、不改旧包、旧源码、历史模型或结果。下面的训练命令由用户在前置检查成功后自行启动。

## 修复与兼容边界

`paired_epoch.py` 仅新增从既有 `train_codeword` 导入 `watermark_margin_loss`，函数体逐字不变；公式、参数、优化器、BN、调度和增强规则不变。构建器同时修正提取器，并使用 Python 符号表检查函数及嵌套推导式的全局依赖。未知全局符号阻止构建。没有再次实现间隔损失。

`tests/test_paired_epoch_runtime.py` 使用小型CPU网络及合成数值张量，两种权重各实际执行10次混合前向、backward、SGD更新及审计回调，逐项比较原函数与修复函数的损失统计、模型参数/BN缓冲及SGD状态。没有120轮实验，也没有生成/读取图片。缺torch/numpy/torchvision时明确跳过；服务器恢复门禁不接受跳过。

A的v2关闭间隔项路径不会调用新增导入的函数：原 `margin_enabled=False` 分支条件及函数体不变，新增导入只是绑定已导入模块里的函数，不执行损失或消耗RNG。静态差异证据与实际CPU更新等价测试共同支持复用A，不能仅凭AST宣布运行正确。

允许修改的既有文件恰为：`paired_epoch.py`（一个导入）、`paired_ablation_core.py`（只修复提取构建函数）、`paired_stage3_ablation.py`（显式源码兼容验收及恢复入口限制/报告）。`paired_recovery.py`为新增审计/复制/门禁工具。所有旧文件及新修复文件精确SHA256写入 `RECOVERY_CONTRACT.json`，完整源码差异在 `SOURCE_CHANGES.diff`。未列出的历史源码变动拒绝；修复文件也必须精确匹配交付哈希，不允许任意“同类修复”。

A保留原始v2版本、源码指纹、预检、初始状态、ledger和评估文件，复制时逐字节核验，不改写任何历史字段。B记录本修复包的完整源码指纹，仍使用v2固定实验配置。比较只允许已固定的A来源与修复B来源不同；初始模型、优化器、CPU/CUDA RNG、环境、配置和实际训练/评估输入摘要继续严格相等。报告明确 `cross_repair_version_pair=true`、`sources_byte_identical=false`，不伪装两支源码逐字节相同。

## 服务器目录

项目和上传位置均为 `/root/autodl-tmp/WatermarkNN/`。假定原v2源码与运行目录为：

```text
/root/autodl-tmp/WatermarkNN/src_stage3_paired_ablation_20260917_v2
/root/autodl-tmp/WatermarkNN/runs/stage3_paired_ablation_20260917_v2
```

实际不同则人工明确替换 `--old-source`、`--old-pair`，工具不搜索或按时间挑选。旧B失败目录完全不参与加载、复制或续训。旧v2源码、A和失败B全部保留。

## 1. 上传、校验、解压

Windows PowerShell，替换WatermarkNN实例的SSH信息：

```powershell
Set-Location D:\research\GitHubBaselines\WatermarkNN
$RecoveryHost = '替换为WatermarkNN实例SSH主机'
$RecoveryPort = '替换为SSH端口'
scp -P $RecoveryPort `
  .\deliverables\stage3_paired_recovery_20260918_v1.tar.gz `
  .\deliverables\stage3_paired_recovery_20260918_v1.tar.gz.sha256 `
  "root@${RecoveryHost}:/root/autodl-tmp/WatermarkNN/"
```

服务器Bash，使用原v2的Python环境；不要升级依赖：

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN
sha256sum -c stage3_paired_recovery_20260918_v1.tar.gz.sha256
mkdir /root/autodl-tmp/WatermarkNN/src_stage3_paired_recovery_20260918_v1
tar -xzf stage3_paired_recovery_20260918_v1.tar.gz \
  -C /root/autodl-tmp/WatermarkNN/src_stage3_paired_recovery_20260918_v1 --strip-components=1
cd /root/autodl-tmp/WatermarkNN/src_stage3_paired_recovery_20260918_v1
sha256sum -c SHA256SUMS
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

## 2. 先运行小型CPU真实更新测试（不启动实验训练）

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/src_stage3_paired_recovery_20260918_v1
python -B paired_recovery.py runtime-tests \
  --out /root/autodl-tmp/WatermarkNN/paired_recovery_20260918_v1_runtime_tests.json
```

必须两项实际运行成功、0跳过。失败或跳过返回非零并记录原因，不能进入恢复。该步骤只做明确授权的合成张量测试，不读取真实训练数据或模型。结果文件已存在时拒绝覆盖。

## 3. 只读核验 A（单独命令，不训练）

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/src_stage3_paired_recovery_20260918_v1
python -B paired_recovery.py verify-a \
  --old-source /root/autodl-tmp/WatermarkNN/src_stage3_paired_ablation_20260917_v2 \
  --old-pair /root/autodl-tmp/WatermarkNN/runs/stage3_paired_ablation_20260917_v2 \
  --out /root/autodl-tmp/WatermarkNN/paired_recovery_20260918_v1_A_audit.json
```

检查旧源码为固定v2包、预检成功标记、A训练/评估成功标记及其全部文件哈希、输入文件字节、A固定配置/父模型、初始模型摘要、空优化器状态、RNG与环境记录、120轮日志/预算、60,000次更新trace、每轮50,000普通索引完整排列、实际水印索引/标签/配额、实际呈现次数、评估输入trace和29,200次评估预算。未知额外A文件不忽略，停止人工审阅。

这是只读历史核验，报告写在旧目录之外。不会重新执行A模型或重建历史增强张量；输入tensor哈希以已有已验收记录为证据，后续B须在每次更新前实际匹配。A状态不完整、源版本不符、任一哈希/预算/记录异常都停止，不能自动重训A。到此才可确认A是否可复用，不能仅依据服务器曾进入B就宣称A成功。

## 4. 准备全新恢复目录（仍不启动 B）

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/src_stage3_paired_recovery_20260918_v1
python -B paired_recovery.py prepare \
  --old-source /root/autodl-tmp/WatermarkNN/src_stage3_paired_ablation_20260917_v2 \
  --old-pair /root/autodl-tmp/WatermarkNN/runs/stage3_paired_ablation_20260917_v2 \
  --runtime-receipt /root/autodl-tmp/WatermarkNN/paired_recovery_20260918_v1_runtime_tests.json \
  --out /root/autodl-tmp/WatermarkNN/runs/stage3_paired_recovery_20260918_v1
```

再次完整核验A和运行时测试门禁；逐字节复制A产物、原预检文件及清单到全新目录，并写 `recovery.json`。不复制失败B，不改旧元数据。需要容纳A checkpoint、trace及评估文件的额外空间。目录已存在即拒绝；复制中断不得把不完整目录当作成功，也不自动删除。

## 5. 用户确认前置步骤成功后，手动启动全新 B

```bash
set -euo pipefail
cd /root/autodl-tmp/WatermarkNN/src_stage3_paired_recovery_20260918_v1
python -B paired_recovery.py train-b \
  --out /root/autodl-tmp/WatermarkNN/runs/stage3_paired_recovery_20260918_v1
python -B paired_recovery.py evaluate-b \
  --out /root/autodl-tmp/WatermarkNN/runs/stage3_paired_recovery_20260918_v1
python -B paired_recovery.py compare \
  --out /root/autodl-tmp/WatermarkNN/runs/stage3_paired_recovery_20260918_v1
```

B从固定阶段二SHA256 `96550c7d3ee823d926ea907a9b82eb3c26f025b6d4c1ceca62f8dd5d5d13c905`重新加载，新建空状态SGD，执行原120轮配置。绝不从失败B部分模型或步骤恢复。先比较A/B初始模型、优化器、RNG和环境（只显式允许源码修复差异），每步在更新前核对A的实际输入摘要。恢复入口不提供all或训练A；失败不自动重跑。

原v2输入路径/manifest/模型校验、评估判定、train/query开发集说明及预算保持不变。成功的新B增加6,000,000普通呈现和120,000水印呈现；与复用A的有效配对预算为12,000,000和240,000。失败B的尝试仍保留在旧目录，不能声称整个历史只消耗上述预算；失败尝试不混入新配对结果。有效A/B评估前向合计58,400，恢复只新增B的29,200。

## 验证状态与产物

包内 `TEST_RESULTS.txt` 是实际本地测试记录；本地缺torch时CPU真实更新测试明确跳过，不声称已验证损失/更新运行时等价。服务器必须先运行第2步。`FILE_LIST.txt`、`RECOVERY_CONTRACT.json`、`SOURCE_CHANGES.diff`给出文件清单、精确兼容边界和差异。原包校验保持不变。

服务器A实际完成文件尚未在本地核验；本地没有服务器A/B运行产物，未执行服务器CPU测试、CUDA预检、A审计、新B训练或评估。若服务器审计不能严谨证明A完整可复用，流程停止并报告具体字段/文件阻碍，不安排重训。

最终比较输出在新目录 `comparison/`，保留原位置/身份/普通准确率评估及显式跨修复版本溯源。train池采用确定性评估预处理，query仍为已使用开发集；单次条件配对不宣称统计显著性、完整方法优越性或区域隔离效果。
