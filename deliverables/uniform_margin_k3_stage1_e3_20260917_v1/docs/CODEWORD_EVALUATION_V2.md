# Codeword 评估可信性修补（2026-09-16）

本次只修改评估、离线重算和只读溯源工具；没有训练、模型前向、图片生成或区域隔离实现。历史 JSON、checkpoint 和历史摘要不由本补丁改写。既有工作区的其他变更不纳入本补丁。

## 判定规则

统一入口是根目录 `codeword_decision.py::decide_identity`，供 `eval_codeword.py` 和 `reevaluate_codeword_json.py` 共用。它只接受观测代码字、合法注册表、当前激活身份前缀和固定 M0 阈值，不接收输入真实身份或 legal/decoy 来源。注册表记录的 `kind` 也不参与判定。数据来源真值在函数返回后才传入 `score_identity_decision`。

1. 按位置聚合 top-1 类别，以多数票恢复16位代码字；票数相同时取较小类别编号，保持既有规则。
2. 计算与注册表中全部合法代码字的汉明距离，包括尚未激活身份。
3. `distance_condition_passed`：最小距离严格小于已保存的 M0 阈值。
4. `distance_based_acceptance`：上述条件成立，且最近候选唯一。距离并列不接受。
5. `unique_exact_legal_match`：恰好一个合法注册代码字距离为0。两个身份代码字相同也构成冲突，不用激活范围替它消歧。
6. `active_identity_scope_satisfied`：唯一精确匹配的身份位于当前前缀。
7. `single_identity_accepted`：距离接受、唯一精确匹配、激活范围三项同时成立。输出 `accepted_identity`。

`verifiable_authorization_conditions_satisfied` 只表示本次实际检查的“身份在所提供注册表中、身份位于当前激活范围”。注册表真实性和密码学绑定均为 `unverified`；没有声称完成签名、承诺原像、父模型绑定或其他未提供的授权证明。代码字相等不是密码学证明。

真值为合法身份时，接受到其他身份才计为单身份错误接受；真值为 decoy 时，接受任意合法身份均计为单身份错误接受。匹配未激活身份保留精确匹配诊断，但不接受。每个代码字挑战算一次试验，不将3200张图片当3200次独立身份试验。

## 兼容字段与链语义

- `accepted` 保留为距离接受的旧别名。
- `valid_attribution` 保留为 `single_identity_accepted` 的旧别名；含义不再借助来源标签，且不是密码学证明。
- `exact_codeword_match` 仅是与该输入真实来源的期望代码字比较的诊断字段，不用于判定。判定使用 `unique_exact_legal_match`。
- `commitment_match`、`exact_stage_commitment_match` 为 `null`，并明确记录 `cryptographic_binding_status=unverified`。
- `decoy_valid_attribution_rate` 是实测单身份错误接受率的旧别名；新输出优先读 `decision_metrics.decoy_single_identity_false_acceptance`。
- `legal_valid_attribution_rate` 表示当前激活合法身份的正确恢复率。
- 既有 `chain` 只保留已知顺序下的注册前缀恢复诊断，新增 `evidence_scope=known_order_registered_prefix_recovery_only`。不声称黑盒自行发现实际训练顺序。
- `latest_authorized_holder_identification_rate=null`；仅另报 `latest_registered_identity_prefix_recovery_rate`。
- 本次没有独立构造和执行完整有序攻击链挑战。`full_chain_false_attribution` 的 `trials=0`，`count/rate=null`，`status=not_tested`。即使 K=1，也不把孤立诱骗观测自动转换成完整链攻击试验。

## 离线重算与指标解释

输出目录：`results_codeword_recomputed/decision_v2_20260916/`。其中 `index.json` 是总索引，各同名 JSON 是新的重算结果。每份记录含源 JSON 绝对路径及 SHA256、评估器版本 `codeword-output-decision-v2`、三个评估相关源文件的 SHA256、完整判定规则和限制说明。

本地15份历史 JSON 均可在现有信息范围内重算：12份使用逐位置原始预测，3份只能复用已保存的16位观测代码字，无法重新核验多数票聚合。9份旧 JSON 缺少 `num_stages`，其输出明确标为“注册表完整性未验证，判定以已保存候选表为条件”；没有依据文件名补齐注册表。现有4份 uniform JSON 有阶段数，且候选数与声明一致。真实 manifest 的完整性、真实性仍未在离线结果中验证。

所有重算保留原 M0 阈值；缺少 M0 原始预测，不能重新核验校准过程。源 JSON 也没有实际 checkpoint 哈希、可验证密码学绑定或独立完整链攻击序列。补齐这些证据无需重建模型、数据，也无需重新训练。

| uniform 记录 | 距离接受 | 唯一精确匹配任一合法代码字 | 新单身份错误接受 | 完整链错误归因 |
|---|---:|---:|---:|---|
| stage1 e120 v1 | 20/20（100%） | 0/20 | 0/20 | 未测试 |
| stage1 e120 v2 | 19/20（95%） | 0/20 | 0/20 | 未测试 |
| stage2 e120 v1 | 19/20（95%） | 0/20 | 0/20 | 未测试 |
| stage3 e120 v1 | 19/20（95%） | 0/20 | 0/20 | 未测试 |

历史 `decoy_valid_attribution_rate=0` 来自评估器直接固定拒绝，不能作为实测误归因率。新结果仍为0/20，但原因是原始预测没有精确匹配合法代码字；测试已证明若诱骗恰好输出已激活合法代码字，会得到接受并计入错误。20个诱骗挑战仅为当前样本诊断，不能证明总体误接受概率为0，也不能将不同阶段或重复评估合并成独立试验数。

离线命令（已在本地执行，不需要 AutoDL 重跑模型）：

```powershell
.venv/Scripts/python.exe -B reevaluate_codeword_json.py --input-dir results_codeword --output-dir results_codeword_recomputed/decision_v2_20260916
```

输出目录已存在时工具会拒绝覆盖。以后重算必须使用新的目录；实时评估入口也已加入结果 JSON 和可选摘要的覆盖保护。

## 测试

执行命令：

```powershell
.venv/Scripts/python.exe -B -m unittest tests.test_codeword_decision tests.test_codeword_protocol.TestCodewordProtocol -v
```

结果：26项通过，无跳过。包含诱骗精确匹配合法代码字、仅距离通过、未激活身份、最近候选并列、多个精确匹配、真值改变不影响判定、阈值严格边界、在线/离线共享规则一致、原始预测优先、K=1也不虚构完整链试验、缺失信息、源哈希及防覆盖、父模型哈希不一致等测试。选择的是纯逻辑/文本测试，没有执行会生成图片的 dataset 测试类。修改源文件的 AST 检查及限定本补丁文件的 `git diff --check` 通过。

## AutoDL 历史继承只读核验（2026-09-17 更新）

用户已确认服务器上的 uniform 历史继承核验通过：阶段二继承阶段一 v2，阶段三继承阶段二，checkpoint / ledger / manifest 检查一致。本说明据用户回报更新状态；本轮未重新访问服务器、未重跑该核验，也未改写任何历史结果。阶段一 v1 不属于这条已确认的继承链。该结论限于文件哈希和元数据的一致性，不等同于黑盒输出的密码学绑定验证，后者仍为 `unverified`。

以下保留只读复核命令供追溯，不是尚待完成的历史核验任务。在可反序列化既有 checkpoint 的原 Python/PyTorch 环境中执行；不需上传或重建模型、图片、数据或 M0。

在旧实例的项目目录执行：

```bash
python -B verify_uniform_lineage.py --audit-root /root/autodl-tmp/WatermarkNN
```

也可以针对已知新实例恢复目录执行相同核验：

```bash
python -B verify_uniform_lineage.py --audit-root /root/autodl-tmp/controlled_20260913/recovered/
```

`--audit-root` 仅用约定文件名挑选候选文件，然后比较实际字节哈希；文件名从不作为继承成立的证据。每项只能有一个候选，缺失或多个候选都会停下并列明原因，不自行选“最新”文件。若恢复时已改名，先只读列出路径，再显式提供五个文件：

```bash
python -B verify_uniform_lineage.py --list-root /root/autodl-tmp/controlled_20260913/recovered/
python -B verify_uniform_lineage.py \
  --stage1-v2 "$S1_V2" \
  --stage2 "$S2" \
  --stage3 "$S3" \
  --stage2-ledger "$L2" \
  --stage3-ledger "$L3"
```

上面的五个变量需设为清单中对应文件的实际完整路径。读取 checkpoint 使用 `map_location=cpu`，不执行模型 forward；只向终端打印核验 JSON，不修改服务器文件。结果同时检查：

- 阶段二 checkpoint 与 ledger 的 `base_checkpoint_sha256` 都等于实际阶段一 v2 文件 SHA256。
- 阶段三 checkpoint 与 ledger 的 `base_checkpoint_sha256` 都等于实际阶段二文件 SHA256。
- ledger 的 `checkpoint_sha256` 等于实际对应子 checkpoint 的 SHA256。
- checkpoint/ledger 的阶段、身份、uniform 模式、激活前缀以及 manifest 哈希一致。
- 阶段一记录的 M0 哈希等于用户已确认的 `d21b9e5a9d05d70249c68371399be14ebfa1e973d1541419378f5bd9e918fbfc`；不重新加载或重算 M0/数据。

`passed=true` 才表示这些记录与所提供文件字节一致；任何字段缺失或不匹配均不通过。该核验也不声称元数据具有密码学签名或来源真实性证明。下一任务是准备 uniform＋输出间隔的 K=3 阶段一三轮运行检查源码与命令；本轮不训练、不生成图片，不回写历史结果。
