# Round 1 完整报告（Tier 1 → Tier 2 → Tier 3）

> **Round id**：`round1_minimal`（run 目录：`outputs/round1_minimal_run8/`）  
> **日期**：2026-12-08 23:56 冻结 → 2026-12-09 11:48 收口（+08:00）  
> **代码 HEAD**：Round 1 执行跨 `6569f76`（训练环境修复）→ `4cf097c`（评测恢复）；后续增强提交见第 8 节  
> **最终状态**：`round_closed` / **`rolled_back`**，stop reason `marginal_gain_below_floor`，Base checkpoint 保留  
> **总成本**：Tier 2 合成 0.303 GPU·h + SFT 0.126 GPU·h + 74k Dev 评测 2.43 GPU·h ≈ **2.86 GPU·h**

---

## 0. 结论摘要

| 项 | 结果 |
|---|---|
| 全链路 | Tier 1 诊断 → Hook 1 → Tier 2 造数/导出 → Hook 2 → SFT → 74k Dev 评测 → Hook 4 **全部跑通** |
| Tier 2 数据 | 36 条合成（12 音色 × 3）+ 54 条真实锚点（54 个不同说话人）= 90 行，真实占比 **60.0%** |
| 目标域 `urgent2024` | WER **7.3076% → 7.3189%**，即 **+0.0112 pp（略变差）** |
| 配对聚类 Bootstrap | 改善量 delta = **−0.000112**，95% CI **[−0.000897, +0.000607]**，跨 0 |
| 通用域 | 无回归（最大观测回归 = 0），多数微降 0.00–0.07 pp |
| Micro / Macro | 3.88% → 3.88%（−0.01 pp）/ 4.51% → 4.49%（−0.02 pp） |
| 判定 | `insufficient_effect` + `non_significant`；Base 保留，`consecutive_non_promotions = 1` |

**一句话**：这是一次成功的“最小闭环 + 负结果”验证。数据规模（90 行、6 个优化 step）、目标域匹配度和声学条件都不足以显著改善目标切片，但没有损害通用能力，且所有门禁、回滚与证据链均按设计生效。

---

## 1. 评测口径与基线

| 项 | 值 |
|---|---|
| 开发期 Dev | SURE 官方 **74,617 条过滤版 Dev**（`RSI-sure-tagger-base/runs/openasr_rsi_upstream_train_v1/data/dev.jsonl`） |
| Dev SHA-256 | `abc223cdad3a0a10f9853895b511e1d5c52c67f71272af43dcb91b0a07f27690` |
| Base 预测缓存 | `runs/qwen3_base_dev74617_8dcu_20261130/report/predictions.jsonl.gz`，SHA-256 `1913e4d2…d1415`（74,617 行） |
| 诊断单元 | 74,282（Earnings22 的 341 个 chunk 还原为 6 个父会话；其余一一对应） |
| 参考词数 | 1,648,771；Micro WER 3.8847% |
| 基线 Macro | 4.512%（SURE 9 域） |
| K=12 聚类 | `reference/dev_fit_k12_v2/dev_assignments.jsonl` |
| 全量 Test | 75,443 条 `audit_manifest.jsonl` 保持 sealed，本轮未使用 |

---

## 2. Tier 1：诊断输出

### 2.1 快照

- 快照文件：[diagnostic_snapshot.json](../../outputs/round1_minimal_run8/diagnostic_snapshot.json)
- Snapshot id：`f8f11f7bc7c133e6997ea82face8c247ae31c2e729ed5585d499f77a3b4f1417`
- 93 个切片、9 个域、含声学聚类（`has_acoustic_clusters: true`）
- 说话人来源：`metadata group proxy`（74,617 条）——**group/source 只是代理，不是验证过的 speaker**

### 2.2 Top 诊断切片

| slice_id | 数据集 | 样本 | WER | 主因 |
|---|---|---:|---:|---|
| urgent2024:unknown-unknown:7 | urgent2024 | 2 | 16.67% | lexical_or_domain_oov |
| **urgent2024:unknown-unknown:2** | urgent2024 | **169** | **14.00%** | **minimal_pair_or_numeric** |
| gigaspeech_cleaned:unknown-unknown:2 | gigaspeech | 682 | 13.43% | mixed_or_moderate |
| gigaspeech_cleaned:unknown-unknown:4 | gigaspeech | 532 | 13.12% | minimal_pair_or_numeric |
| ami_cleaned:unknown-unknown:2 | ami | 293 | 13.01% | minimal_pair_or_numeric |
| ami_cleaned:unknown-unknown:10 | ami | 26 | 12.14% | lexical_or_domain_oov |
| ami_cleaned:unknown-unknown:11 | ami | 61 | 11.39% | lexical_or_domain_oov |
| ami_cleaned:unknown-unknown:7 | ami | 9 | 10.61% | mixed_or_moderate |
| ami_cleaned:unknown-unknown:4 | ami | 2,171 | 10.42% | minimal_pair_or_numeric |
| ami_cleaned:unknown-unknown:0 | ami | 42 | 10.24% | lexical_or_domain_oov |

### 2.3 目标切片

`urgent2024:unknown-unknown:2`（acoustic cluster 2）：

- 169 条、3,078 参考词、431 词错误、WER **14.0026%**
- 关键错误模式：**功能词被删除**（hypothesis = `_eps`）

| 参考词 | 错误次数 | 涉及 speaker proxy |
|---|---:|---:|
| and | 13 | 12 |
| the | 12 | 11 |
| is | 11 | 7 |
| it | 10 | 6 |
| i | 6 | 5 |
| of | 5 | 5 |
| to | 5 | 5 |
| you | 5 | 5 |
| in | 4 | 3 |
| or | 4 | 4 |

### 2.4 假设与门禁

| 项 | 值 |
|---|---|
| Hypothesis id | `rule-18c52b47…c2596` |
| 主因 | `minimal_pair_or_numeric` |
| 竞争原因 | `single_speaker_outlier`、`acoustic_degradation` |
| 干预轴 | `edit_minimal_pair` |
| 目标样本 | 36 |
| 真实锚点占比 | ≥ 60% |
| 通用回归上限 | ≤ 1 pp |
| 预算 | ~1 GPU·h |
| Guardrail | **passed**，无违规 |

Tier 1 输出：
- [01_tier1_to_tier2.md](../../outputs/round1_minimal_run8/handoffs/round1_minimal/01_tier1_to_tier2.md)
- [01_tier1_to_tier2.json](../../outputs/round1_minimal_run8/handoffs/round1_minimal/01_tier1_to_tier2.json)

---

## 3. Hook 1：计划冻结

冻结计划：[round1_plan.json](../../outputs/round1_minimal_run8/round1_plan.json)

| 字段 | 值 |
|---|---|
| target_domain | `urgent2024` |
| target_slice_ids | `["urgent2024:unknown-unknown:2"]` |
| target_samples | 36 |
| min_real_anchor_share | 0.60 |
| min_slice_support | 50（过滤 2 条样本的 :7 切片） |
| seed | 42 |
| dots_checkpoint | `cwh/dots-tts/models/dots.tts-base` |
| 参考音色清单 | `outputs/round1_refs/refs.json`（12 个） |

计划哈希进入账本（`plan_frozen`），后续 Hook 2/3 都校验计划哈希。

---

## 4. Tier 2：数据生产

### 4.1 合成运行时

| 项 | 值 |
|---|---|
| TTS 模型 | dots.tts-base（bfloat16，48 kHz） |
| 推理 | **进程内单次加载** `DotsTtsRuntime`，不再每条重起 CLI |
| 约束 | `max_generate_length=220`、`num_steps=10`，参考音频 + 参考文本条件 |
| 样本间隔 | 12 音色轮换，每个音色 3 条 |
| 质量门 | clean 音频 + Whisper tiny.en 词准确率 ≥ 95%；失败自动换 seed 重试（TTS 阶段预算 3 次） |

### 4.2 参考音色（12 个，6 男 / 6 女）

| speaker | 口音 | 性别 | 时长 |
|---|---|---|---:|
| whApt-7kXIM | American | F | 7.17s |
| vYprUrW8qG0 | British | M | 4.89s |
| JLnuVLNhBpy | Australian | F | 6.69s |
| EHOolNBKItY | Indian | M | 4.89s |
| HsK1600PA1c | Canadian | F | 7.08s |
| B-0yS3O9xOy | European | M | 5.81s |
| F5NMnLN7nRk | Neutral/International | F | 4.79s |
| xbbAjVECoRU | American | M | 4.22s |
| HHC4IkHgO38 | British | F | 5.82s |
| udvOXTouM-E | Australian | M | 7.79s |
| A8qJcVdOhXk | Indian | F | 4.02s |
| ZB2eUJrkgio | Canadian | M | 7.64s |

来源：YodasSpeakerPool（4,174 条），按 `noise_level=0`、`dnsmos≥3`、`naturalness≥3`、4–8 s、性别/口音轮转筛选；转 24 kHz mono WAV（`scripts/prepare_tier2_refs.py`）。

### 4.3 提示词

9 个整句模板 × 业务词表，全部 **11–12 词**、无数字、无下划线、无 `_eps`，覆盖目标切片的 10 个功能词（and/the/is/it/i/of/to/you/in/or）。完整 36 条见附录 A。

### 4.3 提示词：从硬编码模板到 planner/editor 链（2026-12-10 升级）

Round 1 实际执行时（run8）用的是 9 个硬编码整句模板。此后 Tier 2 已改为证据驱动的链路（提交 `f69948c`、`3a906f7`）：

```
Tier 1 证据（目标切片/confusion pairs/错误类型/真实参考文本）
  → LLM Prompt Planner（DeepSeek Flash，复用 planner._call_chat_api）
  → 结构化候选 {text, target_phenomenon, covered_words, intent}
  → TextEditor/TextVerifier 规则校验
  → TTS/ASR 回环过滤（1×K100，3 音色，生产 ASR normalizer）
  → 冻结进 round1_plan.json（model/revision、prompt_hash、候选 sha256、音频 sha256、plan_sha256）
```

链路验证（`outputs/round1_minimal_run10`，仅 Hook 1，未执行 Hook 2）：

| 项 | 值 |
|---|---|
| 规划 | 48 候选 / 4 次 API 调用 / 48 返回 |
| 规则校验 | 48 通过 |
| 回环 | 36 通过 / 12 拒绝（词准确率或时长） |
| 冻结 | 36 条候选，`prompt_plan_sha256 = af8bf39614bd…`，账本 `plan_frozen` |

回环拒绝的典型原因是真实的 1 词错误（例如 "the store" → "into the store"）和 1.92 s 时长越界；改为生产 `normalize_for_asr_scoring` 后，`it's`/`you're` 等缩写不再被误判。

**run11：planner 链路的首轮完整执行（后续验证）**

| 项 | 结果 |
|---|---|
| Hook 1 | 复用 run10 pilot 冻结 36 条（`--reuse-prompt-pilot`） |
| Hook 2 | 35/36（deficit 1，用户接受 waiver）；53 条真实锚点/53 speaker；导出 88 行（35 合成 + 53 真实，60.23%） |
| 增强 | 首轮 RIR 误选 `pointsource_noises`（与噪声同 SHA）导致 18 条增强全灭；修复后选中 `RWCP_type4_rir_000l.wav`，17/18 增强样本提交成功 |
| SFT | 88 行、1 epoch、6 step，loss 10.47，checkpoint-6 |
| 74k Dev | 目标域 urgent2024 **7.3076% → 7.4140%（+0.1064 pp，显著变差，CI [−0.200, −0.023] pp）**；通用域无回归 |
| 判定 | `rolled_back` / `marginal_gain_below_floor`，Base 保留 |

结论：planner/多音色/增强链路已完整跑通，但 53 条 LibriSpeech 朗读锚点 + 35 条日常合成句把模型推离 `urgent2024`；下一轮应使用目标域真实锚点并提高目标域占比，而不是继续扩大同类合成。

### 4.4 合成与提交

| 指标 | 值 |
|---|---|
| planned / committed | 36 / **36** |
| 尝试次数 | 41（5 次质量重试） |
| 合成耗时 | 1169 s（1×K100，含 148 s 模型加载） |
| GPU 小时 | **0.3025** |
| 失败/隔离 | 0 |

### 4.5 导出

[train.jsonl](../../outputs/round1_minimal_run8/tier2/train.jsonl) · [train.export_receipt.json](../../outputs/round1_minimal_run8/tier2/train.export_receipt.json)

| 指标 | 值 |
|---|---|
| 总行数 | **90** |
| 真实 / 合成 | **54 / 36** |
| 真实占比 | **0.60**（`ratio_feasible: true`） |
| 唯一合成 parent | 36 |
| 最大重复使用 | 1 |
| 真实锚点说话人 | **54 个不同 LibriSpeech speaker**（每 speaker 1 条，cap=1） |
| 合成音频时长 | 2.24–4.32 s（平均 ~3.0 s） |
| 真实音频时长 | 4.6–16.0 s |
| split 校验 | `train`，`split_checked: true` |
| manifest SHA-256 | `ce5df11f…c0b3a` |

### 4.6 盲审包

- 目录：[blind_audit/](../../outputs/round1_minimal_run8/tier2/blind_audit/)
- 15 条盲听音频 + `blind_worksheet.jsonl` + `answer_key.json`
- 本轮**未做人工盲听评分**，`blind_audit_far = null`

### 4.7 声学增强

本轮 `augmentation_active = false`：运行环境 `.venv-k100` 缺 `audiomentations`，worker 静默回退 clean-only。  
**该问题已在 Round 1 收口后修复**（共享目录 `outputs/_shared_augment/py310`，并已在 Dots 镜像内验证 RIR + 20 dB MUSAN）。随后进一步将增强设为**必选项**（`4109124`）：plan 默认 `require_augmentation=true`，缺包/缺资产在合成前直接失败；仍保留 clean profile，因此允许一部分样本不增强。Round 2 默认启用，`--no-require-augmentation` 可显式关闭。

### 4.8 Hook 2 输出

[02_tier2_to_training.md](../../outputs/round1_minimal_run8/handoffs/round1_minimal/02_tier2_to_training.md)

| 项 | 值 |
|---|---|
| delivery_ok | **true** |
| requested / committed | 36 / 36 |
| deficit / surplus | 0 / 0 |
| review queue / infra failed | 0 / 0 |
| escalations | 无 |
| gpu_hours_synth | 0.3025 |
| receipt | 90 行 / 54 真实 / 36 合成 / 0.60 |

---

## 5. Tier 3：训练（Hook 3）

[03_training_to_eval.md](../../outputs/round1_minimal_run8/handoffs/round1_minimal/03_training_to_eval.md)

| 项 | 值 |
|---|---|
| 训练数据 | 90 行（`tier2/train.jsonl`） |
| Base | `Qwen3-ASR-1.7B`（`…/pretrained_models/Qwen3-ASR-1.7B`） |
| 卡数 | 4×K100 |
| batch / grad_acc | 1 / 4 |
| lr | 2e-6 |
| epochs | 1（**6 个优化 step**） |
| 保存策略 | epoch |
| train_loss | **8.42** |
| 输出 | `training/checkpoint-6` |
| 墙钟 / GPU 小时 | 113 s / **0.1256** |
| VC 作业 | `train-xowlddcq`（`<job-id>`） |
| Trainer digest | `2b0d4bf1…2b25db` |

训练完成标记同时写入 `training/TRAINING_COMPLETE.json` 与 `checkpoint-6/TRAINING_COMPLETE.json`。

---

## 6. Tier 3：评测（Hook 4）

### 6.1 运行方式

| 项 | 值 |
|---|---|
| Base | 走缓存快路径（SHA-256 校验零耗卡） |
| Candidate | 4×K100 VC 解码，**2,187 s（36.5 min）** |
| 预测行数 | **74,617**（rank0 18,655；rank1–3 各 18,654） |
| 分片 | `eval_work/eval-7578363df868474f/shards/pred.rank{0..3}.jsonl`（gzip，魔数识别） |
| 作业 | `eval-7578363df868474f`（`<job-id>`，exit 0） |
| 评测 GPU 小时 | 4 × 2,187 s ≈ **2.43**（未计入账本 `round_gpu_hours`） |

### 6.2 分域 WER

| 域 | 范围 | 样本（快照单元） | Base | Candidate | Δ(pp) |
|---|---|---:|---:|---:|---:|
| urgent2024 | **target** | 959 | 7.3076% | 7.3189% | **+0.0112** |
| ami_cleaned | general | 7,320 | 7.3918% | 7.3399% | −0.0518 |
| earnings22_cleaned_aa_chunked | general | 6 | 5.9951% | 5.9301% | −0.0650 |
| gigaspeech_cleaned | general | 18,386 | 6.7230% | 6.7189% | −0.0041 |
| librispeech_test_clean | general | 2,616 | 1.2324% | 1.2324% | 0 |
| librispeech_test_other | general | 2,928 | 2.8921% | 2.8693% | −0.0227 |
| monsoon_en_in | general | 2,101 | 3.4688% | 3.4565% | −0.0123 |
| spgispeech | general | 39,338 | 2.5774% | 2.5768% | −0.0006 |
| voxpopuli_cleaned_aa | general | 628 | 3.0201% | 2.9976% | −0.0225 |
| **Micro** | — | 74,282 | **3.88%** | **3.88%** | −0.01 |
| **Macro** | — | 9 域 | **4.51%** | **4.49%** | −0.02 |

> Micro/Macro 取 `sure_progress_table.md` 的两位小数；分域表为全精度。

> 注：`urgent2024` 在快照中是 959 个诊断单元（包含 12 个 acoustic cluster 切片）；目标切片 `:2` 只占其中 169 条、WER 14.00%。

### 6.3 晋升判定

[04_round_summary.md](../../outputs/round1_minimal_run8/handoffs/round1_minimal/04_round_summary.md)

| 项 | 值 |
|---|---|
| 判定 | **rolled_back** |
| Bootstrap delta（Base − Candidate） | **−0.000112**（负值 = 变差） |
| 95% CI | **[−0.000897, +0.000607]**（跨 0） |
| 最大通用域回归 | 0 |
| Reasons | `insufficient_effect`、`non_significant` |
| Should stop | true |
| Stop reason | `marginal_gain_below_floor` |
| 账本 GPU 小时 | 0.4281（合成 + 训练） |
| 人工复核 | 0 |
| 活跃 checkpoint | `Qwen3-ASR-1.7B_88cafe55`（Base 保留） |
| 连续未晋升 | 1 |

SURE 进度表：[sure_progress_table.md](../../outputs/round1_minimal_run8/sure_progress_table.md)

---

## 7. 结果解读与限制

1. **干预强度太小**：90 行、1 epoch、6 个优化 step，`train_loss=8.42` 仍较高；不足以改变 169 条切片的错误分布。
2. **目标域不匹配**：36 条合成是财报/业务短句，54 条真实锚点是 LibriSpeech 朗读；而 `urgent2024` 是另一类声学/领域数据。锚点虽然覆盖 54 个说话人，但领域仍是朗读。
3. **切片级 vs 域级**：最终晋升用 `urgent2024` 全域（959 单元）做配对 bootstrap，而不是 169 条的 `:2` 切片；切片级变化没有单独裁决，这是评估口径的一个可改进点。
4. **声学条件单一**：本轮所有合成音频都是 clean；`acoustic_degradation` 竞争原因完全未覆盖。
5. **盲审未评分**：15 条盲审包已生成，但未人工填写，`blind_audit_far = null`。
6. **音色覆盖有限**：12 个音色各 3 条，能证明多样性管线可用，但不足以代表目标域说话人分布。

---

## 8. 成本与产物清单

### 8.1 成本

| 阶段 | 卡数 | 墙钟 | GPU·h |
|---|---:|---:|---:|
| Tier 2 合成 | 1 | 1,169 s | 0.3025 |
| SFT | 4 | 113 s | 0.1256 |
| 74k Dev 评测 | 4 | 2,187 s | 2.43 |
| **合计** | — | — | **≈ 2.86** |

账本 `round_gpu_hours = 0.4281` 仅含合成 + 训练；评测另计。

### 8.2 关键产物

| 阶段 | 文件 |
|---|---|
| Tier 1 | `handoffs/round1_minimal/01_tier1_to_tier2.{md,json}`、`diagnostic_snapshot.json` |
| 计划 | `round1_plan.json`、`outputs/round1_refs/refs.json` + 12 个 WAV |
| Tier 2 | `tier2/train.jsonl`、`train.export_receipt.json`、`tier2_bundle.json`、`real_anchors.jsonl`、`blind_audit/` |
| Hook 2 | `handoffs/round1_minimal/02_tier2_to_training.{md,json}` |
| 训练 | `training/checkpoint-6/`、`TRAINING_COMPLETE.json`、`handoffs/.../03_training_to_eval.{md,json}` |
| 评测 | `eval_work/eval-7578363df868474f/shards/pred.rank*.jsonl`、`04_round_summary.{md,json}`、`sure_progress_table.md` |
| 账本 | `experiment_ledger.db`（round_closed / rolled_back） |

### 8.3 本轮代码提交

| 提交 | 内容 |
|---|---|
| `9556417` | 进程内热加载 dots.tts、verifier venv 符号链接修复、reference 文本条件、提示词清洗 |
| `a30a83e` | 导出真实占比 ceil/floor 修复（59.78% → 60%） |
| `7ba9c67` | 12 音色轮换 + 真实锚点按 speaker 分层 |
| `e83c8cf` | `--reuse-tier2` 会话中断恢复 |
| `6375b2c` / `93d20ba` / `6569f76` | 训练 PYTHONPATH、kaldialign、librosa shim、eval smoke set |
| `d8907d1` / `4cf097c` | 评测解释器修复、`--reuse-training` |
| `eddc789` | audiomentations 共享目录 + 噪声/RIR 选择（Round 2 可用） |
| `4109124` | 增强设为必选项（缺包/缺资产直接失败，clean 子集保留） |
| `f69948c` | Tier 2 提示词改为 Tier 1 证据 → LLM planner → 规则校验 → 回环 → 冻结 |
| `3a906f7` | 回环评分改用生产 ASR normalizer（缩写不再误判） |

---

## 9. Round 2 建议

1. **数据规模与目标域**：合成 200–500 条；提示词直接取自 `urgent2024` 真实错误片段（保留功能词删除模式）；锚点优先 urgent2024/GigaSpeech/AMI 等目标域，而非 LibriSpeech。
2. **训练强度**：3–5 epoch 或数百 step；可做 1e-6 / 2e-6 / 5e-6 小学习率扫描。
3. **声学增强**：已默认强制（`require_augmentation=true`）；建议扩展为多组 MUSAN 噪声 + RIR（不同 SNR/房间），覆盖 `acoustic_degradation`。
4. **评估口径**：增加“目标切片级”配对 bootstrap（169 条 `:2`），与域级指标并列报告。
5. **盲审**：对 15–30 条样本做人工转写/可懂度评分，计算 FAR，纳入晋升门禁。

---

## 附录 A：36 条合成提示词

| # | 文本 | 音色（轮换） |
|---:|---|---|
| 00 | The revenue is strong today and the outlook still looks steady now. | whApt-7kXIM |
| 01 | I think the margin is steady and we can share it soon. | vYprUrW8qG0 |
| 02 | We reviewed the guidance and it is clear for the team. | JLnuVLNhBpy |
| 03 | The outlook of the quarter is solid and we all know it. | EHOolNBKItY |
| 04 | You can see the quarter in the performance and the demand too. | HsK1600PA1c |
| 05 | It is the report or the team that we measure in August. | B-0yS3O9xOy |
| 06 | The growth is in the outlook and we track it again today. | F5NMnLN7nRk |
| 07 | I know the demand is positive and the performance is clear today. | xbbAjVECoRU |
| 08 | We plan to share the market and the team is stable now. | HHC4IkHgO38 |
| 09 | The forecast is mixed today and the outlook still looks stable now. | udvOXTouM-E |
| 10 | I think the performance is strong and we can check it soon. | A8qJcVdOhXk |
| 11 | We reviewed the business and it is steady for the team. | ZB2eUJrkgio |
| 12 | The customer of the outlook is clear and we all know it. | whApt-7kXIM |
| 13 | You can see the service in the performance and the margin too. | vYprUrW8qG0 |
| 14 | It is the product or the team that we review in May. | JLnuVLNhBpy |
| 15 | The price is in the outlook and we share it again today. | EHOolNBKItY |
| 16 | I know the cost is flat and the performance is mixed today. | HsK1600PA1c |
| 17 | We plan to check the team and the data is positive now. | B-0yS3O9xOy |
| 18 | The data is stable today and the outlook still looks weak now. | F5NMnLN7nRk |
| 19 | I think the pipeline is mixed and we can measure it soon. | xbbAjVECoRU |
| 20 | We reviewed the budget and it is strong for the team. | HHC4IkHgO38 |
| 21 | The revenue of the outlook is steady and we all know it. | udvOXTouM-E |
| 22 | You can see the margin in the performance and the cost too. | A8qJcVdOhXk |
| 23 | It is the guidance or the team that we discuss in August. | ZB2eUJrkgio |
| 24 | The outlook is in the quarter and we check it again today. | whApt-7kXIM |
| 25 | I know the quarter is weak and the performance is flat today. | vYprUrW8qG0 |
| 26 | We plan to measure the report and the team is flat now. | JLnuVLNhBpy |
| 27 | The growth is positive today and the outlook still looks clear now. | EHOolNBKItY |
| 28 | I think the demand is stable and we can review it soon. | HsK1600PA1c |
| 29 | We reviewed the market and it is mixed for the team. | B-0yS3O9xOy |
| 30 | The forecast of the outlook is strong and we all know it. | F5NMnLN7nRk |
| 31 | You can see the performance in the business and the business too. | xbbAjVECoRU |
| 32 | It is the business or the team that we confirm in May. | HHC4IkHgO38 |
| 33 | The customer is in the outlook and we measure it again today. | udvOXTouM-E |
| 34 | I know the service is good and the performance is solid today. | A8qJcVdOhXk |
| 35 | We plan to review the product and the team is weak now. | ZB2eUJrkgio |

## 附录 B：真实锚点

- 文件：[real_anchors.jsonl](../../outputs/round1_minimal_run8/tier2/real_anchors.jsonl)
- 54 条，54 个不同 LibriSpeech speaker（cap=1），全部为整文件 16 kHz WAV，时长 4.6–16.0 s
- 每个锚点均通过 split registry 的身份校验，未与 Test/Dev holdout 冲突
