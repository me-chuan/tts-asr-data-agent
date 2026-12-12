# TTS-ASR Data Agent 架构蓝图（V3 定稿版）

**版本**：V3.1（Architecture Freeze — External Bindings Resolved）  
**日期**：2026-12-06  
**目标任务**：面向 **OpenASR 英文评测集（当前 `RSI-sure-tagger-base` 9 域口径）**，以 **Qwen3-ASR-1.7B** 为目标模型，在固定算力与人工抽检预算下，闭环生产高信噪比、可溯源、防泄漏的定向合成语音训练数据。

---

## 0. 文档定位与前代文档关系

本文作为项目架构升级与后续工程落地的**唯一权威架构规范（Source of Truth）**，整合并收口以下历史文档的演进脉络：

| 既有文档 | 历史角色 | 在 V3 架构中的处置 |
|---|---|---|
| [DESIGN.md](../archive/DESIGN.md) | 初版总设（受控 Workflow、反自由 ReAct、权威标签） | 核心设计原则保留并升级为 V3 不可变约束 |
| [TTS_ASR_Agent_Design_v2.md](../archive/TTS_ASR_Agent_Design_v2.md) | V2 愿景（真实 ASR 错误驱动、两层架构、A/B/C/D 消融） | 升级为 V3 三层控制架构；细化原欠规格的实验控制器与验收门控 |
| [ARCHITECTURE.md](../archive/ARCHITECTURE.md) | 现网原型实现说明（单次造句 + 串行流水线） | 视作 V3 落地前的 **Baseline 实现记录**，随 Phase 0–3 改造同步更新 |
| [GENERATION_ROADMAP.md](../archive/GENERATION_ROADMAP.md) | 财报 60 条试产复盘与工程补课清单 | 全部问题收编为 V3 的 Tier 2 批次交付控制器与 Phase 1–2 验收门 |
| [../X-EDIT/ARCHITECTURE.md](../../../X-EDIT/ARCHITECTURE.md) | 兄弟项目：单条语音交互式编辑 Agent | 明确协同边界：仅将 `dots.tts.edit` / X-EDIT 作为干声后可选算子，不将单样本多轮工具编排引入批量主循环 |
| [TTS_ASR_Synthetic_Data_Strategy.md](TTS_ASR_Synthetic_Data_Strategy.md) | Step 2 合成数据配方调研与策略手册 | 填充本文第 6 节预留的五大策略插槽，给出面向 Qwen3-ASR-1.7B 与 OpenASR 的数据配方初值与首轮实验矩阵 |

> **外部绑定状态**：第 5 节已基于对 `~/RSI-sure-tagger-base`（`pipeline/` 与 `docs/`）的只读代码核查完成全面回填；所有具体路径、脚本入口、JSONL 字段、防泄漏红线与适配器缺口均已落实，仅个别上游外部仓库源码（如 `sure-tagger` 与 `hf_open_asr` vendor 内部逐行表）标注了待一次性比对的验证点。

---

## 1. 核心架构原则（不可妥协的系统不变量）

1. **智能放在低频高杠杆层，确定性锁死在生产与提交层**  
   LLM/Agent 的工具调用、归因推理与假设提出仅发生在**轮次级宏观决策（Tier 1）**与**异常触发式故障分诊（Tier 2 Escalation）**；单样本资产绑定、预算批准、防泄漏校验、状态转移与 Manifest 发布一律由确定性代码执行。
2. **区分“提议权”“交付权”与“晋级权”**  
   - Agent 拥有**提议权**（假设、目标现象、候选文本与配额调整建议）；  
   - 批次交付控制器拥有**交付权**（冻结计划后保质保量交付或诚实暴露缺口）；  
   - 实验控制器拥有**晋级权**（仅依据独立真实验证集收益与回退红线决定模型 checkpoint 晋级或回滚）。
3. **权威训练标签与验收 ASR 彻底解耦**  
   `training_transcript` 源自 `TargetPhenomenonSpec` 与文本校验器，独立验收 ASR 永远只产生**证据与路由信号**，绝不允许自动改写训练标签，更严禁单靠弱 ASR 100% 匹配决定困难样本生死。
4. **增强只继承“意图与血缘”，不自动继承“人耳可恢复性”**  
   通过干声保真门控的音频在加混响/噪声/局部事件/信道失真后，仍可能遮蔽关键音节或破坏语义。增强门控必须校验**最终解码后波形**与**关键片段局部遮蔽**，并通过盲听抽审量化假接受率与假拒绝率。
5. **三类标识严格正交，杜绝隐性污染**  
   任何存储、调度与统计模块必须明确区分：**产物内容哈希（Content Identity）**、**逻辑配额键（Delivery Quota Identity）**与**源族划分键（Split & Leakage Identity）**。
6. **生产路径绝对零 Mock**  
   测试用 Mock TTS/ASR 与生产提交边界彻底隔离；ASR 后端协议不允许接收参考标签参数，任何无真实推理摘要的记录在提交层硬拒。

---

## 2. 三层控制架构总览

为解决 V2“两层架构”中“批次交付缺口控制”与“多轮实验效果决策”混杂的问题，V3 确立**三层解耦控制体系**：

```mermaid
flowchart TD
    subgraph T1["Tier 1: 宏观诊断与实验控制 Agent（轮次级）"]
        DIAG["只读诊断工具集\n切片 WER / 混淆对 / 真实池库存"] --> REASON["Hypothesis Reasoner\n根因归因：声学 vs 词汇 vs 发音 vs ITN vs 标噪"]
        LEDGER[("Experiment Ledger\n跨轮记忆：假设/配方/收益/成本/回退")] <--> REASON
        REASON --> RPLAN["Bounded Round Planner\n产出单一可证伪假设与 BatchPlan 草案"]
        RPLAN --> GUARD["Deterministic Policy Guardrail\n预算/反泄漏/覆盖硬约束 -> 冻结 BatchPlan"]
    end

    subgraph T2["Tier 2: 中观批次交付与异常升级控制器（批次级）"]
        GUARD --> SAMPLER["平衡部分交叉采样器\nSpeaker x Condition x Noise/Channel x Phenomenon"]
        SAMPLER --> LEDGER_DB[("事务型交付账本 SQLite/PG\nplanned / attempted / uniquely_committed")]
        LEDGER_DB -->|"按单元格缺口定向补样\n严禁易样本静默替代"| SAMPLER
        LEDGER_DB -->|"良率塌陷/系统性分歧触发熔断"| TRIAGE["Exception Triage Agent\n只读诊断异常 -> 产出 Evidence Memo"]
        TRIAGE -.->|"上游升级建议"| RPLAN
    end

    subgraph T3["Tier 3: 微观生产 Worker 与非对称双阶段验收（样本级）"]
        SAMPLER --> TTS_W["常驻 GPU TTS Worker\n+ 说话人条件缓存"]
        TTS_W --> CLEAN_G["Axis 1: 干声保真门控\n信号 + 强/异构 ASR + 关键片段对齐\n失败允许有界换 seed 重试"]
        CLEAN_G -->|"可选 Clean 分支"| EDIT_OP["dots.tts.edit / X-EDIT 算子\n输出视为新干声父节点"]
        EDIT_OP -->|"强制重走保真门控"| CLEAN_G
        CLEAN_G -->|"已验证干声落盘复用"| AUG_W["确定性增强引擎\nRIR / 连续噪声 / 局部事件 / 信道"]
        AUG_W --> AUG_G["Axis 2: 增强三路分流门控\n解码后波形 + 关键片段局部遮蔽检查"]
        AUG_G -->|"Routine Pass"| LEDGER_DB
        AUG_G -->|"Suspect / 分层盲审"| ADJ["盲听与独立仲裁服务\n回写 accepted_hard / regen / quarantine"]
        ADJ --> LEDGER_DB
    end

    LEDGER_DB -->|"仅从已提交表导出不可变 Manifest"| EXT_TRAIN["外部训练执行\nQwen3-ASR-1.7B SFT"]
    EXT_TRAIN --> EXT_EVAL["外部评测执行\nOpenASR Dev / Diagnostic"]
    EXT_EVAL -->|"晋级 / 回滚 / 停机判定"| LEDGER
    EXT_EVAL -->|"下一轮真实错例快照"| DIAG
```

### 2.1 三层职责与频率对照

| 层级 | 核心回答的问题 | 运行频率 | LLM 参与方式 | 核心持久化产物 |
|---|---|---|---|---|
| **Tier 1：实验与诊断 Agent** | 哪类真实错误值得投预算？用什么干预假设？上轮训练该晋级、回滚还是停机？ | 每轮训练 1 次（小时/天级） | 工具调用 + 归因推理 + 结构化草案（受确定性 Guardrail 强约束） | `RoundRecord`、`HypothesisSpec`、`ExperimentLedger`、`FrozenBatchPlan` |
| **Tier 2：批次交付控制器** | 冻结计划中的每个单元格与目标现象是否保质交够？异常缺口如何路由与熔断？ | 批内持续调度（秒/分级） | **默认零 LLM**；仅在良率塌陷/系统性验收分歧时唤醒只读 Triage Agent | 事务型交付账本（SQLite/PG）、`DeliveryReport`、`EscalationMemo` |
| **Tier 3：生产与验收流水线** | 如何高吞吐、可复现地合成、可选编辑、增强并无偏验证每一条样本？ | 逐样本/微批并发（毫秒/秒级） | **零 LLM**（仅在 Plan 阶段由受限文本生成提供候选句） | 不可变音频产物、阶段缓存、验证证据、`ManifestSnapshot` |

### 2.2 与 X-EDIT 架构的边界约定

| 维度 | X-EDIT | TTS-ASR Data Agent（V3） | 协同集成规则 |
|---|---|---|---|
| 任务粒度 | 单条录音、开放自然语言编辑指令 | 数千至数万条面向 ASR 训练的受控语料 | 不把 X-EDIT 的单样本多轮 `Reasoner → Planner(DAG) → Revision` 引入 Tier 3 主循环 |
| 冻结对象 | 单请求的工具执行图（`AudioEditPlan`） | 整批分布与逐条 `SampleSpec`（`FrozenBatchPlan`） | 仅在 Tier 1 轮次规划与 Tier 2 异常分诊中借鉴 X-EDIT 的 **Evidence Memo + 有界修订** 范式 |
| 编辑算子集成 | `dots_tts_edit` / `edit_data_pipeline` | 挂载于 `clean_verified` 之后的可选分支 | 优先直接适配受控的 `dots.tts.edit` 算子（内容保持型调停顿/语速/情绪，或内容改变型构造最小对如 `fifteen ↔ fifty`）；**编辑产物必须作为新干声父节点重新通过干声保真门控**，且与父音频绑定同一 `source_family_id` |

---

## 3. 各层详细架构设计

### 3.1 Tier 1：宏观诊断与实验控制 Agent

#### 3.1.1 显式轮次状态机

V2 仅给出了单样本状态机，V3 补全**轮次级持久状态机**：

```mermaid
stateDiagram-v2
    [*] --> round_init
    round_init --> diagnosing: 加载冻结诊断/验证快照
    diagnosing --> hypothesizing: 聚合切片错误与基线对比
    hypothesizing --> plan_validating: 生成假设与 BatchPlan 草案
    plan_validating --> hypothesizing: 校验驳回(有界修订<=3次)
    plan_validating --> plan_frozen: 预算/防泄漏/覆盖全部通过
    plan_frozen --> producing: 移交 Tier 2 批次交付控制器
    producing --> gate_auditing: 交付完成或触达预算熔断
    gate_auditing --> training_candidate: 盲审错标率<=上限 & 交付达标
    gate_auditing --> round_aborted: 错标超标或交付严重崩塌
    training_candidate --> evaluating_dev: Qwen3-ASR-1.7B SFT 完成
    evaluating_dev --> adjudicating: 获取 OpenASR Dev 分组指标
    adjudicating --> promoted: 目标显著改善 & 通用回退<=红线
    adjudicating --> rolled_back: 通用集回退超标或收益为负
    promoted --> round_closed: 更新 active_checkpoint 与 Ledger
    rolled_back --> round_closed: 恢复 last_promoted_checkpoint 与 Ledger
    round_aborted --> round_closed: 记录失败归因与成本
    round_closed --> [*]
```

#### 3.1.2 Agent 只读工具面（Tool Surface）

Tier 1 Agent 不直接读写文件或修改配置，仅通过以下版本化只读工具获取证据：

1. `query_diagnostic_slices(snapshot_id, tagger_version, min_support)`  
   返回各 `ConditionProfile` 切片的样本数、说话人数、WER/CER、关键实体错误率，以及**同声学条件下普通词对照组错误率**（防止把全局声学退化误归因为词汇弱项）。
2. `query_confusion_pairs(snapshot_id, slice_id, top_k)`  
   返回高频替换/删除/插入模式、跨说话人复现度与 ITN 差异占比，帮助区分**声学遮蔽、OOV 术语、发音最小对、归一化口径差、真实标注噪声**五类根因。
3. `query_real_pool_inventory(domain, phenomenon, acoustic_filter)`  
   查询真实训练池 / ROVER 数据库存与参考说话人池覆盖，判断是否应优先检索真实对照或真实音频增强，而非盲目合成。
4. `query_experiment_ledger(last_n_rounds, filter_slice)`  
   检索历史轮次的假设、实际交付分布、单小时合格数据 GPU 成本、验证集收益与回退记录，作为跨轮**结构化情景记忆（Episodic Memory）**。

#### 3.1.3 因果归因、晋级、回滚与停机规则

- **单变量 / 隔离干预约束（Credit Assignment Discipline）**：每轮 `HypothesisSpec` 必须显式声明唯一主要干预变量（如“在固定说话人池与真实基础集下，针对 `earnings22_finance_terms + light_noise` 补充定向合成”），避免同轮同时大改文本、声纹、增强配方与训练超参导致无法归因。若需比较多个维度，通过同一批已验证干声派生配对实验分支，或在相邻轮次顺序验证。
- **晋级与回滚协议（Promotion & Rollback Contract）**：
  - 每次候选训练从 `active_promoted_checkpoint`（而非上一轮未晋级权重）起步；
  - 在独立真实验证集上按**说话人/录音聚类配对重采样（Paired Cluster Bootstrap）**计算目标切片 WER 差值区间及通用 OpenASR 各子集 WER 变动；
  - 满足以下全部条件方可 `promoted`：① 目标切片改善达到预设最小效应量且置信区间下界 > 0；② 任一非目标 OpenASR 子集与总体平均 WER 回退不超过硬红线（`max_general_regression_abs`）；③ 盲审估计的批次错标率不超过质量红线；
  - 任一红线触发即执行 `rolled_back`：保留实验证据写入 Ledger，维持 `active_promoted_checkpoint` 与上一版已验证训练混合比不变。
- **停机规则（Stopping Criteria）**：满足任一条件即终止自动扩量并输出终轮报告：① 达到总 GPU 小时或人工复核条数预算上限；② 连续 `patience` 轮（默认 2 轮）目标切片无有效晋级；③ 边际收益（每增量 GPU 小时换取的 WER 降幅）低于预设下限；④ 盲审持续发现验收器系统性偏差未完成重新标定。

---

### 3.2 Tier 2：中观批次交付与异常升级控制器

#### 3.2.1 平衡部分交叉采样（修复锁步混淆）

废除现网 [planner.py](../../tts_asr_agent/planner.py) 中各池独立打乱后按 `i % len(pool)` 锁步轮转的做法，改为确定性可复现的**平衡部分交叉分配器（Balanced Partial Crossing）**：

- 明确因子维度：`speaker_id` × `condition_profile` × `noise_or_channel_asset` × `target_phenomenon`；
- 在样本量小于全笛卡尔积时，采用分层拉丁方 / 最小碰撞贪心均衡分配，保证：
  - 每个说话人覆盖多个声学条件（而非锁死单一条件）；
  - 每个噪声/信道条件轮换多种素材（避免单一底噪代表整个噪声档）；
  - 所有组合分布矩阵在冻结前写入 `plan_balance_report`，未达均衡约束直接拒绝冻结。

#### 3.2.2 三类正交标识与事务型账本

| 标识类型 | 组成方式 | 唯一职责 | 严禁混用场景 |
|---|---|---|---|
| **产物内容哈希** (`content_hash`) | `SHA-256(audio_bytes)` 或 `SHA-256(canonical_artifact)` | 存储去重、阶段缓存命中、防篡改校验 | 不能代替配额计数（不同重放可能生成相同字节，不同 seed 重试会生成不同字节） |
| **逻辑配额键** (`delivery_key`) | `(dataset_id, plan_id, quota_slot_id)` + `spec_hash` | 事务提交幂等、唯一交付计数、防止迟到复核结果与补样任务重复占位 | 不能仅靠进程内 `set` 或追加 JSONL 维护 |
| **源族划分键** (`split_key`) | `(source_family_id, source_recording_id, speaker_id, reference_audio_hash, norm_text_hash)` | 全局跨批次、跨轮次防泄漏（保证原句/改写/干声/编辑版/增强版与参考声纹永不跨划分泄漏） | 不能仅在单个 batch 内局部检查 |

**事务提交协议（消除现网 P0 数据一致性隐患）**：
- 账本以 SQLite（单机 8×4090）或 PostgreSQL（多机扩展）作为唯一状态权威，保存 `runs`、`quota_slots`、`sample_variants`、`stage_attempts`、`adjudications`、`committed_records` 与 `global_split_registry` 七张核心表；
- Worker 写完不可变 WAV 并校验可读性后，向账本发起单事务提交 `commit_variant(delivery_key, content_hash, evidence_digest)`，明确返回三态之一：`INSERTED`、`ALREADY_IDENTICAL`、`CONFLICT`；
- 最终训练用 `manifest.jsonl` **严禁由 Worker 直接追加**，必须且只能由导出器从 `committed_records` 表按不可变 `manifest_snapshot_id` 一次性投影生成并做成员与解码完整性核验。

#### 3.2.3 按交付缺口补样与防漂移熔断

- **交付核算口径**：所有报表与补样逻辑必须同时列明每单元格及每目标现象的 `planned / attempted / uniquely_committed / review_pending / quarantined / rejected`。
- **同单元格、同现象定向补样**：仅按 `target_quota - uniquely_committed` 生成补样工单，且新工单强制继承原缺口的 `(speaker_group, condition_profile, target_phenomenon)`，**禁止用容易通过的说话人或普通句填补难项缺口**。
- **迟到复核竞态控制**：当某 `quota_slot_id` 已有样本在 `review_required` 队列时，若人工/二次仲裁延迟回写为 `accepted_hard` 且该槽位已由补样填满，账本按事务规则将其标记为 `surplus_verified`（保留证据，不突破该单元格配额上限，避免破坏目标分布）。
- **故障分流与异常升级（Exception-Only Triage）**：
  - **基建故障**（子进程超时、非零退出、GPU OOM、网络错误）：归入 `infra_failure`，不消耗质量重试配额，执行带退避的基建重试或缩 batch 重试；
  - **单条质量故障**：干声信号/保真失败 → 有界更换 TTS seed 重试；增强信号/局部遮蔽失败 → 复用已验证干声更换噪声偏移/素材/seed 重试；
  - **异常升级触发器**：当某 `(slice, phenomenon)` 连续尝试 `K` 次后良率低于熔断阈值，或同一关键词在 ≥ `M` 名说话人上持续干声误读时，Tier 2 暂停该槽位无意义重试，唤醒只读 **Exception Triage Agent** 读取聚合失败证据，输出结构化 `EscalationMemo`（建议：改写 `tts_input` 口语拼写、隔离异常参考音频、排查验收器偏差，或**诚实声明该配额在当前质量与成本边界内不可达**）。

---

### 3.3 Tier 3：微观生产流水线与非对称双阶段验收

#### 3.3.1 统一英文语义与目标现象契约（`TargetPhenomenonSpec`）

彻底消除现网“LLM 规划禁实体、结构化语义仅支持单条 USD 金额”的脑裂，面向英文 OpenASR 建立统一的目标现象契约：

```json
{
  "phenomenon_type": "minimal_pair_confusion | amount_currency | number_date_time | acronym_spelling | domain_term_oov | disfluency_spoken | plain_utterance",
  "training_transcript": "Quarterly revenue rose 15% to $15.4 million, beating EPS estimates.",
  "tts_input": "Quarterly revenue rose fifteen percent to fifteen point four million dollars, beating E P S estimates.",
  "normalizer_version": "openasr_english_normalizer@pinned_commit",
  "critical_spans": [
    {
      "span_id": "sp-1",
      "category": "number_confusion",
      "canonical_written": "15%",
      "semantic_value": {"number": "15", "unit": "percent"},
      "accepted_spoken_forms": ["fifteen percent"],
      "confusable_alternatives": ["fifty percent"]
    },
    {
      "span_id": "sp-2",
      "category": "acronym_spelling",
      "canonical_written": "EPS",
      "accepted_spoken_forms": ["E P S", "e p s"],
      "confusable_alternatives": ["E B S", "E P X"]
    }
  ]
}
```

- **生成与校验分工**：对高风险数值/金额/日期，优先使用确定性槽位模板注入目标语义值，再由 LLM 仅围绕槽位生成自然上下文（或由 LLM 同时提出上下文与 `critical_spans`，再经确定性校验器验证：目标词/槽位完整出现、书面标签与口语读法语义等价、归一化规则版本一致、无禁词/超长/跨划分近重复）。
- **预检能力矩阵**：预检阶段直接检查 `(language, phenomenon_type, tts_backend, edit_backend, verifier_backend)` 兼容性，不兼容即在合成前 fail-closed，绝不在 GPU 合成之后才在评分阶段抛错。

#### 3.3.2 显式单样本状态机（含可选 Edit 分支）

```mermaid
stateDiagram-v2
    [*] --> planned
    planned --> preflight_ok: 文本/语义/资产/全局划分校验通过
    planned --> rejected: 预检结构或语义失败
    preflight_ok --> tts_generated: 常驻 TTS Worker 合成
    tts_generated --> clean_signal_ok: 干声信号门控通过
    tts_generated --> preflight_ok: 信号失败(有界换seed重试)
    clean_signal_ok --> clean_verified: 干声保真门控通过
    clean_signal_ok --> preflight_ok: 干声错读/吞词(有界换seed重试)
    clean_signal_ok --> quarantined: 干声重试耗尽或异常升级
    clean_verified --> edited_raw: 可选 Edit 算子(生成新 variant_id)
    edited_raw --> clean_signal_ok: 视为新干声父节点重走全量干声门控
    clean_verified --> augmented: 增强引擎(RIR/噪声/事件/信道)
    augmented --> aug_signal_ok: 最终解码波形与局部遮蔽校验通过
    augmented --> clean_verified: 增强信号/极端遮蔽失败(复用干声重试)
    aug_signal_ok --> accepted_normal: 增强三路门控 Routine Pass
    aug_signal_ok --> review_required: 增强三路门控 Suspect 分流
    aug_signal_ok --> quarantined: 严重破坏且增强重试耗尽
    review_required --> accepted_hard: 盲听/独立仲裁确认人耳可辨
    review_required --> clean_verified: 仲裁判定增强过损(复用干声重增强)
    review_required --> rejected: 仲裁确认标签失真
    accepted_normal --> committed: 事务账本提交成功
    accepted_hard --> committed: 事务账本提交成功(带难度权重标签)
    committed --> [*]
```

#### 3.3.3 非对称双阶段验收门控（破除 `tiny.en` 幸存者偏差）

| 阶段 | 核心验证目标 | 验证手段与判据 | 失败与分流动作 |
|---|---|---|---|
| **Axis 1：干声保真门控**（Clean Fidelity Gate） | **标签绝对忠实**：确认 TTS（或 Edit）确实按预期把 `tts_input` 与全部 `critical_spans` 读对、未吞词截断 | 1. 信号检查：采样率、时长、RMS、削波、静音比；<br>2. **升级独立验收器**：弃用单一弱模型 `tiny.en` 作为唯一裁判，采用更强英文独立 ASR（如 Whisper-large-v3-turbo / Parakeet / Canary 家族，与目标模型 Qwen3-ASR-1.7B 异构且冻结快照）；<br>3. 关键片段核验：对 `critical_spans` 与 `confusable_alternatives` 做词级 + 强制对齐/G2P 发音核验，确保不把 `fifteen` 读成 `fifty` | 1. 信号失败或明确错读：消耗有界 TTS 重试配额换 seed 重合成；<br>2. 疑似验收器误判（高置信发音但单模型分歧）：走第二异构验证器复核或进入干声复核；<br>3. 重试耗尽：隔离并上报 Tier 2 统计 |
| **Axis 2：增强三路分流门控**（Augmented 3-Route Gate） | **解码后物理达标 + 关键信息人耳可恢复 + 困难样本分层保留** | **前置硬检查（对最终落盘解码后的 WAV）**：<br>- 实测时长/无截断、无异常削波、实测后量化 SNR 与目标容差；<br>- **基于干声词级对齐的关键片段局部遮蔽检查**：计算 `critical_spans` 时间窗内的局部 SNR 与能量掩蔽度，防止“整句平均 SNR 达标但翻纸/突噪刚好盖死 `fifteen`” | **三路路由**：<br>1. **Routine（常规放行 → `accepted_normal`）**：物理指标与局部遮蔽在经人工标定的安全区间内，且独立 ASR 无异常崩塌；<br>2. **Suspect（存疑分流 → `review_required`）**：高风险变换、局部关键片段遮蔽告警、或独立 ASR 出现显著错词。**ASR 识别错不再直接拒绝**，送盲审/强模型仲裁：人耳盲听能还原目标词而弱 ASR 听错 → 回写 **`accepted_hard`**（单独控训练采样权重）；人耳也无法分辨 → 复用已验证干声重增强或淘汰；<br>3. **Audit（全库分层盲抽审）**：按变换类型与难度档，对 **Routine 放行样本** 与 **Suspect/拒绝样本** 同步盲听抽检，持续估算真实假接受率（抓多 ASR 共享语言先验“脑补通过”的假阳性）与假拒绝率 |

> **关键工程约束**：独立验收器后端协议必须移除 `reference_transcript` 入参；每条 `VerificationReport` 必须记录实际执行推理的适配器类名、权重路径哈希与代码版本，而非透传配置文件字符串。

#### 3.3.4 吞吐与并行执行底座（面向 8×4090）

- **常驻 GPU Worker 池**：将 TTS 合成器、可选 Edit 引擎、强制对齐器与独立验收 ASR 改造为常驻显存服务/多进程 Worker 池（按单卡显存与耗时 profiling 动态配比 TTS 卡与 Verifier 卡），消除现网逐条样本冷启动子进程与重复加载模型开销。
- **内容寻址阶段缓存**：
  - 说话人条件缓存：`key = (tts_model_digest, ref_audio_hash, extract_params_hash)`；
  - 已验证干声缓存：`key = (tts_model_digest, tts_input_hash, ref_audio_hash, seed, clean_gate_version)`，同一条 `clean_verified` 干声可直接派生多个增强或对照变体。
- **全局预检先行、不可变运行目录**：废除先静态切分再各自预检的做法；所有分片由 Tier 2 在全局预检与反泄漏校验完成后统一派发，每次运行写入独立不可变 `runs/<run_id>/`，禁止覆盖历史 receipt 与 preflight。

---

## 4. 核心数据模型升级清单

相对 V2/现网 [models.py](../../tts_asr_agent/models.py)，V3 架构新增与升级以下核心数据结构：

| 对象 | 变更类型 | 必须包含的关键字段 |
|---|---|---|
| `RoundRecord` | **新增（Tier 1）** | `round_id`, `parent_promoted_checkpoint`, `diagnostic_snapshot_id`, `hypothesis_id`, `plan_id`, `manifest_snapshot_id`, `train_job_id`, `eval_report_id`, `decision (promoted/rolled_back/aborted)`, `stop_reason`, `gpu_hours_breakdown`, `human_review_count` |
| `HypothesisSpec` | **新增（Tier 1）** | `hypothesis_id`, `target_slice_ids`, `suspected_root_cause`, `competing_causes_checked`, `single_intervention_axis`, `expected_metric_delta`, `max_general_regression_abs`, `evidence_tool_calls` |
| `TargetPhenomenonSpec` | **升级替代 `SemanticSpec`** | `phenomenon_type`, `training_transcript`, `tts_input`, `normalizer_version`, `critical_spans[] (canonical_written, semantic_value, accepted_spoken_forms, confusable_alternatives)` |
| `QuotaSlot` & `DeliveryLedgerRow` | **新增（Tier 2）** | `delivery_key`, `cell_coordinates (speaker_group, condition_profile, noise_or_channel, phenomenon_type)`, `split_key`, `status`, `committed_variant_id`, `committed_content_hash`, `attempt_count_infra`, `attempt_count_quality` |
| `VerificationEvidence` | **升级（Tier 3）** | `stage (clean/edited/augmented)`, `actual_verifier_adapter`, `actual_model_digest`, `waveform_metrics_post_decode`, `local_span_snr_db[]`, `raw_transcript`, `normalized_transcript`, `span_alignment_evidence`, `route (routine/suspect/audit)` |
| `AdjudicationRecord` | **新增（Tier 2/3）** | `variant_id`, `reviewer_type (human_blind/independent_verifier_2)`, `blind_transcript`, `critical_span_recoverable`, `final_disposition (accepted_hard/regen_aug/rejected)`, `resolved_at` |

---

## 5. 外部系统集成契约（已回填 `~/RSI-sure-tagger-base` 真实绑定）

本系统作为**数据生产与实验编排方**，与 `<RSI_ROOT>`（下称 `RSI_ROOT`）通过严格版本化的文件/JSON 契约松耦合对接，不共享内部可变状态。下列绑定均基于 `RSI_ROOT/pipeline/` 与 `RSI_ROOT/docs/` 代码核查确认（注：`RSI_ROOT` 当前同样未初始化 Git 仓库）。

### 5.1 契约 A：诊断快照与 `sure-tagger` 声学聚类契约

> **核心事实澄清**：`RSI_ROOT` 中并不包含独立的文本错误归类器；`sure-tagger` 是外部**纯声学特征打标器**，本地聚类产出的是 **K=12 编号声学簇（无转写、无 WER、无 GT 参与）**。因此，V3 Tier 1 的“错误诊断快照”必须由薄适配器将 **`sure-tagger` 声学标签 + K=12 簇归属** 与 **Qwen3-ASR-1.7B 评测预测/逐条对齐错误** 按 `sample_id` 联合拼接而成。

- **外部 `sure-tagger` 绑定**：
  - 默认上游仓库：`<CODE_ROOT>/sure-tagger`（经 `RSI_ROOT/pipeline/extract_openasr_acoustic.py` 加载 `<upstream>/tools/acoustic_benchmark/adapters.py`，并绑定模型配置、资产与归一化代码哈希）。
  - 已有预提取声学标签输入：
    - 通用训练分片：`<CODE_ROOT>/sure-tagger/workspace/runs/english_acoustic_full_20261017/merged/*.jsonl.gz`
    - OpenASR 评测侧：`<CODE_ROOT>/sure-tagger/workspace/runs/openasr_hf_primary_20261016/results/all.jsonl`（通过规范化 `dataset` + `uttid`/`source_metadata.hf_uttid` 连接）。
  - 本地提取 CLI：`pipeline/extract_openasr_acoustic.py --model {vad,brouhaha,dnsmos,aed,dass,recrir,cpu}`（默认 `--work-dir runs/openasr_rsi_v2/acoustic`）。单样本 DNSMOS 诊断脚本 `pipeline/run_dnsmos_diagnostic.sh` / `diagnose_dnsmos_sample.py` 仅用于单条排查，非批次标签源。
- **实际消费的声学标签子集（`row.tags` 路径）与校验门**：
  - `vad`：`basic_acoustic.{silence_segments[{start_sec,end_sec}], silence_ratio, speech_duration_sec}`
  - `brouhaha`：`audio_quality.snr_db`
  - `dnsmos`：`audio_quality.{dnsmos_sig, dnsmos_bak, dnsmos_ovrl, dnsmos_p808}`（超 `[1,5]` 仅告警，非有限值则失败）
  - `aed`：`sound_field_scene.{speech_music_events[], music_present}`
  - `dass`：`sound_field_scene.external_noise_type[]`
  - `recrir`：`room_acoustic.{c50_db, rt60_sec}`
  - 本地 CPU：`audio_quality.{clipping_ratio, rms_amplitude, peak_amplitude}`（`clipping_ratio` 为 `|wave| >= 32767/32768` 比例）
  - 严格复用校验：6 个子模型状态均为 `ok`/`reused`、CPU 字段完整、`pcm_float32_sha256` 一致、时长偏差 ≤ `0.001 s`。
- **声学特征向量与 K=12 聚类绑定**：
  - 正式参考簇构建：`pipeline/build_openasr_dev_reference.py`（契约 `openasr-rsi-sure-tagger-acoustic-k12-dev-fit-v2`，特征契约 `sure_tagger_acoustic_tags_v1`，96 维 = 15 数值 + 缺失位 + 1 布尔 + 缺失位 + 2×32 桶 BLAKE2b 计数向量，median/IQR 缩放裁剪至 `[-6,6]`，MiniBatchKMeans `K=12`, `seed=20261115`）。
  - 大池冻结映射器：`pipeline/openasr_acoustic.py` 中的 `FrozenMapper`，逐条输出 `{sample_id, cluster, distances, margin, support, pcm_float32_sha256}`（常规参考构建产物则为 `{sample_id, cluster, distances, margin, support, dataset, audio, audio_sha256}`）。
- **V3 架构级增益用法**：Tier 3 不仅把 `sure-tagger` 用于上游诊断，还可在 Phase 2–3 对**合成增强后的 WAV 运行同一套 `extract_openasr_acoustic.py` + `FrozenMapper`**，直接校验合成样本是否精准落入目标高错声学簇 `k ∈ {0..11}`，以 `recrir.rt60_sec`、`brouhaha.snr_db` 与 `cluster` 距离作为可审计的声学达标证据。

### 5.2 契约 B：Qwen3-ASR-1.7B 训练提交契约

- **基座模型快照**：`<MODELS_ROOT>/Qwen3-ASR-1.7B`（所有三个启动脚本统一默认该路径）。
- **三条训练入口的严格边界（严禁混用）**：

| 训练入口 | 底层脚本与默认硬件 | 有效配置与用途边界 |
|---|---|---|
| **正式 SFT 主路径（24-DCU）** | `pipeline/run_qwen3_rsi_gt_24dcu.sh` → `pipeline/qwen3_asr_sft_final.py`<br>6 节点 × 4 DCU（`pdgpu-k100` / `nccl` / BF16，port `23456`） | 全参微调（**Audio Encoder + Projector + LLM**，无 LoRA）；microbatch=2、accum=4、global=192、LR=`3e-6`、1 epoch、linear 2% warmup、weight_decay=0.01、grad_clip=1.0。**注意**：脚本未把计划书中的多阶段持久化与 dev-eval 参数接线，且**不支持内置领域混合比或逐样本 loss 权重** |
| **通用 GPU/DCU 单/多卡入口** | `pipeline/run_qwen3_sft.sh` → `$QWEN_ROOT/finetuning/qwen3_asr_sft.py` | 接收 `TRAIN_FILE=<train.jsonl> [EVAL_FILE=<eval.jsonl>]`，默认 microbatch=1、accum=16、LR=`2e-5`、1 epoch、每 200 步保存留 3 个，输出 `runs/qwen3_sft_v1`。适合小规模（10–20h）A/B/C/D 对照实验快速起跑，但须核实 `$QWEN_ROOT` 内部优化器与模块冻结参数 |
| **仅限内样本上限探针（禁止用于泛化训练）** | `pipeline/run_qwen3_full_gt_8dcu.sh` → `pipeline/qwen3_full_gt_sft.py`<br>2 节点 × 4 DCU（HIP/BF16，LR=`1e-6`，2 epochs） | **硬断言 `Train == Dev ∪ Test == Test`（75,443 条）且不加 `language English<asr_text>` 前缀**。仅作记忆上限探测，严禁接入 V3 实验控制器作为泛化训练或评测路径 |

- **训练 Manifest 精确字段契约（对应 `qwen3_asr_sft_final.py` / `prepare_qwen3_rsi_gt.py`）**：
  - **字段名映射（关键差异）**：不存在名为 `training_transcript` 的字段，训练器读取的是 **`text`**、**`audio`** 与可选 **`prompt`**（空串 `""`）。24 卡标准全字段为：
    `id, audio, source_audio, audio_container, audio_byte_offset, audio_format, start_sample_16k, end_sample_16k, sample_rate, channel_policy, preprocessing_id, pcm_float32_sha256, duration_sec, text, prompt`。
  - **目标文本精确格式（铁律）**：
    `text = "language English<asr_text>" + raw_transcript`（**`<asr_text>` 后绝不加空格**；**保留原始大小写、标点与 ITN 书写**，不做 case-folding 或去标点；Collator 会自动通过 chat template 构造 system+audio+generation prefix 并对 prefix 全部 mask loss，末尾拼 EOS）。
  - **音频与时长硬契约**：支持普通文件（`audio_format="file"`）或 Kaldi ARK（`audio_format="kaldi_ark"`, `container.ark:byte_offset`）；解码后为 **16 kHz 单声道 little-endian float32**（非 16k 使用 `soxr HQ` 重采样），时长误差容忍 **≤ 0.025 s** 并校验 `pcm_float32_sha256`；候选构建默认且上限 **30 s**（合成长拼接样本不得超过 30 s）。
  - **真实/合成混合与 `accepted_hard` 加权落地方式**：因 `qwen3_asr_sft_final.py` 仅单遍读取单个 JSONL 且无内置采样权重，V3 导出器须在生成 `ManifestSnapshot` 时通过**确定性分层采样/受控重复（上限 ≤ 2–3×）**把 `Real 60–70% : Synth 30–40%` 及 `accepted_hard` 权重直接物化进最终 `train.jsonl`（或在 Phase 3 为训练器增补显式 `sample_weight` 采样器）。
- **Checkpoint 输出与完成标记**：
  - 24 卡默认落盘 `runs/qwen3_rsi4_full_gt_24dcu_v1/checkpoints/checkpoint-<step>/`（每 1,000 步保存、留 2 个），训练完成后顶层 `checkpoints/` 写出完整权重、processor 与 `TRAINING_COMPLETE.json`（作为 Tier 1 监听训练完成与晋级记录的权威回执）。

### 5.3 契约 C：OpenASR 9 域评测与防泄漏三划分契约

> **高危泄漏红线（核查发现）**：在 `RSI_ROOT` 现网公开配置中，**`runs/openasr_rsi_v2/data/dev.jsonl`（74,617 条）是 `runs/openasr_rsi_v1/data/test_all.jsonl` / `audit_manifest.jsonl`（75,443 条）的严格真子集（`Dev ⊂ Test`，仅差 826 条）**；而小集 `dev_small.jsonl` 与 `audit_small.jsonl` 为完全相同的 **2,000 条**！同时当前仓库**没有独立存在的 `diag` 划分**。若直接拿 `dev.jsonl` 或 `dev_small.jsonl` 做 TTS 错例挖掘与多轮调参，将构成对最终测试集的严重数据泄漏。

- **实际评测 9 域子集清单（顺序固定，来自 `pipeline/rsi_metrics.py`）**：
  1. `ami_cleaned`
  2. `earnings22_cleaned_aa_chunked`（全量 Test 含 **341 chunks / 6 个父录音**；评分时按 `chunk_index` 连续拼接同 `parent_id` 的预测文本并与父参考转写比对）
  3. `gigaspeech_cleaned`
  4. `librispeech_test_clean`
  5. `librispeech_test_other`
  6. `monsoon_en_in`（**印度英语专项集**——强化了 Step 2 中印度口音参考池的战略价值）
  7. `spgispeech`
  8. `urgent2024`（**极端退化/噪声语音集**——强化了 Step 2 中信道/混响/噪声退化包的战略价值）
  9. `voxpopuli_cleaned_aa`
  *(注：本评测协议包含 `monsoon_en_in` 与 `urgent2024`，不含 `tedlium`；共 9 域 75,443 条。)*
- **V3 强制三划分边界映射**：
  - **`Sealed Test Split`（永久封存，仅终轮汇报）**：`RSI_ROOT/runs/openasr_rsi_v1/data/test_all.jsonl`（75,443 条 / 9 域）。**严禁将 `dev.jsonl`（⊂ Test）或 `dev_small.jsonl`（== Audit）接入 Tier 1 规划、造句或选参！**
  - **`Independent Validation / Dev Split`（轮次晋级、回滚与停机依据）**：采用 24 卡训练计划中定义的独立开发集 **`exp10_dev`**（2,422 条 / 8 域 = 7 域 × 250 + 全部 672 条 Earnings22 chunks / 6 个录音），启动前必须通过 `IdentityIndex` 验证与 Train 及 75,443 Test 的 ID/PCM/录音组严格互斥。
  - **`Diagnostic Split`（供 Tier 1 `sure-tagger` + 错例分析使用）**：在 Phase 1 专门新建冻结快照，从**与 `exp10_dev` 和 `test_all.jsonl` 录音/说话人完全隔离的受控留出子集**构建（例如从 `exp10_dev` 按父录音分层拆出一份固定 `diag` 切分，或从 `supervised` 训练侧留出独立录音/说话人构建 `diag_holdout`），写入 `DatasetPolicy` 并登记进全局划分账本。
- **解码、归一化与指标契约**：
  - **解码入口与参数**：`pipeline/qwen3_full_gt_decode.py` / `pipeline/qwen3_full_dev_worker.py` 调用 `Qwen3ASRModel.transcribe(..., language="English")`，贪婪解码、BF16、`max_new_tokens=256`、动态批上限 **48 条 / 560 秒音频**；逐卡产出 `rank<N>.jsonl.gz`（`{sample_id, prediction, status: "ok"|"empty"}`）。（注：独立验证 `exp10_dev` 须直接复用解码器 + `rsi_metrics.py` 计分，不要调用硬断言 `Train == Test` 的 `qwen3_full_gt_eval.py` 顶层包装。）
  - **官方归一化与编辑距离（对齐核查项）**：`pipeline/rsi_metrics.py:13-56` 动态加载 `<OPENASR_ROOT>/exp10/vendor/hf_open_asr` 的 `normalizer.normalizer.EnglishTextNormalizer()`，并使用 **`kaldialign.edit_distance(..., merge_compounds=True)`** 计分。Phase 0–1 须执行一次静态比对，确认本仓 [asr_normalizer.py](../../tts_asr_agent/asr_normalizer.py) 与上游 `hf_open_asr` 归一化表完全一致，并在对比本地验收分与榜单分时对齐 `merge_compounds=True`。
  - **指标输出格式**：WER 为 **0–1 比例值**（非百分数），输出 `micro_wer`（总编辑数/总参考词数）、`macro_wer`（各域 WER 等权均值）及 `per_dataset / domains[dataset] = {items, units, edits, reference_words, wer}`。

### 5.4 契约 D：真实训练池、ROVER 与全局防泄漏索引契约

- **真实监督训练池（Real Anchor 来源）**：
  - 官方上游根路径：`<OPENASR_ROOT>/exp10/data/supervised`（`receipt.json` + `manifest/` 分片，6 个家族：`ami, earnings22, gigaspeech, librispeech, spgispeech, voxpopuli`，最长 30s）；
  - 对应本地候选与训练产物：
    - 冻结候选全池：`RSI_ROOT/runs/openasr_rsi_v2/input/train_candidates.jsonl`（10,128,660 条，**不含 `text`**，人类转写存放在仅作血缘用的 `train_annotation_provenance.jsonl.gz`）；
    - 4 域全量监督 GT 训练集：`RSI_ROOT/runs/qwen3_rsi4_full_gt_24dcu_v1/train_gt_v2.jsonl`（9,465,602 条：GigaSpeech 7,360,102 + SPGISpeech 1,884,708 + LibriSpeech 131,027 + VoxPopuli 89,765）；
    - 1M 分层上游证据子集：`RSI_ROOT/runs/openasr_rsi_upstream_train_v1/upstream_teachers/stratified_1m/{train_candidates_1m,train_assignments_1m,train_predictions_1m}.jsonl.gz`。
- **两套 ROVER 数据源（严禁混用 Schema）**：
  1. **现役 5 专家加权 ROVER（推荐对接）**：由 `pipeline/run_openasr_rsi_v1.py` → `select_rsi_train.py`（契约 `openasr-rsi-streaming-mmr-v4`）→ `finalize_rsi_train_labels.py` 生成于 `rounds/iteration_XX/train_rsi.jsonl`，5 专家为 `canary_qwen_2_5b, hojo_asr_v1, ark_asr_3b, parakeet_tdt_0_6b_v2, qwen3_asr_1_7b_hf`。自带逐条质量证据字段：`label_confidence, label_margin, label_disagreement, rover_quality_score, valid_expert_count, valid_expert_fraction, cluster, cluster_confidence, human_gt_used_for_target=false`，且 `text="language English<asr_text>"+label`。**关键陷阱**：`select_rsi_train.py` 的字段白名单**丢弃了 `recording_id` 与 `groups`**，防泄漏校验必须按 `sample_id` 回连上游 `train_candidates.jsonl` 与 `train_metadata.jsonl`！
  2. **历史代理校准 ROVER（`pipeline/make_weighted_rover.py`，不推荐作主训练源）**：`train.jsonl` 仅含 `audio,text`，`audit.jsonl` 是同批训练样本的伴随文件而非独立留出集，且按位置对齐读取 assignments，存在错位风险。
- **参考说话人声音池边界**：
  - `RSI_ROOT/runs/reference_100k_test/medoids.jsonl` 是 **K=12 声学簇代表样本**，**不是经过说话人去重与许可校验的 TTS 音色参考池**。
  - `dots.tts` 参考声音池须单独从 `<OPENASR_ROOT>/exp10/data/supervised`（排除所有评测音频与说话人）构建，并按 Step 2 规范执行 ECAPA2 ≥ 0.80 去重与多口音分层（特别覆盖 `monsoon_en_in` 印度英语与 `voxpopuli` 欧洲 L2 口音）。
- **防泄漏注册表对接与必补缺口**：
  - `RSI_ROOT/pipeline/rsi_data.py` 已实现 SQLite 版 `IdentityIndex`（`banned(kind, key, origin)` + `seen`），覆盖 `sample_id` 别名、规范化路径（含 `<MOUNT_PREFIX>/` 映射）、`pcm_float32_sha256`（注意：**不是通用 `audio_sha256`**）与派生录音/会话/章节组，并结合 `runs/openasr_rsi_v2/input/test_metadata.jsonl`（含 Earnings22 的 `parent_id`）和 `train_metadata.jsonl`（AMI/Earnings22 组修复）。
  - **两大已知漏洞须由 V3 `global_split_registry` 补齐**：
    1. **`IdentityIndex` 当前未封禁 `speaker_id`**，且评测行不保证每条都带 `speaker_id`/`recording_id`；构建 TTS 参考声纹池与合成划分时，除导入 `test_all.jsonl` + `test_metadata.jsonl` + `exp10_dev` 全部 ID/PCM/录音组外，必须额外加入 **`speaker_id` 封禁 + 与评测音频的 ECAPA2 声纹相似度查重**，防止无意克隆到测试集说话人。
    2. **历史污染警示**（见 `RSI_ROOT/pipeline/README.md:290-325`）：历史 v4 训练曾混入 70/100 loss-eval 与 20/20 generation-eval 音频，且旧版 loader 未校验 ARK 切片偏移。严禁把历史 `audit`、`eval`、`pseudo_dev` 或 `medoids` 文件名直接当作独立评测集复用。

### 5.5 本仓与 `RSI-sure-tagger-base` 对接必做适配器清单

| 编号 | 发现的不一致 / 缺口 | V3 落地改造动作 |
|---|---|---|
| **G-1** | `sure-tagger` 仅产声学标签与 K=12 簇，不含文本/ASR 错误 | 在 Tier 1 新增 `DiagnosticJoiner`：按 `sample_id` 联合 `eval` 预测对齐错误 + `sure-tagger` 声学标签 + K=12 簇，产出脱敏切片错误与混淆对汇总 |
| **G-2** | 现网 `manifest.jsonl` 使用 `training_transcript`，无 `language English<asr_text>` 前缀，无 `pcm_float32_sha256` | 在 Tier 2 导出器新增 `Qwen3ASRExporter`：导出 `text="language English<asr_text>"+raw_transcript`、`prompt=""`、16kHz float32 `pcm_float32_sha256`、≤30s 时长检查与物化混合配比 |
| **G-3** | `dev.jsonl ⊂ test_all.jsonl` 且无独立 `diag` 划分；8 卡评测脚本硬断言 `Train == Test` | 冻结 `exp10_dev`（独立开发）与新建独立 `diag` 快照；封装独立 `OpenASREvalRunner`（直接调用解码器 + `rsi_metrics.py`），硬阻断 `dev.jsonl`/`test_all.jsonl` 流入规划端 |
| **G-4** | `rsi_metrics.py` 用上游 `hf_open_asr` normalizer + `kaldialign(merge_compounds=True)` | Phase 0/1 做一次归一化器逐字核对，并在本地评估报告中对齐复合词合并计分口径 |
| **G-5** | `IdentityIndex` 不封禁 `speaker_id`；现役 ROVER 选中表丢弃 `recording_id`/`groups` | V3 `global_split_registry` 复用 `IdentityIndex` 规则并扩展 `speaker_id` + 声纹余弦封禁；消费 ROVER 数据时强制按 `sample_id` 回连上游候选与 metadata |

---

## 6. 为 Step 2（合成数据策略调研）预留的架构插槽（已配套落盘）

具体策略配方、实证依据与首轮实验矩阵已沉淀至配套文档 [TTS_ASR_Synthetic_Data_Strategy.md](TTS_ASR_Synthetic_Data_Strategy.md)，通过以下 5 个可插拔配置面接入 V3 架构：

1. **文本分布与难例策略插槽**（接入 Tier 1 Planner + `TargetPhenomenonSpec`）：长尾领域词/专名、数字与缩写读法覆盖、易混最小对比例、口语不流利度、上下文长度与 10–30s 干声拼接。
2. **说话人、口音与风格多样性插槽**（接入 Tier 2 平衡交叉采样器 + 参考音池）：说话人数与单人上限、口音覆盖策略（贴合 9 域中 `earnings22` / `monsoon_en_in` / `voxpopuli` / `ami` 多口音真实分布）、ECAPA2 去重与参考片段质量过滤标准。
3. **声学增强、局部事件与信道退化插槽**（接入 Tier 3 增强引擎）：连续底噪类型、RIR 真实脉冲响应库、局部非平稳事件与关键片段局部 SNR 校验、电话/会议编解码失真（匹配 `earnings22` & `urgent2024`）、多人重叠语音标注边界。
4. **困难样本与数据混合比例插槽**（接入 Tier 2 `Qwen3ASRExporter` + 契约 B）：干声 vs. 增强声 vs. Edit 变体比例、`accepted_hard` 采样权重、真实语音与合成语音混合比及课程学习（Curriculum）节奏。
5. **验收器选型与阈值标定插槽**（接入 Tier 3 双阶段门控）：异构强英文独立验收 ASR（如 Parakeet-TDT / Whisper-large-v3-turbo）+ `Qwen3-ForcedAligner-0.6B` 对齐 + `sure-tagger`/`FrozenMapper` 声学簇落地校验 + 盲听标定动态阈值。

---

## 7. 务实的四阶段实施路线与退出门禁

遵循“**先可信发布 → 再诚实交付与标定 → 再无偏验证与提速 → 最后闭环实验智能**”的顺序推进，每阶段须满足硬性退出门禁后方可进入下一阶段：

| 阶段 | 核心改造范围 | 强制退出门禁（Exit Gate） |
|---|---|---|
| **Phase 0：发布安全与工程止血** | 1. 初始化仓库 Git 管理并建立基线提交；<br>2. 提交边界硬禁 Mock，ASR 协议移除参考标签参数并记录实际模型摘要；<br>3. 外部 ASR 增加超时，显式分离 `infra_failure` 与质量拒绝；<br>4. 落地 SQLite 事务账本与不可变 `run_id`，Manifest 仅由已提交表投影生成；<br>5. 修复 `resume_from_clean` 未用已解析 `sample` 的缺陷 | 并发/崩溃/重放集成测试全绿；零重复配额计数；零悬空音频引用；Mock 路径尝试提交必然报错拦截 |
| **Phase 1：Tier 2 交付控制、契约适配器与基线盲审** | 1. 用平衡部分交叉采样替换锁步轮转；<br>2. 落地全局 `global_split_registry`（对接 `IdentityIndex` 并补齐 `speaker_id`/声纹封禁，严禁 `dev.jsonl ⊂ test_all.jsonl` 流入规划端）；<br>3. 实现 Tier 2 批次交付控制器（按单元格×现象定向补样、上限熔断、复核结果回写）；<br>4. 实现 `Qwen3ASRExporter`（`language English<asr_text>` + `pcm_float32_sha256`）并核对 `openasr_normalizer` 与上游 `hf_open_asr` 一致性，冻结独立 `diag` / `exp10_dev` 快照；<br>5. 对既有财报 60 条三类结果做一次**分层盲听标定** | 任一单元格缺口透明可查；导出 Manifest 可被 `qwen3_asr_sft_final.py` / `run_qwen3_sft.sh` 零报错加载；人工复核回写可驱动状态机流转；获得真实假接受率/假拒绝率基线数据 |
| **Phase 2：非对称验收与吞吐升级** | 1. 落地统一英文 `TargetPhenomenonSpec`，打通 LLM 规划与逐条 `critical_spans` 校验；<br>2. 在同一批历史音频上用**影子模式（Shadow Mode）**对照旧单模型严苛门控与新非对称三路门控（含强独立验收器 + `Qwen3-ForcedAligner-0.6B` 局部遮蔽检查 + `sure-tagger` 声学簇核验）；<br>3. 落地已验证干声缓存与常驻 GPU Worker 池（8×4090 profiling 调优） | 在严格上限的错标率与复核成本下，经盲听确认有效的 `accepted_hard` 交付率显著提升，单卡有效合格小时吞吐显著提升 |
| **Phase 3：Tier 1 闭环与受控实验验证** | 1. 对接 Qwen3-ASR-1.7B 训练与 9 域 OpenASR 独立评测，落地 `DiagnosticJoiner`（联接 `sure-tagger` 声学簇与 ASR 错例），先用**人工单变量假设 + 确定性规则**跑通首轮 `Earnings-22` 的 A/B/C 训练、晋级/回滚与 Ledger 记录；<br>2. 按需接入 Tier 1 诊断/规划 LLM 与同信息确定性消融对照（D 组）；<br>3. 按需挂载 `dots.tts.edit` 作为干声后可选算子并跑 `C+Edit` 最小对配对 SFT 对照 | 产出可复现的真实 OpenASR 验证集晋级/回滚决策与单位 GPU 小时 WER 收益，证明定向策略优于随机合成与规则基线 |
