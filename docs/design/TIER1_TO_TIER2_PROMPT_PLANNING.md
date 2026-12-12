# Tier 1 → Tier 2：诊断证据如何驱动 LLM 文本规划

- 版本：2026-12-11
- 依据 run：`outputs/round1_minimal_run10`（实际生成）、`outputs/round1_minimal_run11`（复用冻结结果）
- 对应提交：`f69948c feat(tier2): drive prompts from Tier 1 evidence through planner hooks`
- 结论先行：**Tier 2 的文本由 LLM 生成**，模型为 `deepseek-flash`；TTS（dots.tts）与 ASR（faster-whisper-tiny.en）只负责合成与回环校验，不参与写句子。**run11 本身没有重新调用 LLM**，而是通过 `--reuse-prompt-pilot` 复用了 run10 的 planner 产物，并校验了 `evidence_sha256` 一致。

---

## 1. 整体数据流

```
【Tier 1】确定性诊断（无 LLM）
 Dev 74,617 条 baseline 预测
        │ 解码 / 对齐 / 错误聚类
        ▼
 diagnostic_snapshot.json
   └─ slices[]：目标切片 urgent2024:unknown-unknown:2
   └─ confusion pairs：and→_eps、the→_eps、is→_eps …
   └─ suspected_root_cause：minimal_pair_or_numeric
        │
        │  collect_evidence(snapshot, target_slice_id, dev_manifest)
        │  ← 有损压缩：整份诊断 → 一屏证据
        ▼
 evidence（确定性产物）
   = 切片统计 + top-10 confusion pairs + target_words
     + 8 条真实参考文本 + error_type
        │
        │  _request(evidence, count=12)
        ▼
 ┌─────────────────────────────────────────────┐
 │  DeepSeek chat API（deepseek-flash） × 4 批  │  ← 唯一的 LLM 环节
 │  system prompt + user JSON（evidence+约束）  │
 └─────────────────────────────────────────────┘
        │  JSON: {"candidates":[{text, phenomenon, covered_words, intent}]}
        ▼
 _parse_candidates（规范化 + 逐条 sha256）
        │
        │  validate_candidates（TextEditor/TextVerifier，无 LLM）
        ▼
 48 条规则通过
        │
        │  filter_loopback（dots.tts 合成 + faster-whisper 转写，无 LLM 生成）
        ▼
 36 条（剔除 5 条准确率 <0.95、7 条时长越界）
        │
        │  finalize_prompt_plan → 哈希链
        ▼
 round1_plan.json.prompt_plan
        │
        ▼
 【Tier 2】vc_tier2_worker.py:374 只读冻结文本，不再生成
```

---

## 2. 每一步的输入 / 输出

### Step 0 · Tier 1 产物（非 LLM）

| 项 | 内容 |
|---|---|
| 输入 | `base_predictions`（Dev 74,617 条解码结果）+ Dev manifest + 参考转写 |
| 输出 | `diagnostic_snapshot.json`；driver 再用 `query_confusion_pairs(..., top_k=10)` 取 10 对 |
| 实现 | `tts_asr_agent/diagnostics.py` |

### Step 1 · 证据打包 `collect_evidence`（非 LLM）

实现：[`prompt_planner.py`](../../tts_asr_agent/prompt_planner.py)

| 项 | 内容 |
|---|---|
| 输入 | snapshot、`slice_id`、Dev manifest，以及计划阶段的 `base_predictions` + `k12_assignments` |
| 输出 | `evidence` dict（`evidence_sha256` 见冻结 plan） |

证据现在同时包含两类信息：

1. **聚合统计**（来自 Tier 1 snapshot）：切片 WER、confusion pairs、目标词；
2. **切片内真实样本**（计划阶段从 Dev manifest + 预测 + 聚类重新读取，**不写进 snapshot**，snapshot 仍保持 aggregate-only）：
   - `reference_texts`：目标切片内等距抽取的 8 条真实参考句；
   - `error_examples`：5 条真实 `(ref, hyp)`；
   - `error_contexts`：删除型错误的前后 2 词上下文（如 `out of Intel and`）；
   - `target_function_words` / `target_content_words`：功能词与实词/实体分离；
   - `critical_confusions`：top-30 中的实体/数字/缩写混淆对；
   - `word_range`：由切片平均句长动态推导。

```json
{
  "language": "en",
  "domain": "urgent2024",
  "target_slice_id": "urgent2024:unknown-unknown:2",
  "error_type": "unstressed_function_word_deletion",
  "target_phenomenon": "function_word_deletion",
  "slice_stats": {"samples": 169, "speaker_count": 169,
                  "reference_words": 3078, "word_errors": 431,
                  "wer": 0.1400, "mean_words": 18.21},
  "word_range": {"min": 10, "max": 23, "mean": 18.21},
  "confusion_pairs": [{"reference_token": "and", "hypothesis_token": "_eps", "count": 13}, "..."],
  "critical_confusions": [{"reference_token": "...", "hypothesis_token": "...", "token_class": "entity"}],
  "target_words": ["and", "the", "is", "it", "i", "of", "to", "you", "in", "or"],
  "target_function_words": ["and", "the", "is", "it", "i", "of", "to", "you", "in", "or"],
  "target_content_words": ["..."],
  "error_examples": [{"ref": "...", "hyp": "...", "word_errors": 3}],
  "error_contexts": ["out of intel and", "..."],
  "reference_texts": ["... 目标切片内 8 条 ..."]
}
```

诊断层同时修正了根因标签：当功能词删除（`and/the/is/... → _eps`）占词错误 ≥25% 且 ≥3 次时，标为 `unstressed_function_word_deletion`，不再落到 `minimal_pair_or_numeric`。

### Step 2 · 构造 LLM 请求 `_request`（非 LLM）

实现：[`prompt_planner.py`](../../tts_asr_agent/prompt_planner.py)

输入：`evidence` + `count` +（第 2 批起）`already_generated`（最近 40 句）+ `required_style` +（仅重试时）`previous_violations`。

**System prompt 要点**：

- 角色是 **ASR 纠错/鲁棒性训练数据**，不是播音腔 TTS 文本；
- `target_phenomenon` 从输入动态承接（不再硬编码 `minimal_pair_confusion`）；
- 每句自然包含 **2–4 个**目标词，整批覆盖全部目标词；
- 长度严格取 `constraints.min_words`–`max_words`（当前切片 10–23）；
- 允许 `?` 表达疑问句韵律；
- 禁止 4-gram 复用、禁止替换 1–2 个名词的近似克隆；
- 数字必须写成英文口语形式。

**User message 增补**：`error_examples`、`error_contexts`、`target_function_words`、`target_content_words`、`critical_confusions`、动态 `constraints`。

模型参数：`temperature=0.75`、`max_tokens=8192`、`timeout=180s`（`outputs/prompt_planner.json`）。

### Step 3 · LLM 调用（唯一的 LLM 环节）

| 项 | 内容 |
|---|---|
| 输入 | 上述 system + user，按 `batch_size` 分批 |
| 原始输出 | **已落盘**：`prompt_pilot/prompt_responses.jsonl`，每行含 `prompt_hash`、完整 request、原始 response、解析条数/错误 |
| 冻结 | `prompt_planner.raw_output_path` + `raw_output_sha256` 写入 plan |
| 去重 | 精确去重 + 4-gram/Jaccard 近似去重（阈值 0.55） |

### Step 4 · 规则校验（非 LLM）

实现：[`prompt_planner.py`](../../tts_asr_agent/prompt_planner.py)

| 检查项 | 失败码 |
|---|---|
| 动态词数区间（当前 10–23） | `word_count_out_of_range` |
| 字符集仅 `A-Za-z ,.'?`（允许问号） | `invalid_characters` / `digits_or_underscore` |
| `covered_words` 必须真实出现在句中 | `covered_word_missing` |
| `target_words` 并集覆盖 | `target_coverage_missing` |
| 精确去重 | `duplicate_utterance` |
| 4-gram 重叠或 Jaccard > 0.55 | `near_duplicate_utterance` |
| 复用 `TextEditor` / `TextVerifier` 生产钩子 | `text_verifier_rejected` |

### Step 5 · TTS/ASR 回环（非文本 LLM）

实现：[`vc_prompt_loopback.py`](../../scripts/vc_prompt_loopback.py)

| 项 | 内容 |
|---|---|
| 输入 | planner 候选文本，多音色 dots.tts 合成，faster-whisper 转写 |
| 裁判模型 | `faster-whisper-small.en`（记录到每行的 `verifier_model`） |
| 门槛 | `word_accuracy ≥ 0.95`、`2s ≤ duration ≤ 15s` |
| 输出 | `audio_path / audio_sha256 / asr_transcript / word_accuracy / duration_sec / voice / verifier_model` |

### Step 6 · 冻结进 plan（非 LLM）

实现：[`prompt_planner.py`](../../tts_asr_agent/prompt_planner.py)

输出 `prompt_plan`，包含可复现链：

```
evidence_sha256 = <collect_evidence 输出的哈希>
planner = {kind, model, revision, temperature: 0.75,
           prompt_hashes: [...], calls, batch_size,
           raw_output_path: prompt_pilot/prompt_responses.jsonl,
           raw_output_sha256: ...}
candidates = {text, covered_words, intent, sha256,
              planner_model, planner_revision, prompt_hash,
              loopback: {audio_sha256, word_accuracy, duration_sec,
                         voice, verifier_model}}
plan_sha256 = <冻结计划哈希>
```

### Step 7 · Tier 2 worker 消费（无 LLM）

实现：[`scripts/vc_tier2_worker.py:374`](../../scripts/vc_tier2_worker.py)

```python
frozen = config.get('dots_prompt_candidates') or []
sentences = [c['text'] for c in frozen]
if len(sentences) != target or len({s.casefold() for s in sentences}) != target:
    raise ValueError('frozen prompt candidates must be unique and match target_samples')
```

合成阶段**没有任何文本生成**；缺候选时才回落到 `prompt_sentences()` 的旧规则模板并打印 WARNING。

---

## 3. 这条链路的本质：有损压缩

| 传进去了 | 没传进去 |
|---|---|
| 目标切片的 5 个汇总统计 | 74,617 条逐句预测与对齐 |
| top-10 confusion pairs | 具体哪些 utterance 出错、上下文 |
| 10 个 target words | 说话人、音频、切片外的其它域错误 |
| 8 条同域 Dev 参考文本 | urgent2024 的领域词表 / 真实错误句 |
| 错误类型标签 | confusion pair 的置信度、时间分布 |

因此 LLM 实际只看到「删词型错误 + 10 个功能词 + 8 条随机领域句子」，它能做的就是把功能词塞进通用口语句——这也是本轮 36 条文本几乎全是 `the/is/in/or/and` 通用句、且出现多组近义重复（movie/story/film）的直接原因。

若要提升针对性，最直接的改法是：

1. 往 `evidence` 里加入真实错误句片段与领域词表；
2. 把「结构多样性」变成规则校验，而不是只写在 prompt 里；
3. 保留 LLM 原始 response 以便审计与重放。

---

## 附录 A · run11 冻结的 36 条文本

| # | candidate | 文本 |
|---|---|---|
| 1 | prompt-001 | I think it is in the box or on the shelf. |
| 2 | prompt-003 | The cat is sleeping in the chair by the window. |
| 3 | prompt-004 | It is the end of the road for you and me. |
| 4 | prompt-006 | The book is on the table and it is mine. |
| 5 | prompt-008 | I think you and I are in the same boat. |
| 6 | prompt-010 | The teacher said you can sit in the front or back. |
| 7 | prompt-012 | It is important to tell the truth to your friends and family. |
| 8 | prompt-013 | I think it is time for you and me to talk. |
| 9 | prompt-014 | The box is in the corner of the room. |
| 10 | prompt-015 | Is it okay if I sit in the front or back. |
| 11 | prompt-016 | You can choose the red one or the blue one. |
| 12 | prompt-017 | I want to know if the train is on time. |
| 13 | prompt-018 | It is the duty of the guard to check the gate. |
| 14 | prompt-019 | You and I should go in or wait outside. |
| 15 | prompt-020 | The end of the movie is sad and slow. |
| 16 | prompt-021 | I think you are in the wrong line for tickets. |
| 17 | prompt-022 | It is kind of you to help me today. |
| 18 | prompt-023 | Do you want the soup or the salad for lunch. |
| 19 | prompt-024 | I am sure it is the best of both worlds. |
| 20 | prompt-025 | I think you and the team should meet in the hall. |
| 21 | prompt-026 | The box is on the shelf and it is not for you. |
| 22 | prompt-027 | You may take the bus or the train to work. |
| 23 | prompt-029 | The end of the story is sad and slow. |
| 24 | prompt-031 | The train is late and I need to call the office. |
| 25 | prompt-032 | For you, it is the best of both worlds. |
| 26 | prompt-033 | You and I can meet in the office or the cafe. |
| 27 | prompt-034 | It is true that you and the team are in town. |
| 28 | prompt-035 | The list of names is on the desk for you and me. |
| 29 | prompt-036 | I want you to put the book in the bag or box. |
| 30 | prompt-037 | I think you and the team should meet in the office. |
| 31 | prompt-039 | You and I can go in or wait outside. |
| 32 | prompt-040 | The end of the film is sad and slow. |
| 33 | prompt-043 | Do you want the soup or the salad for dinner. |
| 34 | prompt-044 | I am sure it is the best of all worlds. |
| 35 | prompt-045 | The box is on the table and it is not for you. |
| 36 | prompt-047 | I want to know if it is in the closet or not. |

## 附录 B · 被回环剔除的 12 条

| candidate | 文本 | 失败原因 |
|---|---|---|
| prompt-002 | You and I are going to the store for milk. | `loopback_word_accuracy` |
| prompt-005 | I want to know if you are in or out. | `loopback_duration_out_of_range` |
| prompt-007 | You should take the train or the bus to work. | `loopback_word_accuracy` |
| prompt-009 | It is one of the best days of my life. | `loopback_duration_out_of_range` |
| prompt-011 | I left the keys and the phone on the table for you. | `loopback_word_accuracy` |
| prompt-028 | I want to know if it is in the drawer or not. | `loopback_duration_out_of_range` |
| prompt-030 | It is nice of you to bring the cake for us. | `loopback_duration_out_of_range` |
| prompt-038 | It is the job of the guard to check the gate. | `loopback_word_accuracy` |
| prompt-041 | I think you are in the right line for tickets. | `loopback_duration_out_of_range` |
| prompt-042 | It is kind of you to help us today. | `loopback_duration_out_of_range` |
| prompt-046 | You may take the bus or the train to town. | `loopback_word_accuracy` |
| prompt-048 | It is nice of you to bring the cake for me. | `loopback_duration_out_of_range` |
