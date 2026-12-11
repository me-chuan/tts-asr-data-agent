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

实现：[`prompt_planner.py:144`](tts_asr_agent/prompt_planner.py)

| 项 | 内容 |
|---|---|
| 输入 | snapshot、`slice_id`、Dev manifest |
| 输出 | `evidence` dict，`sha256 = 1c3b349b…` |

```json
{
  "language": "en",
  "domain": "urgent2024",
  "target_slice_id": "urgent2024:unknown-unknown:2",
  "error_type": "minimal_pair_or_numeric",
  "slice_stats": {"samples": 169, "speaker_count": 169,
                  "reference_words": 3078, "word_errors": 431,
                  "wer": 0.14002599090318388},
  "confusion_pairs": [
    {"reference_token": "and", "hypothesis_token": "_eps", "count": 13, "speaker_count": 12},
    {"reference_token": "the", "hypothesis_token": "_eps", "count": 12, "speaker_count": 11},
    "... 共 10 对 ..."
  ],
  "target_words": ["and", "the", "is", "it", "i", "of", "to", "you", "in", "or"],
  "reference_texts": [
    "The Sunbury generating plant consisted of …",
    "sucking the life out of Intel and are …",
    "... 共 8 条 ..."
  ]
}
```

需要注意的两点：

- `reference_texts` **不是** Tier 1 错误切片里的句子，而是从 **Dev manifest 中同域（urgent2024）等距抽样**的 4–30 词句子（`_reference_texts`）。
- confusion pair 的 token 会先过 `spoken_number()`，`15 → fifteen`，保证后续文本覆盖词一致。

### Step 2 · 构造 LLM 请求 `_request`（非 LLM）

实现：[`prompt_planner.py:247`](tts_asr_agent/prompt_planner.py)

输入：`evidence` + `count=12` +（第 2 批起）`already_generated` +（仅重试时）`previous_violations`。

**System prompt（原文，固定）**：

```
You write short English utterances for text-to-speech training data. Return only
JSON of this shape: {"candidates":[{"text":"...","target_phenomenon":
"minimal_pair_confusion","covered_words":["and","the"],"intent":"..."}]}. Rules:
6-12 words; natural single-speaker speech; each candidate must naturally contain
the requested target words; write numbers as spoken words (fifteen, not 15); end
every candidate with a period and use only letters, spaces, commas, apostrophes
and periods; no digits, underscores, other symbols, markdown, speaker labels,
stage directions, or background-sound descriptions; every candidate must be
unique and structurally varied.
```

**User message（第 1 批，原文）**：

```json
{
 "language": "en",
 "domain": "urgent2024",
 "target_slice_id": "urgent2024:unknown-unknown:2",
 "error_type": "minimal_pair_or_numeric",
 "slice_stats": {"samples": 169, "speaker_count": 169, "reference_words": 3078,
                 "word_errors": 431, "wer": 0.14002599090318388},
 "confusion_pairs": ["... 同 Step 1 ..."],
 "target_words": ["and", "the", "is", "it", "i", "of", "to", "you", "in", "or"],
 "reference_texts": ["... 同 Step 1 ..."],
 "count": 12,
 "constraints": {"min_words": 6, "max_words": 12,
                 "single_speaker": true, "no_digits": true}
}
```

输出：请求体 + `prompt_hash`。四个批次的 hash 可精确复现：

| 批次 | 差异 | prompt_hash |
|---|---|---|
| 1 | 无 | `18a35511032b…` |
| 2 | `already_generated` = 前 12 句，`count=12` | `eed437632d1e…` |
| 3 | `already_generated` = 最近 20 句，`count=12` | `efaa1481188a…` |
| 4 | 同上 | `6991d8303c2c…` |

模型参数：`temperature=0.0`、`max_tokens=4096`、`timeout=180s`（`outputs/prompt_planner.json`）。

### Step 3 · LLM 调用（唯一的 LLM 环节）

| 项 | 内容 |
|---|---|
| 输入 | 上述 system + user，4 次 HTTP POST |
| 原始输出 | **未落盘**——只保存了解析后的候选，没有保存模型原始 response |
| 解析后输出（第 1 批） | 12 条结构化候选 |

第 1 批解析结果：

| candidate | text | covered_words | intent |
|---|---|---|---|
| prompt-001 | I think it is in the box or on the shelf. | i, it, is, in, the, or | practice clear function words in a location sentence |
| prompt-002 | You and I are going to the store for milk. | you, and, i, to, the | practice connected speech with common function words |
| prompt-003 | The cat is sleeping in the chair by the window. | the, is, in | practice articles and prepositions |
| prompt-004 | It is the end of the road for you and me. | it, is, the, of, you, and | practice short function words |
| prompt-005 | I want to know if you are in or out. | i, to, you, in, or | practice clarity for deletion-prone words |
| prompt-006 | The book is on the table and it is mine. | the, is, and, it | practice repeated function words |
| prompt-007 | You should take the train or the bus to work. | you, the, or, to | practice alternatives |
| prompt-008 | I think you and I are in the same boat. | i, you, and, in, the | practice pronoun and preposition clarity |
| prompt-009 | It is one of the best days of my life. | it, is, of, the | practice function words in an expression |
| prompt-010 | The teacher said you can sit in the front or back. | the, you, in, or | practice articles and prepositions |
| prompt-011 | I left the keys and the phone on the table for you. | i, the, and, you | practice connected function words |
| prompt-012 | It is important to tell the truth to your friends and family. | it, is, to, the, and | practice clear small words |

后续 3 批结构完全相同，只是 `already_generated` 变长；4 批各返回 12 条，合计 48 条。

### Step 4 · 规则校验（非 LLM）

实现：[`prompt_planner.py:431`](tts_asr_agent/prompt_planner.py)

| 检查项 | 失败码 |
|---|---|
| `6 ≤ 词数 ≤ 12` | `word_count_out_of_range` |
| 字符集仅 `A-Za-z ,.'`，无数字/下划线 | `invalid_characters` / `digits_or_underscore` |
| `covered_words` 必须真实出现在句中 | `covered_word_missing` |
| `target_words` 并集覆盖 | `target_coverage_missing` |
| `normalize_text` 后去重 | `duplicate_utterance` |
| 复用 `TextEditor` / `TextVerifier` 生产钩子 | `text_verifier_rejected` |

输出：`accepted[]` + `rejected[{candidate_id, failures}]`。

### Step 5 · TTS/ASR 回环（非文本 LLM）

实现：[`prompt_planner.py:483`](tts_asr_agent/prompt_planner.py)

| 项 | 内容 |
|---|---|
| 输入 | 48 条候选文本，多音色 dots.tts 合成，faster-whisper 转写 |
| 门槛 | `word_accuracy ≥ 0.95`、`2s ≤ duration ≤ 15s` |
| 输出 | 每条附 `audio_path / audio_sha256 / asr_transcript / word_accuracy / duration_sec / voice` |
| 本轮结果 | 48 → **36**；剔除 5 条准确率、7 条时长 |

### Step 6 · 冻结进 plan（非 LLM）

实现：[`prompt_planner.py:512`](tts_asr_agent/prompt_planner.py)

输出 `prompt_plan`，包含可复现链：

```
evidence_sha256 = 1c3b349b…
planner = {kind: api, model: deepseek-flash, revision: api-fusion-2026-11-24,
           prompt_hashes: [4 个], calls: 4, batch_size: 12}
candidates[36] = {text, covered_words, intent, sha256,
                  planner_model, planner_revision, prompt_hash,
                  loopback: {audio_sha256, word_accuracy, duration_sec, voice}}
plan_sha256 = 83253f7019f0…   ← run11
```

### Step 7 · Tier 2 worker 消费（无 LLM）

实现：[`scripts/vc_tier2_worker.py:374`](scripts/vc_tier2_worker.py)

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
