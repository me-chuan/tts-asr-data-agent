# TTS-ASR Data Agent 生成架构

这个 Agent 把一个指定场景变成可供 ASR 监督微调的「音频、训练转写」对。**调用方决定生成目标，DeepSeek 生成台词，Python 生成逐样本配置，`PipelineRunner` 控制合成、验收和提交。** 一轮执行的终点是训练清单。用目标 ASR 的真实错误选择下一批场景，以及根据微调效果调整配额，属于设计中的实验控制器。

![生成架构。上方是从场景到冻结计划的批次规划，下方是从预检到提交的逐样本执行，右侧显示干声模式出口和两次 ASR 的复核、隔离分支。](../../assets/generation-architecture.png)

## 谁决定一条样本长什么样

| 决策 | 负责方 | 传给下游的内容 |
| --- | --- | --- |
| 一批生成什么 | 调用方填写 `DatasetPolicy`、`BatchPlan` 和 `ConditionProfile` | 场景、语言、领域、目标条数、时长、候选声学条件和验收阈值。一个 profile 可以指定 SNR、RT60 的固定值或范围。 |
| 说哪句话 | `plan_samples` 调用文本模型。财报配置使用OpenAI 兼容中转 API 的 `deepseek-flash` | 一次批量请求带上场景、条数、时长和条件描述。模型只返回 `{"samples":[{"text":"…"}]}`。程序检查条数、字段、空文本、长度和批内重复。 |
| 谁来说、加什么背景 | 同一个 planner 中的 Python 代码 | 用 `policy.random_seed` 将候选 profile 和素材池洗牌，再按样本序号轮转。参考音频、参考转写和说话人配套选择。SNR、RT60 在所属 profile 范围内逐条采样。清洁条件跳过加噪。 |
| 哪些参数成为执行依据 | `SampleSpec` 与冻结计划 | 每条绑定 ID、TTS 输入、训练转写、参考素材、噪声、适用的 RIR 路径或 RT60、增强种子等。整批预检通过后，`planned_config.json` 保存可重放配置，`planner_receipt.json` 保存模型输入输出、种子和逐条选择。 |

场景规划当前支持普通语句。它把同一句文本写入 `tts_input` 和 `training_transcript`。手工配置的样本也可直接进入流水线，例如用英文 USD 金额模板分别生成 TTS 的口语读法和训练标签的书面金额。冻结配置已有 `samples`，重放时直接进入执行预检。[规划实现](../../tts_asr_agent/planner.py) · [数据结构](../../tts_asr_agent/models.py) · [配置入口](../../tts_asr_agent/cli.py)

## 一条样本如何执行

| 阶段 | 实际操作 | 通过后得到什么 |
| --- | --- | --- |
| 预检与文本编辑 | `prepare_batch` 检查 ID、批内跨划分冲突、后端版本、条件范围、素材可读性并记录哈希。`TextEditor` 准备合成文本和训练标签，`TextVerifier` 检查二者的一致性，按词数或字符数粗估时长。 | `PreparedSample`，含解析后的配置、`TextArtifact` 与预检报告。实际音频时长在合成后再测。 |
| TTS 与干声信号质检 | `DotsTTSBackend` 调用 `dots.tts-base`，传入文本、种子及已配置的参考音频和参考转写，强制使用 GPU。必要时重采样，再检查 WAV 采样率、实测时长、RMS、削波和静音比例。 | 干声 WAV 和信号报告。`--clean-only` 在这里返回 `clean_verified`。 |
| 干声内容验收 | 完整模式调用独立 ASR 转写干声，按下表与训练标签核对。财报批使用 `faster-whisper-tiny.en`，同一验收后端也用于增强声。 | 只有放行的干声进入增强，便于将合成时已经出现的转写差异定位到干声阶段。 |
| 增强与信号复验 | 先按配置混响，再加噪。有 `rir_path` 时使用可选依赖 `audiomentations.ApplyImpulseResponse` 做卷积，只有 `rt60_sec` 时使用内置延迟回声。有噪声素材时按活动语音帧的 RMS 混到目标 SNR，检查信号指标和 SNR 容差。 | 增强 WAV、素材哈希、增强种子、噪声偏移及混合时测得的 SNR。清洁 profile 也经增强输出与复验流程。 |
| 增强声内容验收与提交 | 独立 ASR 转写增强 WAV，使用增强阶段门槛。放行后 `DatasetCommitter` 按样本 ID 和变体 ID 去重写入。 | `manifest.jsonl` 的 `audio` 指向增强输出，`clean_audio` 指向对应干声，`training_transcript` 来自文本阶段。ASR 转写保存在验收报告中。 |

TTS 和增强各自有有限次数的重试。信号质检失败可触发对应阶段重试，次数耗尽则隔离。两次 ASR 在各自阶段各判一次，复核和隔离都会终止该样本本次执行。批次结构冲突可直接中止整批。已有干声可以通过 Python 入口 `PipelineRunner.resume_from_clean` 续跑，从预检、现有 WAV 的信号检查和干声 ASR 开始。[编排与提交](../../tts_asr_agent/pipeline.py) · [预检](../../tts_asr_agent/preflight.py) · [文本](../../tts_asr_agent/text.py) · [后端](../../tts_asr_agent/backends.py) · [增强](../../tts_asr_agent/audio.py)

### 两次 ASR 怎样判定

当前英文链路使用固定版本的 OpenASR `EnglishTextNormalizer` 归一化训练转写和识别结果，再用词级编辑距离计算 `max(0, 1 − WER)`。默认门槛分别是干声 **95%**、增强声 **80%**，都可由 `DatasetPolicy` 覆盖。下表按优先级从上往下判定。

| 归一化后的比较结果 | 干声阶段 | 增强声阶段 |
| --- | --- | --- |
| 已配置的 `critical_span` 未在识别结果中完整出现，或词准确率低于该阶段门槛 | 隔离 | 隔离 |
| 达到门槛，关键片段检查通过，全文仍有词差异 | 待复核 | 待复核 |
| 全文一致，关键片段检查通过或未配置 | 放行到增强 | 写入训练清单 |

例如，20 个归一化参考词里错 1 个，词准确率为 95%。若关键片段检查通过，这条干声正好达到门槛，进入复核。只有归一化后全文一致才会自动放行。英语拼写和数字等价形式由 normalizer 处理。两次验收均保留原始识别文本、归一化文本和评分。[验收实现](../../tts_asr_agent/verifiers.py) · [OpenASR 版本](../../tts_asr_agent/asr_normalizer.py)

## 财报会议批次实例

`Earnings22-Cleaned-AA-chunked` 是这批数据对齐的目标场景。批次记录显示当时未找到本地原始数据，60 句均由 DeepSeek 按财报会议场景生成。计划覆盖 6 名说话人，每人 10 条，清洁、轻噪、中噪各 20 条。轻噪目标为 15–22 dB，中噪为 8–14 dB。该批配置使用延迟回声，金融术语由场景提示词引入，逐条 `critical_span` 为空。[场景配置](../../examples/earnings22_sft_60_varied.json) · [实际冻结计划](../../outputs/earnings22-sft-60-varied/planned_config.json)

以 `planned-0001-492f752741c2` 为例，程序选中说话人 `DhJxs9ebjgu`、轻噪 profile、`office-white` 噪声、20.436 dB SNR 和 0.125 秒 RT60。独立 ASR 对干声的归一化转写与标签一致，增强报告记录的混合 SNR 也达到 20.436 dB。增强后 ASR 将标签中的 *core segments* 识别为 *quarter segments*，这条样本进入最终复核。两份 ASR 报告可以分别查看。[该样本的完整阶段记录](../../outputs/earnings22-sft-60-varied-parallel/chunks/chunk-01/attempts/planned-0001-492f752741c2.json)

该批按当时的验收规则执行，10 个分片共提交 39 条、待复核 21 条，其中 14 条停在干声 ASR、7 条停在增强声 ASR。当前 95% / 80% 规则发布后，这份历史统计尚未重判。[分片脚本](../../scripts/split_frozen_plan.py) · [批次汇总](../../outputs/earnings22-sft-60-varied-parallel/run_summary.json)

## 去哪里查结果

| 想查什么 | 相对于对应运行输出目录的位置 |
| --- | --- |
| LLM 实际生成了什么；每条用了哪组素材与参数 | 规划输出目录的 `planner_receipt.json` 和 `planned_config.json` |
| 某条在哪个环节停止，识别成什么，有哪些音频可听 | 执行输出目录的 `attempts/<variant_id>.json`，包含阶段结果、失败码和已生成的音频路径 |
| 哪些样本可入训，哪些需要听审或已被隔离 | `manifest.jsonl`、`review_required.jsonl`、`quarantine.jsonl`。对应清单在写入记录时创建 |
| 整批预检与计数 | 普通执行目录的 `preflight.json`、`batch_summaries.jsonl`。财报并行批另有顶层 `run_summary.json`，逐条报告在 `chunks/chunk-*/attempts/` |

目前复核清单供人工听审，执行器的输出止于提交、复核或隔离。真实诊断集上的错误聚类、按错误选择样本、训练与评估、依据效果开启下一轮，见后续设计。[V2 设计计划](TTS_ASR_Agent_Design_v2.md)
