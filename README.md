# TTS-ASR Data Agent

> **当前架构**：[V3 三层架构（Tier 1 / Tier 2 / Tier 3）](docs/design/TTS_ASR_Agent_Design_v3.md)。
> Tier 1 负责宏观诊断与实验控制，Tier 2 负责批次交付与异常升级，Tier 3 负责微观生产与双阶段验收。
> V3 之前的实现文档已归档至 [docs/archive/](docs/archive/)。

本仓库包含 V2.1 可运行流水线（`tts_asr_agent/` CLI）和面向 V3 三层架构的脚本（`scripts/run_round1_minimal.py`、`scripts/vc_tier2_worker.py`、`scripts/prepare_tier2_refs.py` 等）。冻结的 `BatchPlan` 仍可送入确定性流水线，生成干声、增强声、质量报告、manifest 和失败记录。

## 文档导航

| 文档 | 内容 |
|---|---|
| [V3 三层架构设计](docs/design/TTS_ASR_Agent_Design_v3.md) | 当前架构定稿（必读） |
| [合成数据策略](docs/design/TTS_ASR_Synthetic_Data_Strategy.md) | 数据配方、优先级与首轮实验矩阵 |
| [Tier 1 → Tier 2 Prompt 规划](docs/design/TIER1_TO_TIER2_PROMPT_PLANNING.md) | 证据打包、LLM 候选生成与回环验收 |
| [环境搭建与移植](SETUP.md) | 依赖、环境变量、上游数据与 LLM 配置 |
| [交接与当前状态](docs/operations/HANDOFF.md) | 最新运行状态、阻塞项与下一步 |
| [Round 1 报告](docs/operations/ROUND1_REPORT.md) | 首轮端到端实验复盘 |
| [文档总索引](docs/README.md) · [历史归档](docs/archive/README.md) | 全部文档与旧版设计 |

## 安装与移植

本仓库不包含 `outputs/`、模型权重和上游 RSI 数据。新环境按以下步骤准备：

```bash
pip install -e .
cp configs/local.env.example configs/local.env   # 填入 RSI / dots.tts / 数据路径
set -a; . configs/local.env; set +a
```

所有脚本通过 `RSI_ROOT`、`RSI_MODELS_ROOT`、`RSI_CODE_ROOT`、`RSI_DATA_ROOT`、`DOTS_REPO`
等环境变量定位资源。完整变量表、上游数据清单与 LLM 规划器配置见 [`SETUP.md`](SETUP.md)。

## 预检和 dots.tts 干声

在项目目录运行以下命令。本地 `../dots-tts` 需要已按其 `DEPLOYMENT.md` 安装推理环境和权重。

```bash
python3 -m tts_asr_agent examples/dots_clean.json --preflight
python3 -m tts_asr_agent examples/dots_clean.json --clean-only
```

所有 CLI 模式都返回 `run_id` 和 `run_dir`；每次运行的产物保存在 `<output_root>/runs/<run_id>/`，不会覆盖之前的运行。`ledger.sqlite3` 是提交记录的权威来源，`manifest.jsonl` 由它导出。

`--preflight` 输出解析过的样本、实际 TTS 输入、训练标签、素材 hash 和失败码。存在无效样本时返回 `2`。批次 ID、变体 ID 重复和跨划分冲突这类结构错误会中止批次。进入生成模式时会再次执行相同检查，预检拒绝的样本进入隔离记录。

`--clean-only` 使用本地 `dots.tts-base`，校验生成的 WAV 并输出干声、`preflight.json` 和 `attempts/` 报告。此模式在干声信号质检后结束。生成模式可用 `--output-root` 指定产物目录。

真实合成使用 `type: dots-tts` 并要求 PyTorch 可见 GPU。运行在 K100 上时，`DOTS_TTS_PYTHON` 指向部署文档中的 K100 Python 环境。GPU 不可用时，合成入口在加载权重前报错。`--preflight` 可在 CPU 上运行。

- 静态计划由人工配置。预检检查批次、数据划分、引用素材和模型版本，并使用 `ConditionProfile` 补齐 SNR、RIR ID 和 RT60。素材路径相对于配置文件，参考音频、噪声和 RIR 当前使用 PCM16 WAV。参考转写可与参考音频一起传给 dots.tts。
- 英语 USD 金额支持整数和分。使用 `semantic_spec.sentence_template` 的 `{amount}` 槽位可以生成对应的读法和标签。手工填写时同样校验金额、读法和句子内容。
- 同批按文本族、来源、说话人、文本和参考音频做跨划分冲突检查。真实评测数据需要在编制计划时从素材来源中隔离。
## 音频增强

在运行管线 CLI 的 Python 环境中安装 RIR 增强依赖。

```bash
python3 -m pip install '.[augment]'
```

在样本配置中填写 `rir_path` 和可选的 `rir_id`，完整模式会用 `audiomentations.ApplyImpulseResponse` 卷积指定的 RIR。默认保持原音频时长。设置 `rir_keep_tail: true` 可保留混响尾音，输出仍需通过样本的时长限制。RIR 的衰减由脉冲响应素材决定，配置中的 `rt60_sec` 可用于条件记录。单独填写 `rt60_sec` 会使用原有的延迟回声模拟。

加噪可同时配置 `noise_path`、`snr_db` 和 `augmentation_seed`。管线先混响再加噪，以 20 ms 帧的 RMS 识别活动段，在相同帧上计算语音和噪声的 SNR。记录的 SNR 对应混合写盘前的两个信号分量。增强报告含素材哈希、种子、噪声偏移、目标 SNR 和实际混合 SNR，可在 `attempts/` 中查看。增强在 CPU 上执行，真实 TTS 合成要求 GPU。

## 运行 demo

```bash
cd tts-asr-data-agent
python3 -m tts_asr_agent.cli examples/demo_config.json --allow-mock-commit
```

该开关仅用于本地测试；生产提交默认拒绝 mock 或未声明身份的后端。成功后，`demo_output/manifest.jsonl` 是测试清单，`demo_output/runs/<run_id>/clean/` 保存干声，`demo_output/runs/<run_id>/augmented/` 保存增强声，`demo_output/runs/<run_id>/attempts/` 保存每个阶段的记录。命令返回码为 `0` 表示全部样本提交，返回码为 `2` 表示有样本未完成（包括隔离、待复核或基础设施失败）。

## 当前实现

- `DatasetPolicy`、`ConditionProfile`、`SemanticSpec`、`SampleSpec`、`BatchPlan` 和结构化 report
- 显式文本预检、TTS、干声验收、增强、独立 ASR 验收和提交状态
- 每阶段有限重试，保留 attempt、输入 hash、模块版本、参数和失败码
- 标准库实现的 mock TTS、PCM16 WAV 读写、确定性混响和按实际能量计算的 SNR
- `manifest.jsonl`、`quarantine.jsonl`、`review_required.jsonl` 和批次摘要

`MockTTSBackend` 与 `MockASRBackend` 仅用于跑通流程。接入真实系统时，实现 `TTSBackend.synthesize` 和 `ASRBackend.transcribe`，然后在 `PipelineRunner` 中注入 backend。真实 ASR 结果只能作为验收证据，不能覆盖 `training_transcript`。

完整流水线的验收 ASR 可以在配置文件根部声明为命令后端。

```json
{
  "asr_backend": {
    "type": "command",
    "command": ["my-asr-wrapper"],
    "timeout_sec": 120.0
  }
}
```

TTS/ASR 基础设施错误（如超时或命令异常退出）独立重试；`policy.max_infra_attempts` 默认每阶段 2 次。耗尽后记录 `infra_failed` 到 `infra_failures.jsonl`，不作为内容质量问题隔离。

ASR 命令最后收到 WAV 路径，并须将一条转写写到 stdout。dots.tts 当前 CLI 产生的采样率如果与 policy 不同，pipeline 会在干声验收前做线性重采样并记录来源采样率。

## ASR 等价语义验收

ASR 验收使用固定 commit `c4696193a333f7948cb113dc93bb54f661bd9a0b` 的 Hugging Face OpenASR leaderboard `EnglishTextNormalizer`。它覆盖该评测实现中的英美拼写、数字、缩写、标点和非语音标记归一化。报告同时保留原始 ASR 输出、原始 WER/CER（`raw_wer`、`raw_cer`）、基础归一化全文和 OpenASR 版本。只有 OpenASR 归一化后的完整文本一致时才放行，低 WER 本身不会自动放行。

金额、日期、编号和专名等 `SemanticSpec.critical_span` 仍会在归一化结果中单独检查。这样全文归一化不会把关键实体的错误读法当作等价结果。生产环境可安装完整依赖 `python3 -m pip install '.[asr-normalizer]'`，当前英文路径在缺少可选 `regex` 包时仍可运行标准英文 normalizer。

报告中的 `semantic_exact_match`、`critical_span_match`、`canonical_word_accuracy` 和 `equivalence_applied` 记录验收结论。

ASR 还使用分阶段词准确率门禁。干声最低准确率默认为 95%，增强声最低准确率默认为 80%。准确率使用 OpenASR 归一化后的词序列计算。低于门槛的样本进入隔离，达到门槛但全文仍有差异的样本进入复核，全文一致且关键片段一致的样本自动提交。`DatasetPolicy.clean_asr_min_word_accuracy` 和 `DatasetPolicy.augmented_asr_min_word_accuracy` 可以覆盖默认值。

生产续跑需保留生成 WAV 同目录下与其内容哈希绑定的 `.provenance.json` 文件。已有干声可以通过 `PipelineRunner.resume_from_clean` 续跑。该入口重新执行干声 ASR，之后执行加噪、增强检查、最终 ASR 和 manifest 提交，不会重新调用 TTS，也不会覆盖原干声。

## 逐样本声学条件采样

场景 planner 会在冻结计划时为每条 `SampleSpec` 物化独立的说话人、参考音频、噪声、SNR 和 RIR。`batch_plan.condition_profile_ids` 可以列出多个条件 profile，程序按 `policy.random_seed` 洗牌后轮转选择 profile。profile 可以使用 `target_snr_db_range` 和 `rt60_sec_range`，每条样本会记录实际采样值。

说话人和素材候选池配置在 `planner.sample_pools` 中。支持 `references`、`noises` 和 `rirs`，每个候选项包含对应的 `SampleSpec` 字段。候选池同样使用固定随机种子洗牌后轮转，保证重放得到相同配置并让足够大的批次覆盖候选项。LLM 只生成文本，声学条件由程序物化并写入 `planned_config.json` 和 `planner_receipt.json`。

```json
{
  "batch_plan": {
    "condition_profile_ids": ["light-noise", "moderate-noise"],
    "scenario": "Quarterly earnings call statements"
  },
  "condition_profiles": [
    {"profile_id": "light-noise", "error_signature": "background", "noise_class": "office", "target_snr_db_range": [12, 18]},
    {"profile_id": "moderate-noise", "error_signature": "background", "noise_class": "room", "target_snr_db_range": [4, 10]}
  ],
  "planner": {
    "sample_pools": {
      "references": [{"speaker_id": "speaker-a", "reference_audio": "ref-a.wav", "reference_transcript": "Reference text."}],
      "noises": [{"noise_id": "office-a", "noise_path": "office-a.wav"}],
      "rirs": [{"rir_id": "room-a", "rir_path": "room-a.wav"}]
    }
  }
}
```

冻结后每个样本自身包含 `condition_profile_id`、`speaker_id`、`reference_audio`、`noise_path`、`snr_db`、`rir_path` 和 `rt60_sec`，后续 pipeline 不再依赖批级默认条件。

## 阶段边界

CLI 支持两种输入。配置已经列出 `samples` 时，直接执行冻结的计划。配置提供 `batch_plan.scenario` 和 `planner` 时，先请 LLM 生成文本，再由程序生成样本 ID、绑定素材和声学条件并执行预检。当前场景由调用方指定，真实 ASR 错误驱动的选样和训练反馈待接入。

### 用 DeepSeek API 规划商业会议样本

`examples/meeting_plan.json` 使用OpenAI 兼容中转站的 `deepseek-flash` 规划一条英语会议发言。参考声音来自 YodasSpeakerPool，背景使用 20 dB SNR 的合成白噪声。`api_key_file` 指向仓库外的 key 文件，key 不会写入 receipt、冻结配置或日志。Planner 通过 OpenAI 兼容的 `/chat/completions` 接口接收 `messages`，并要求返回 `{"samples":[{"text":"..."}]}`。也可以继续使用 `type: command` 的本地模型适配器。

```bash
python3 -m tts_asr_agent examples/meeting_plan.json --plan-only
# Set run_id to the value printed above, then replay on the GPU node.
python3 -m tts_asr_agent "outputs/meeting-llm/runs/$run_id/planned_config.json"
```

第一条命令输出 `planner_receipt.json` 和通过预检的 `planned_config.json`。重放冻结配置时直接进入现有执行流程，依次运行 GPU 合成、干声信号检查、干声 ASR、加噪、增强信号检查和增强后 ASR。也可以在 GPU 节点直接运行场景配置，让同一次命令完成规划和执行。
