# TTS-ASR 数据生成 Agent 设计总结

## 1. 项目定位

本项目用于生成可复现、可审计、可控分布的 TTS 合成语音数据，服务于 ASR 训练。

输入包括数据集级策略和单条样本配置。系统依次完成文本编辑、文本校验、TTS 合成、音频增强和独立 ASR 验收，最后提交训练音频、权威文本和完整 manifest。

推荐把它设计成受控的 Agent Workflow，而不是无限循环的自由 ReAct Agent。Agent 负责选择和诊断，代码负责状态转移、预算、校验和产物提交。

## 2. 设计原则

### 模型负责决策，代码负责约束

模型可以决定有限的文本变换、TTS 参数、增强策略和失败诊断，但不能绕过验证、无限重试、无记录切换模型或覆盖历史产物。

### 阶段之间使用结构化产物

每个模块输出带 schema 的 artifact 或 report。下游模块只消费已经通过上游门禁的产物。

### Reference transcript 保持权威

辅助 ASR 用于验收和诊断，不能直接覆盖 reference transcript。困难样本可能正是训练数据需要覆盖的部分。

### 生成和验收分离

文本合理性、音频格式、信号质量和 ASR 可辨识性属于不同验证层。每一层都应有独立状态和失败原因。

### 数据集级目标高于单样本贪心质量

单条样本通过验收不代表数据集分布合理。系统需要维护时长、说话人、噪声、混响、音素、词汇和文本现象的覆盖情况。

## 3. 推荐架构

    DatasetPolicy
        |
        v
    DatasetController / SamplePlanner
        |
        v
    SampleSpec
        |
        v
    TextEditor
        |
        v
    TextVerifier
        |
        v
    TTSGenerator
        |
        v
    CleanAudioVerifier
        |
        v
    AugmentationEngine
        |
        v
    FinalASRVerifier
        |
        v
    DatasetCommitter
        |
        v
    Dataset Manifest / Quarantine

单条样本建议使用显式状态机：

    planned
      -> text_edited
      -> text_verified
      -> tts_generated
      -> clean_verified
      -> augmented
      -> final_verified
      -> committed

任意阶段都可能进入 retryable_failure、permanent_failure 或 quarantined。重试只允许发生在拥有该问题的阶段。

## 4. 数据模型

### DatasetPolicy

描述整个数据集的目标分布和运行边界：

- 语言、领域和文本来源
- 总样本数和各类配额
- 目标时长桶
- 说话人数量和比例
- SNR 分布、噪声类别和 RIR 分布
- TTS 模型、模型 revision 和声音池
- 文本难度、数字、日期、专名和口语现象
- 每阶段最大重试次数
- 接受、警告、拒绝和隔离阈值
- 随机种子和版本信息

### SampleSpec

描述一条样本的确定性计划：

- sample_id
- language 和 domain
- text_source
- tts_model 和 tts_model_revision
- speaker_id
- target_duration_range_sec
- noise_id、snr_db
- rir_id、rt60_sec
- random_seed

SampleSpec 必须可序列化、可 hash，并能重建同一条样本的处理配置。

### Artifact 和 Report

每个 artifact 至少记录：

- artifact ID 和文件路径
- 内容 hash
- 来源 artifact ID
- 生成模块和模块版本
- 输入 hash
- 生成参数
- 当前状态

每个 report 至少记录：

- status
- metrics
- warnings
- failure_codes
- input_hashes
- module_version
- created_at

建议的状态是 accepted、accepted_with_warning、rejected 和 quarantined。

## 5. 模块职责

### SamplePlanner

根据 DatasetPolicy 和当前数据集覆盖状态生成 SampleSpec。

它负责选择需要补齐的时长、噪声、说话人和文本现象桶，选择 TTS 模型、speaker、noise、RIR 和 seed，避免近重复文本和近重复音频，并记录目标覆盖桶。

它不负责直接生成音频，也不应修改已经提交的样本。

### TextEditor

TextEditor 不应是无约束的自由改写器。它应输出 original_text、edited_text、normalized_text、edit_operations、language 和 warnings。

建议支持的变换：

- 同义改写
- 数字、日期和金额变体
- 标点变化
- 专有名词替换
- 口语化表达
- 轻微不流利现象
- 目标词或目标音素注入
- 领域模板填充

每个变换都要记录原因和参数。文本编辑器不应负责最终音频时长控制。

### TextVerifier

TextVerifier 在 TTS 前检查：

- 文本非空、非重复、无非法字符
- 语言和领域符合策略
- 字符、词、音素长度在范围内
- 标点、数字、缩写和专名可被当前 TTS 处理
- 文本不会产生明显不可朗读结构
- 估计时长落入目标范围
- 文本满足目标词汇或音素覆盖

这里的时长只能是估计值，真实时长必须在 TTS 后重新测量。

### TTSGenerator

TTSGenerator 是确定性 artifact producer。除了音频，还要保存：

- text_hash
- model_id 和 model_revision
- speaker_id
- 采样参数和 seed
- 采样率、声道和实际时长
- 服务端响应摘要

TTS 失败时，只在 TTS 阶段执行有限重试，例如更换 seed、候选 speaker 或允许范围内的模型参数。不得无记录地切换后端。

### CleanAudioVerifier

检查未经增强的 TTS 音频：

- 文件可读
- 采样率、声道和格式正确
- 无空文件、NaN、Inf 和全静音
- 无明显削波、爆音和异常峰值
- 实际时长在策略范围内
- 语音占比合理
- 无异常长静音
- 未发生截断或重复片段

建议记录 estimated_duration、observed_duration、observed_speech_duration、speaking_rate、peak_db、clipping_ratio 和 silence_ratio。

### AugmentationEngine

增强计划必须显式记录 noise_id、noise_class、snr_db、rir_id、rt60_sec、gain_db、codec 和 augmentation_seed。

实现要求：

- SNR 根据实际语音和噪声能量计算
- RIR 和 RT60 可追溯
- 混响尾音导致的时长变化要重新检查
- clean audio 和 augmented audio 保留配对关系
- 加噪和混响操作可重复
- 输出保存增强前后的参数和 hash

### FinalASRVerifier

使用独立 ASR 或不同配置的 ASR 做后验验收，检查：

- WER、CER 或 token error rate
- 缺词、增词和重复词
- 数字、日期、专名和关键词保留情况
- 是否截断
- 时间戳覆盖是否合理
- 置信度和异常空白
- 增强后是否仍有基本可辨识性

ASR 结果应单独保存 reference_transcript、auxiliary_asr_transcript、normalized_reference 和 alignment_report。

辅助 ASR 是质量信号，不是新的权威标签。困难样本不能仅因为 WER 较高就全部删除，应结合噪声类型、语速、方言和数据集配额分层处理。

### DatasetCommitter

只有通过最终门禁的样本才能提交到训练集 manifest。提交时要写入 clean 和 augmented 音频路径、权威 transcript、所有输入和输出 hash、完整处理链路、质量报告和警告，并原子更新覆盖统计。

未通过的样本进入 quarantine，保留失败 artifact 和诊断信息。

## 6. 推荐模块接口

    TextEditor.edit(SampleSpec) -> TextArtifact
    TextVerifier.verify(TextArtifact, DatasetPolicy) -> TextReport
    TTSGenerator.synthesize(TextArtifact, SampleSpec) -> AudioArtifact
    CleanAudioVerifier.verify(AudioArtifact, DatasetPolicy) -> AudioReport
    AugmentationEngine.apply(AudioArtifact, SampleSpec) -> AugmentedArtifact
    FinalASRVerifier.compare(AugmentedArtifact, TextArtifact) -> ASRReport
    DatasetCommitter.commit(DatasetRecord) -> CommitReceipt

每个实现都应暴露模块 ID、版本、能力集合和配置 fingerprint。

## 7. Workflow 控制和失败处理

建议为每个样本维护：

- planned
- text_editing
- text_verifying
- tts_generating
- clean_verifying
- augmenting
- final_verifying
- committing
- committed
- quarantined
- failed

错误分类建议：

- configuration_error：策略或配置不合法，不重试
- text_contract_error：文本不满足约束，只在 TextEditor 阶段有限重试
- tts_service_error：TTS 服务或模型失败，只在 TTS 阶段有限重试
- clean_audio_error：音频信号异常，可重试 TTS 或隔离
- augmentation_error：增强参数或输入异常，只重试增强阶段
- asr_quality_error：辅助 ASR 偏差过大，根据分层策略处理
- dataset_balance_error：样本合格但不满足当前覆盖目标

每个阶段都需要明确 max_attempts。重试不能退款，历史 artifact 不能被覆盖，所有尝试都应写入 receipt。

## 8. 数据集级控制

DatasetController 需要计算：

- 总时长和时长桶分布
- speaker 分布
- 语言和领域分布
- 音素、字符和词汇覆盖
- 噪声类别和 SNR 分布
- RIR、RT60 和混响比例
- 文本变换类型分布
- 近重复文本和近重复音频
- TTS speaker 泄漏风险
- train、dev、test 的文本和 speaker 隔离
- 各阶段失败率、重试率和隔离率

SamplePlanner 应优先生成当前欠覆盖的桶，而不是持续选择最容易通过验收的样本。

## 9. MVP 范围

第一版建议只实现：

1. DatasetPolicy 和 SampleSpec
2. 有限文本变换和 TextVerifier
3. 一个 TTS backend
4. 基础音频格式和信号检查
5. 可复现的加噪和混响
6. 一个独立 ASR 验收器
7. manifest、hash、失败原因和重试记录
8. 基本时长、SNR、speaker 和噪声统计

暂时不要加入：

- 无限 Agent 循环
- 自动更换文本标签
- 多个 TTS 后端的复杂竞争选择
- 复杂的音质主观评分
- 自动修改已提交样本
- 依赖单一辅助 ASR 的硬过滤

## 10. 后续扩展路线

### 阶段一：稳定生产链

- 固定 artifact schema
- 增加失败样本 quarantine
- 增加 deterministic replay
- 增加小规模人工抽检

### 阶段二：可控 Agent 决策

- 根据 TextReport 选择有限文本变换
- 根据 AudioReport 选择 TTS 重试策略
- 根据 ASRReport 诊断失败类型
- 所有决策输出结构化 plan 和 reason

### 阶段三：数据集优化

- 引入覆盖率驱动的 SamplePlanner
- 进行 speaker、文本和噪声去重
- 支持多 TTS 后端的显式候选比较
- 对困难样本进行分层保留
- 为训练集、开发集和测试集增加隔离策略

## 11. 与 X·Edit 设计的借鉴关系

可以借鉴 X·Edit 的设计：

- 使用显式 workflow state，而不是隐式 Python 调用链
- 将 Planner、Executor、Verifier 和 ArtifactStore 分离
- 用 capability card 描述模块能力
- 用 typed artifact 和 typed report 传递结果
- 对计划、输入、证据和产物做 fingerprint
- 对失败返回明确 stage 和 failure code
- 为每次运行保存事件日志和 receipt
- 将 retry 和 revision 放在外层控制器

不建议直接照搬的部分：

- X·Edit 面向交互式语音编辑，包含复杂的说话人、时间线和局部 span 证据协议
- TTS-ASR 数据生成更重视数据集分布、可重复性和去重
- 数据生成需要 DatasetController，而不是只选择一条最终音频
- 辅助 ASR 结果只能作为验收信号，不能等价于编辑 workflow 中的感知证据

推荐的最终定位是：

> 一个以结构化样本计划为核心、以分阶段质量门禁为约束、以有限 Agent 决策为增强的数据生成工作流。

