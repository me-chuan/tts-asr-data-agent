# Round 1 联调交接文档（HANDOFF）

> 更新时间：2026-12-10 13:15 (+08:00)  
> 仓库路径：`<TTT_ROOT>`  
> 当前分支 / HEAD：`master` @ `1380abf`（工作区除本文件与 `ROUND1_REPORT.md` 外干净；最近全量测试 **325 tests: 324 passed, 1 skipped, 0 failures, 0 errors**）
>
> **最新状态（12-10 13:15）**：`run11` 已用新的 planner 链路完整执行 Hook 1 → Hook 2 → SFT → 74k Dev，结果为 **`rolled_back`**：目标域 `urgent2024` **7.3076% → 7.4140%（+0.1064 pp，显著变差，CI [−0.200, −0.023] pp）**；通用域无回归，Base 保留。Tier 2 链路（LLM planner → 规则校验 → 回环 → 冻结）、12 音色、必选增强与真实 RIR 均已验证。下一轮必须使用目标域真实锚点并提高目标域占比。详见 5.8 / 5.9。

---

## 1. 当前任务目标

- **总体目标**：基于 V3.1 三层架构（Phase 0 → Phase 3 及轻量级 Tier 交接 Hook 已全部完成并独立审查 `PASS`），围绕目标模型 **`Qwen3-ASR-1.7B`**（权重 `<MODELS_ROOT>/Qwen3-ASR-1.7B`，联动仓 `<RSI_ROOT>`）跑通 **Round 1 极简全链路真实联调**：
  `Tier 1 74k 诊断 → Hook 1 审批 → VC Tier 2 造数据与导出 → Hook 2 审批 → VC Qwen3 SFT 训一次 → Hook 3 → VC 74k Dev 评测与对比 → Hook 4`
- **已确认联调边界**：
  - **算力全部走 VC 集群提交**（`--partition pdgpu-k100 --project asr-data`），不占用本机共享 DCU。
  - **Dev / Test 口径**：开发期诊断与选模使用 **SURE 官方 74,617 条过滤版 Dev**（`RSI-sure-tagger-base/runs/openasr_rsi_upstream_train_v1/data/dev.jsonl`，SHA-256 `abc223cdad3a0a10f9853895b511e1d5c52c67f71272af43dcb91b0a07f27690`，复用已缓存 Base 解码 `predictions.jsonl.gz` SHA-256 `1913e4d278c12c3899d55cbf7ca8708f63c2873bf4346148fb81e164d50d1415` 与 K=12 聚类 `dev_assignments.jsonl`）；全量 75,443 条测试集（`audit_manifest.jsonl`，Qwen3 Base Macro `4.9459%` / Micro `4.0900%`）严锁仅作最终一次性评测。
- **当前进度**：
  - **Hook 1 已完成并通过审批**：9 域 74k Dev 基线精确对齐官方坐标（Macro `4.512%` / Micro `3.885%`，1,648,771 参考词）；已将生产默认 `min_slice_support` 提至 `50`，锁定主力高错切片 **`urgent2024:unknown-unknown:2`**（169 条，Base WER `14.00%`，目标合成 **36 条** + **≥60%** 真实 GT 锚点）。
  - **当前停在 Tier 2 VC 造数据收口前**：`run7` 已在 K100 VC 容器内实跑产出首条真实 Dots.TTS 音频（48 kHz / 11.36 s），但实跑日志暴露 2 处脚本问题需修后重提 `run8`，同时外部执行器 `gpt-astra` 触发上游风控等待恢复。

---

## 2. 已修改与新增的文件列表

### 2.1 Phase 3 核心框架与轻量级 Tier 交接 Hook（`e25bf4d` .. `5f76de8`）
- `tts_asr_agent/diagnostics.py`、`tests/test_diagnostics.py` — G-1 `DiagnosticJoiner` 与 Tier 1 只读诊断查询工具
- `tts_asr_agent/experiment.py`、`tests/test_experiment.py` — SQLite `ExperimentLedger`、轮次状态机、`RoundPlanGuardrail`、配对聚类 Bootstrap、规则与受限 LLM 调度器
- `tts_asr_agent/rsi_bridge.py`、`tts_asr_agent/exporters.py`、`tests/test_rsi_bridge.py` — G-3 `OpenASREvalRunner`、`Qwen3TrainRunner`、`ExperimentOrchestrator`、9 域 OpenASR 计分
- `tts_asr_agent/editors.py`、`tts_asr_agent/pipeline.py`、`tts_asr_agent/ledger.py`、`tts_asr_agent/models.py`、`tts_asr_agent/config.py`、`tests/test_editors.py` — 可选 `dots.tts.edit` clean-branch 算子与强制 Axis 1 重验
- `tts_asr_agent/handoffs.py`、`tests/test_handoffs.py` — 4 阶段交接报告（`01_tier1_to_tier2` ~ `04_round_summary`）、`observe`/`gate` 双模式、`dir_fd` 原子写入
- `tts_asr_agent/__init__.py` — 统一导出上述公共 API

### 2.2 Round 1 极简联调脚本、VC 包装与排雷修复（`dd9a981` .. `5394763`）
- `tts_asr_agent/diagnostics.py`、`tts_asr_agent/rsi_bridge.py` — 新增 `OFFICIAL_SURE_DEV74K_SHA256` 显式校验放行；修复 Earnings22 重复父参考稿只计一次
- `tts_asr_agent/preflight.py`、`tts_asr_agent/split_registry.py`、`tests/test_split_registry.py` — 24 kHz 参考音频允许 `soxr HQ` 重采样；`import_holdout_manifest` 支持预加载 `test_metadata.jsonl` 的 `pcm_sha256`
- `scripts/wrappers/vc_common.sh` — 代理剥离、`pdgpu-k100` 提交/轮询/超时清理与共享目录挂载校验
- `scripts/wrappers/vc_dots_synth.sh` — 1×K100 DCU 合成包装（官方 Dots 镜像 `<REGISTRY>/hpc/ai_asr-fireredaudio-torch211-py310:v1`，`12 CPU / 64G / 1 GPU`）
- `scripts/wrappers/vc_qwen3_train.sh` — 4×K100 DCU SFT 包装（`dtk26.04-py3.11`，`--save_strategy epoch`，同时写入 `<ckpt>/TRAINING_COMPLETE.json` 与 `<output-dir>/TRAINING_COMPLETE.json`）
- `scripts/wrappers/vc_qwen3_eval.sh`、`scripts/wrappers/convert_rsi_eval_predictions.py` — 74k Dev 评测包装（Base 校验 SHA-256 走本地缓存零耗卡，Candidate 走 VC 多卡解码，按魔数识别 gzip 分片）
- `scripts/vc_tier2_worker.py` — VC 容器内 Tier 2 合成/校验/真 GT 锚点混配/导出/盲审包 Worker
- `scripts/run_round1_minimal.py` — 分阶段联调入口（`--stage hook1|hook2|train_and_eval`、`--reuse-snapshot`、`--min-slice-support 50`、`round1_plan.json` 摘要绑定）
- `tests/test_round1_wrappers.py` — 15 项离线与 Dry-Run 回归测试

### 2.3 共享盘运行时资产（`outputs/`，已 gitignore，可直接复用）
- `outputs/_shared_verifier/{faster-whisper-tiny.en,whisper-env}` — 从登录节点 `/tmp` 迁至共享盘的 CPU Whisper 校验器与环境
- `outputs/round1_minimal_v2/diagnostic_snapshot.json` — 已算好的全量 74,617 条 74k Dev 诊断快照（`--reuse-snapshot` 2 秒复用）
- `outputs/round1_minimal_run7/tier2/split_registry.db` — 129 MB，已完成 75k Test + 74k Dev 全量 Holdout 注册（可供 SQLite `.backup()` 复用）

---

## 3. 遇到的报错与当前阻塞

### 3.1 尚未解决的问题（需优先处理）
1. **`gpt-astra` MCP 触发上游反蒸馏风控（当前阻塞点）**：
   - 先连续出现 `URLError: [SSL: UNEXPECTED_EOF_WHILE_READING]` 与 3 分钟超时；随后探活直接返回：
     `本站已经开启了反蒸馏措施，请不要进行蒸馏。请停止一切自动化批量采集与模型蒸馏行为，规范使用正常对话服务。`（`tokens(in=0, out=0)`）。
   - **注意**：切勿对 `gpt-astra` 设置自动轮询探活，以免加重风控；当前按用户要求暂停等待恢复（或由用户显式授权 Gemini 直接接管）。
2. **`run7` 实跑文本模板污染（`scripts/vc_tier2_worker.py` 待修）**：
   - `vc_job.log` 显示送入 Dots.TTS 的文本含 `kaldialign` 删除符 `_eps` 与原始数字：
     `For review 1, the and outlook remains central as our _eps improves...`
   - 需过滤 `_eps`、下划线、停用词及原始数字 `[0-9]`，改为自然简短英文句。
3. **`run7` Dots.TTS 逐条冷启动过慢（`scripts/vc_tier2_worker.py` 待修）**：
   - `DotsTTSBackend` 每条重起子进程加载模型耗时 `2m16s` + 推理 `58s`（`max_generate_length=500`，产出 11.36 s）≈ `3.5 min/条`（36 条约 2.5 小时）。
   - 需改为进程内单次加载 `DotsTtsRuntime.from_pretrained(..., precision="bfloat16", max_generate_length=220)` 复用热模型，压至约 10–15 分钟完成。
4. **`run7` 遗留 VC 作业可能仍在运行（需先止损）**：
   - VC 作业：`<job-id>`（1×K100 DCU，节点 `<node>`），本地监听 PID `483361`。

### 3.2 已在联调中定位并提交修复的报错（留档避坑）
| 报错现象 | 根因 | 已提交修复 |
|---|---|---|
| `vc` 报 `407 Proxy Authentication Required` | 环境代理干扰集群内部 K8s API | 全部 `vc` 调用统一 `env -u http_proxy ... ALL_PROXY`（`ddde026`） |
| Earnings22 诊断 WER 虚高至 `99.8%` | `dev.jsonl` 341 切片每条重复完整父参考稿，逐条评测引发海量删除错 | 按 `rsi_metrics.py` 拼接预测、父参考稿只计一次（`beeaa65`） |
| `pdgpu-k100` 拒单（单卡 CPU > 14） | `vc_dots_synth.sh` 默认申请 16 核超出单卡 14 核 / 120G 限额 | 调整为 `12 CPU / 64G / 1 GPU`（`4693d8c`） |
| 容器内报 `Missing Whisper verifier binary or model` | `~/.cache/tts-asr-data-agent` 指向登录节点本地 `/tmp/...` | 迁至共享盘 `outputs/_shared_verifier/` 并设为默认（`5394763`） |
| `ValueError: expected 16000 Hz, got 44100/24000 Hz` | `urgent2024` 含 44.1 kHz、Dots `reference.wav` 为 24 kHz | 开启 `soxr HQ` 重采样并预加载 `test_metadata` 的 `pcm_sha256`（`63933d5`、`7e68603`） |
| 容器内报 `ModuleNotFoundError: No module named 'loguru'` | Qwen3 py3.11 镜像不含 `dots-tts` 依赖 | 合成切换官方 Dots K100 镜像 `ai_asr-fireredaudio-torch211-py310:v1` + `.venv-k100`（`227546d`） |

---

## 4. 下一步计划

待 `gpt-astra` 恢复（或用户明确授权由 Gemini 直接接管）后，按以下顺序推进：

1. **清理 `run7` 止损**：
   ```bash
   env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
     vc delete --job <job-id>
   kill 483361 2>/dev/null || true
   ```
2. **修复 `scripts/vc_tier2_worker.py` 并补测试**：
   - 清洗提示词生成逻辑（严格过滤 `_eps`、下划线、停用词与原始数字 `[0-9]`，生成 36+ 条 6–12 词自然英文句）；
   - 生产模式引入进程内单次加载的 `InProcessDotsTTSBackend`（`DotsTtsRuntime.from_pretrained(..., precision="bfloat16", max_generate_length=220)` + `num_steps=10`），增加逐条刷新进度日志；
   - 在 `tests/test_round1_wrappers.py` 补充提示词洁净度断言，跑全量测试后提交。
3. **启动 `run8` 产出真实 Hook 2 阶段报告**：
   - 用 `--reuse-snapshot outputs/round1_minimal_v2/diagnostic_snapshot.json --min-slice-support 50` 秒级重冻 Hook 1 至 `outputs/round1_minimal_run8`；
   - 用 `sqlite3.Connection.backup()` 复用 `outputs/round1_minimal_run7/tier2/split_registry.db` 至 `outputs/round1_minimal_run8/tier2/split_registry.db`（跳过重复 Holdout 注册）；
   - 执行 `--stage hook2 --approve-hook1` 提交 1×K100 DCU 合成与导出作业（预计 ~10–15 分钟），完成后呈报 **`outputs/round1_minimal_run8/handoffs/round1_minimal/02_tier2_to_training.md`** 等待人工审批。
4. **Hook 2 放行后执行 VC 训练与 74k Dev 评测（`--stage train_and_eval --approve-hook2`）**：
   - 提交 4×K100 DCU 轻量 SFT（`vc_qwen3_train.sh`，`--save_strategy epoch`）→ 输出 **Hook 3（`03_training_to_eval.md`）**；
   - 运行 74k 过滤版 Dev 评测（`vc_qwen3_eval.sh`：Base 走缓存快路径，Candidate 走 4×K100 VC 解码）与配对聚类 Bootstrap → 输出 **Hook 4（`04_round_summary.md`）** 及 SURE 标准进度表（注明 74k Dev 口径、正式入榜待补跑 75,443 全量测试集）。
5. **（可选）75,443 全量测试集一次性正式评测**：若 Round 1 权重晋升并需正式刷榜汇报，再按 `sure-openasr-leaderboard` 规范对 `audit_manifest.jsonl` 补跑全量推理。

---

## 5. 2026-12-08 20:10 交接更新

### 5.1 已修复的阻塞（提交 `9556417`、`a30a83e`）

| run7/首轮冒烟现象 | 根因 | 修复 |
|---|---|---|
| VC 容器内 `ModuleNotFoundError: faster_whisper` | worker 对 `whisper_python` 调用了 `Path.resolve()`，把 venv 的 `bin/python` 符号链接解析成宿主机 `/usr/bin/python3`，venv site-packages 全丢 | 新增 `_literal_path()` 不解析符号链接；同时显式把 venv site-packages 写入 verifier 的 `PYTHONPATH`，并在 payload/worker 启动前做导入探活 |
| 每条样本重起 CLI 加载模型（~3.5 min/条） | `DotsTTSBackend` 每条一次子进程 | 新增 `InProcessDotsTTSBackend`：进程内 `DotsTtsRuntime.from_pretrained` 只加载一次，`max_generate_length=220`、`num_steps=10`，36 条总合成 ~16 min |
| 提示词含 `_eps`/数字/语法破碎 | 旧模板把 confusion pair 原词插进固定槽位 | `prompt_sentences()` 改为 9 个整句模板 + 业务词表，全部 11–12 词、无数字/下划线、覆盖 and/the/is/it/i/of/to/you/in/or |
| 合成音频开头多出 "When"（tiny/base 均复现） | 只给 prompt 音频、不给 prompt 文本，模型 onset 不稳 | plan 新增 `dots_ref_transcript`（取自 `outputs/yodas-refund-20261121T063134Z/reference_selection.json`），worker 填入 `SampleSpec.reference_transcript`；探针 11 个变体中 10 个转写完全一致 |
| 导出真实占比 59.78% 导致 Hook 2 abort | `0.6/0.4 = 1.4999999999999998`，`round(55.5)` 向下取到 55；且 +2 锚点缓冲让 exporter 复制了一条合成 | exporter 改用 `ceil/floor` 保证占比不低于目标；worker 传入精确锚点数 `ceil(synth*0.6/0.4)=54` |
| 单样本 TTS 偶发 1 词错误 | seed 间质量波动 | `max_attempts_per_stage['tts']` 由 2 提到 3；实际 38 次尝试完成 36 条 |

验证：`python3 -m unittest discover -s tests` → **309 tests, 1 skipped, 0 failures**。

### 5.2 run8 当前产物（账本 `gate_auditing`，等待人工审批）

- Hook 1：`outputs/round1_minimal_run8/handoffs/round1_minimal/01_tier1_to_tier2.md`（复用 74k 诊断快照，目标切片仍为 `urgent2024:unknown-unknown:2`）
- Hook 2：`02_tier2_to_training.md` — requested/committed **36/36**，attempts 38，deficit **0**，无 escalation
- 导出：`tier2/train.jsonl` **90 行 = 36 合成 + 54 真实**，真实占比 **0.60**（`ratio_feasible: true`，`max_duplication_used: 1`）
- 盲审包：`tier2/blind_audit/`（12 条 `blind_audio/*.wav` + `blind_worksheet.jsonl` + `answer_key.json`，后者仅听音后对照）
- VC 作业：`<job-id>`（1×K100，941 s，exit 0）

### 5.3 下一步（用户已选择「先暂缓、人工抽听盲审包」）

1. 人工试听 `outputs/round1_minimal_run8/tier2/blind_audit/blind_audio/` 的 12 条音频，填写 `blind_worksheet.jsonl` 的 `blind_transcript` / `audio_intelligible`，再对照 `answer_key.json`（勿提前打开）。
2. 确认后执行：
   ```bash
   python3 scripts/run_round1_minimal.py --stage train_and_eval \
     --run-dir outputs/round1_minimal_run8 --approve-hook2
   ```
   继续 4×K100 SFT → 74k Dev 评测 → Hook 3 / Hook 4 报告。
3. 若盲审发现明显问题：保留 run8 现场，修复后重跑 hook2（需重冻 Hook 1 并重置 `tier2/`）。

### 5.4 多音色 + 分层锚点重做（2026-12-09 10:45）

用户发现首版 90 行只有 1 个 TTS 音色 + 1 个真实说话人。定位与修复：

- **真实锚点同质化根因**：`_anchors()` 顺序取前 N 条，而 `train_gt_v2.jsonl` 开头是 LibriSpeech speaker 1006 的连续长段；已改为 `_speaker_key()` + 每说话人 1 条（cap=1），54 条锚点覆盖 **54 个不同 speaker**。
- **合成音色单一根因**：worker 固定 `speaker_id='vc-tier2'` + 单一 `reference.wav`；新增 `scripts/prepare_tier2_refs.py`，从 Yodas 池 4,174 条中筛选 817 条合格片段，按口音（美/英/澳/印/加/欧）与性别轮转选出 **12 个 24 kHz 参考音色**（6 男 6 女，`noise_level=0`、`dnsmos≥3`、4–8 s），worker 按样本轮换 `reference_audio + reference_transcript`，12 个音色各用 3 次。
- **Tier 1 规划缺口**：`01_tier1_to_tier2.md` 只约束 36 条、真实占比 ≥60%、回归 ≤1pp，未约束 speaker/领域/声学覆盖；竞争原因 `single_speaker_outlier` 未在实现中处理。本次修复补上 speaker 覆盖，但锚点仍全部是 LibriSpeech 朗读（领域覆盖仍待下一轮）。
- **导出比例 bug**：`0.6/0.4` 浮点误差导致 59.78%；exporter 改用 `ceil/floor`，worker 传精确锚点数 54，现为精确 60.0%。

本次结果（`run8`，账本 `gate_auditing`）：

| 指标 | 值 |
|---|---|
| 合成 | 36/36（41 次尝试，5 次质量重试） |
| 音色覆盖 | 12 个，各 3 条 |
| 真实锚点 | 54 条，54 个不同 LibriSpeech speaker |
| 导出 | 90 行，real_share = 0.60，feasible=true |
| 盲审包 | `tier2/blind_audit/` 15 条 |
| 作业 | `<job-id>`（因项目 32 GPU 配额等待后于 06:57 开跑，19.5 min，exit 0） |

**会话中断恢复**：新增 `--reuse-tier2`，可在 driver 被杀后接管已完成的 `tier2_bundle.json`（校验 `plan_sha256`、旧包按确定性提示词预览绑定、receipt 哈希），已完成 gate 转换与 Hook 2 报告。

恢复命令（本次已执行）：

```bash
python3 scripts/run_round1_minimal.py --stage hook2 --run-dir outputs/round1_minimal_run8 \
  --approve-hook1 --reuse-tier2
```

下一步仍是人工盲审 → `--stage train_and_eval --approve-hook2`。

### 5.5 训练与评测环境修复（2026-12-09 11:15）

Hook 2 经用户批准后进入 `train_and_eval`，训练/评测包装先后暴露 4 个环境问题（均已修复并提交）：

| 现象 | 根因 | 修复 |
|---|---|---|
| 训练容器 `ModuleNotFoundError: tts_asr_agent` | payload 把 `PYTHONPATH` 覆盖成 Qwen3-ASR 单一目录 | 追加本仓库路径，并用绝对路径执行 `qwen3_asr_sft.py`（`6375b2c`） |
| `ModuleNotFoundError: kaldialign` | Qwen3 镜像不含 RSI 的 py311 运行时 | PYTHONPATH 增加 `RSI-sure-tagger-base/runtime/rsi_cpu_py311`（`93d20ba`） |
| `ModuleNotFoundError: librosa` | 同上；RSI 用 `pipeline/librosa.py` shim | PYTHONPATH 增加 `RSI-sure-tagger-base/pipeline`（`93d20ba`） |
| Trainer 报 `eval_strategy=steps but no eval_dataset` | 官方 SFT 脚本硬编码 `eval_strategy=steps`，未传 `--eval_file` | 包装默认生成 2 行 smoke eval 文件（`eval_steps=200`，单 epoch 实际不触发评分）；`TRAIN_EVAL_FILE` 可覆盖（`6569f76`） |
| 评测容器 `ModuleNotFoundError: torch` | 包装在容器内用 `/usr/bin/python3`，镜像 torch 在 PATH 的 `python3` | 容器内解码改用 `python3`（`d8907d1`） |

同时新增两个恢复开关，避免会话中断/环境修复后重跑整条链路：

- `--reuse-tier2`：接管已完成 `tier2_bundle.json`（校验 plan 绑定与 receipt 哈希）。
- `--reuse-training`：接管已完成 `training/TRAINING_COMPLETE.json`（校验 marker、checkpoint 文件、export receipt），只重跑评测（`d8907d1`、`4cf097c`）。

当前进度：SFT 已完成（`checkpoint-6`，6 step，`train_loss=8.42`，0.126 GPU·h），Hook 3 已生成；Candidate 74k Dev 评测作业 `eval-7578363df868474f`（4×K100）运行中，完成后生成 Hook 4 与 SURE 进度表。

### 5.6 Round 1 最终结果（2026-12-09 11:50）

- SFT：90 行、1 epoch、6 step，`train_loss=8.42`，4×K100，0.126 GPU·h。
- 74k Dev 评测：Candidate 4×K100 解码 36.5 min（18,655 条/rank × 4）。
- 账本：`round_closed` / `rolled_back`，stop reason `marginal_gain_below_floor`；Base checkpoint 保留，`consecutive_non_promotions=1`。
- 目标切片 `urgent2024:unknown-unknown:2`：WER **+0.011 pp**（7.3077% → 7.3189%），配对聚类 Bootstrap 95% CI **[-0.0897, +0.0607] pp**，跨 0，原因 `insufficient_effect` + `non_significant`。
- 通用域：无回归（最大观测回归 0），多数微降（ami -0.052 pp、earnings22 -0.065 pp、librispeech-other -0.023 pp 等）；Micro 3.88%→3.88%，Macro 4.51%→4.49%。
- 结论：最小闭环（36 条合成 + 54 条锚点、单 epoch）不足以显著改善该 169 条切片；数据规模、目标域匹配度与训练步数都偏小，但链路、门禁、回滚与证据链已完整跑通。
- 产物：`handoffs/round1_minimal/04_round_summary.md`、`sure_progress_table.md`、`eval_work/eval-7578363df868474f/`。

### 5.7 audiomentations 增强能力（2026-12-09 14:15）

Round 1 **没有使用**增强（bundle: `augmentation_active=false`）。原因不是 agent 缺模块，而是执行环境缺包：

- 代码已有：`tts_asr_agent/audio.py` 的噪声混合 / `audiomentations.ApplyImpulseResponse` RIR；`pyproject.toml` 的 `augment = ["audiomentations==0.43.1"]`；`tests/test_augmentation.py`。
- 资产已有：`<DATA_ROOT>/{musan,rirs_noises,vocalsound}`。
- 但 `.venv-k100` 没有 `audiomentations`，worker 的 `_assets()` 捕获 ImportError 后静默回退到 clean-only。

已补齐（独立目录，不改 `.venv-k100`）：

```bash
pip3 install --no-deps --target outputs/_shared_augment/py310 \
  audiomentations==0.43.1 numpy-minmax==0.3.0 numpy-rms==0.4.2 \
  python-stretch==0.3.1 cloudpickle==3.1.3
```

- `vc_dots_synth.sh` payload 的 PYTHONPATH 已加入该目录，并打印 `AUGMENT audiomentations=...`。
- `_augmentation_files()` 现在优先选 `musan/noise/**` 与 `rirs_noises/**`（旧启发式会选到 `musan/music`）。
- 已在 Dots 镜像内验证：`_assets()` 返回 `['clean','musan_rir']`，`augment()` 实测 RIR + 20 dB 噪声通过。
- **增强现在是必选项**（`4109124`）：
  - plan 默认 `require_augmentation: true`；
  - worker `_assets(required=True)` 在缺 `audiomentations` 或缺 MUSAN/RIR 资产时**直接失败**，不再静默回退；
  - payload preflight 在提交/合成前即检查包与 `assets_root`；
  - 仍保留 clean profile，样本按 `profiles[i % 2]` 轮换，因此允许一部分样本保持 clean；
  - 测试/调试可用 `--no-require-augmentation` 显式关闭。
- Round 2 若需多种噪声/RIR 组合，可把 `_assets()` 扩展为多个 profile（当前是 1 个 clean + 1 个 musan_rir）。

### 5.8 Tier 2 提示词改为 planner/editor 链（2026-12-10）

硬编码模板已降级为离线 fallback；生产链路改为：

```
Tier 1 证据（目标域/切片/confusion pairs/错误类型/真实参考文本）
  → LLM Prompt Planner（复用 planner._call_chat_api / command 传输，分批调用）
  → 结构化候选（text + target_phenomenon + covered_words + intent）
  → TextEditor/TextVerifier 规则校验
  → TTS/ASR 回环过滤（1×K100，3 音色，生产 ASR normalizer）
  → 冻结进 round1_plan.json（planner model/revision、prompt_hash、候选 sha256、音频 sha256、plan_sha256）
  → Hook 1/2 审批
```

新增/修改：

| 文件 | 作用 |
|---|---|
| `tts_asr_agent/prompt_planner.py` | 证据收集、LLM/规则 planner、结构校验、回环过滤、plan 哈希 |
| `scripts/vc_prompt_loopback.py` | 进程内 Dots.TTS 合成 + Whisper 校验，逐候选写 `loopback.jsonl` |
| `scripts/wrappers/vc_prompt_loopback.sh` | 1×K100 回环作业包装（含 verifier preflight） |
| `scripts/run_round1_minimal.py` | Hook 1 先规划/回环再冻结；新增 `--prompt-planner-config/-kind/-margin`、`--loopback/--no-loopback`、`--loopback-voice-count/-min-accuracy` |
| `scripts/vc_tier2_worker.py` | 优先消费 plan 里的 `dots_prompt_candidates`；旧 plan 才回退模板并告警 |

关键字段（冻结 plan）：

- `prompt_planner`: `{kind, model, revision, prompt_hash, prompt_hashes, calls, batch_size}`
- `prompt_plan.candidates[]`: `{candidate_id, text, target_phenomenon, covered_words, intent, sha256, loopback:{audio_sha256, asr_transcript, word_accuracy, wer, voice}}`
- `prompt_plan_sha256`: 对整个 prompt plan 的内容哈希
- `prompt_loopback`: `{status, threshold, records, accepted, rejected, job_dir}`

LLM 配置在 `outputs/prompt_planner.json`（DeepSeek Flash，key 文件在仓库外）。本轮实测：48 候选 / 7 次 API 调用 / 47 条通过规则；回环使用生产 `normalize_for_asr_scoring` 后 40/47 通过（此前简单分词把 `it's` 误判为错词，已修复）。

运行命令：

```bash
python3 scripts/run_round1_minimal.py --stage hook1 \
  --run-dir outputs/round1_minimal_run10 \
  --reuse-snapshot outputs/round1_minimal_v2/diagnostic_snapshot.json \
  --prompt-planner-kind api --prompt-planner-config outputs/prompt_planner.json \
  --loopback --loopback-voice-count 3
```

### 5.9 run10/run11：增强 RIR 修复与带缺口续跑（2026-12-10）

- **run10 Hook 2 失败**：`_augmentation_files` 把 `rirs_noises/pointsource_noises/noise-free-sound-0000.wav` 选成 RIR；它与 MUSAN 噪声是同一文件（SHA 相同），把噪声当脉冲响应导致 18 条增强样本全部被 circuit-break（提交 18/36）。
- **修复（`579e1d8`）**：优先 `real_rirs` 中带 `rir` 且非 noise 的文件，其次 `simulated_rirs`；用 `read_wav` 探测 16 kHz PCM16 可读性（部分 RVB RIR 是 WAVE_FORMAT_EXTENSIBLE）；RIR 哈希必须不同于噪声。实际选中 `RWCP_type4_rir_000l.wav`。
- **新增 `--reuse-prompt-pilot`（`63d500e`）**：直接复用 run10 的 48 条候选 + 回环记录，校验 evidence_sha 后重新过滤，避免重复 API/回环。run11 的 Hook 1 由此秒级冻结（36 条候选，`plan_sha256=83253f70…`）。
- **run11 Hook 2**：35/36 提交（1 条 deficit），53 条真实锚点 = 53 个 speaker，导出 **88 行 = 35 合成 + 53 真实，真实占比 60.23%**；增强生效（17/18 增强样本成功）。失败槽 `round1_minimal-00017`：`prompt-023 "Do you want the soup or the salad for lunch."`，`musan_rir` + voice `B-0yS3O9xOy`，3 次尝试后 `clean_transcript_gate_failed`。用户选择接受 1 条缺口并以 `--allow-deficit-waiver` 继续。
- **run11 SFT**：88 行、1 epoch、6 step，`train_loss=10.47`，4×K100，`checkpoint-6`。
- **run11 74k Dev 结果**：`rolled_back` / `marginal_gain_below_floor`。
  - 目标域 `urgent2024`：7.3076% → **7.4140%（+0.1064 pp，变差）**；Bootstrap 改善量 delta = **−0.001064**，95% CI **[−0.002001, −0.000227]**，CI 全部低于 0（不仅未改善，且显著变差）。
  - 通用域：无回归，均持平或微降（ami −0.026 pp、earnings22 −0.019 pp 等）；Micro 3.88%→3.88%，Macro 4.51%→4.52%。
  - 账本 `round_closed`，Base 保留，`consecutive_non_promotions=1`；成本：Tier 2 0.2958 + SFT 0.2089 + 评测 4×2096 s ≈ **2.83 GPU·h**。
  - 结论：planner/多音色/增强链路已跑通，但这 88 行（53 条 LibriSpeech 朗读锚点 + 35 条日常合成）反而把模型推离 `urgent2024`；下一轮必须用目标域真实锚点并提高目标域数据占比。

> 注意：`train.export_receipt.json` 的 `ratio_feasible` 为 false，因为 53/88 = 60.23% 不等于精确 60%（35 合成无法配出整数 60%）；worker 的 `real_share >= target` 检查通过。

### 5.10 Round 2 配置升级（2026-12-10 20:15）

按用户要求做三项调整，run13 已启动（Hook 1 规划完成，回环等配额）：

1. **锚点改为目标域真实数据**：新增 `scripts/prepare_target_anchors.py`，从 RSI GT 的 `.ark` 容器物化 **340 条 GigaSpeech** 整文件 16 kHz PCM16 锚点（340 个不同 `AUD…` speaker，含转写）。池子在 `outputs/round2_anchors/anchors.jsonl` + `audio/`。GT 池没有 urgent2024/AMI 的真实文件；GigaSpeech 是当前最接近的对话域。
2. **扩大合成样本**：`--target-samples 200 --prompt-margin 120`（320 条候选）；预计导出 200 合成 + 300 真实 = 500 行（若个别合成失败，锚点按 60% 自动缩放）。
3. **文本多样化**：planner 现在按 10 种句式轮换（陈述/问句/祈使/否定/条件/选择/定语从句/口语短句/过去叙事/将来计划），把已用句首回传给模型并做开头词集中度检查；实测 320 条候选开头词最多 19/320（6%），33 次 API 调用全部通过规则校验。

planner API 配置（`outputs/prompt_planner.json`，不进 git）：`batch_size=10`、`max_tokens=8192`、`max_calls=60`、`sleep_sec=1.5`。此前 320 条规划因 `max_tokens=4096` 截断/`max_calls=20` 失败，已修正。

run13 命令（Hook 1）：

```bash
python3 scripts/run_round1_minimal.py --stage hook1 \
  --run-dir outputs/round2_minimal_run13 \
  --reuse-snapshot outputs/round1_minimal_v2/diagnostic_snapshot.json \
  --target-samples 200 --prompt-margin 120 \
  --prompt-planner-kind api --prompt-planner-config outputs/prompt_planner.json \
  --loopback --loopback-voice-count 3 \
  --train-anchors outputs/round2_anchors/anchors.jsonl
```

当前状态：320 条候选已生成并通过规则；回环作业 `loopback-bram603q` 在 `WaitQuotaGPU`（用户另有 `gt-filter-*` 作业占用 GPU 配额），配额释放后自动开始（约 80 分钟）。


### 5.11 架构修复：证据、句长、去重、Prompt（2026-12-11 16:50）

按用户对 run11/run13 数据的诊断，停止 Round 2 后续流程并修复四个根因。run14 的 Tier 2 数据保留在 `outputs/round2_minimal_run14/tier2/`（186/200 合成，465 行，deficit 14），未进入 `gate_auditing`。

**1. 诊断证据不再只有功能词与域外参考句**

- `diagnostics.py`：新增功能词删除判定——`and/the/is/... -> _eps` 占词错误 ≥25% 且 ≥3 次时，`suspected_root_cause` 标为 `unstressed_function_word_deletion`（不再误标 `minimal_pair_or_numeric`）。urgent2024 slice 2 实测：116/431 = 26.9%，判定生效。
- 新增 `collect_slice_examples()`：计划阶段从 Dev manifest + base predictions + K12 assignments 读取目标切片内的真实样本；snapshot 仍保持 aggregate-only（隐私测试不破）。
  - `reference_texts` 8 条切片内真实参考句（不再从整个域抽取）；
  - `error_examples` 5 条真实 `(ref, hyp)`；
  - `error_contexts` 12 个删除位置前后 2 词上下文；
  - `target_function_words` / `target_content_words` 分离；
  - `critical_confusions`：top-200 中的实体/数字/缩写混淆对（最多 10 条）。

**2. 句长锚定切片分布**

`dynamic_word_range(mean_words)`：`min=max(6, 0.55×均值)`，`max=min(30, 1.25×均值)`。urgent2024 均值 18.21 词 → **10–23 词**；prompt 的 `constraints` 和 `validate_candidates` 同步使用，替代写死的 6–12 词。

**3. 降低“一字替换克隆”**

- planner 默认 `temperature=0.75`（`outputs/prompt_planner.json`）；
- 新增 4-gram 重叠 / 词级 Jaccard > 0.55 的近似去重，planner 生成阶段和规则校验阶段各执行一次；离线 rule fallback 豁免（显式模板兜底）。

**4. Prompt 与回环**

- 重写 system prompt：ASR 纠错角色、`target_phenomenon` 动态承接、每句 2–4 个目标词、显式反模板约束、允许 `?`、长度动态。
- LLM 原始响应落盘 `prompt_pilot/prompt_responses.jsonl`（含 request、response、prompt_hash、错误），`raw_output_sha256` 写入 planner meta。
- 回环裁判默认从 `faster-whisper-tiny.en` 换成 `faster-whisper-small.en`，每条记录 `verifier_model`；Tier 2 的 `verifier_asr_id` 也从模型路径推导，不再硬编码 tiny。

**验证**

- 全量测试：331 passed / 1 skipped。
- 端到端 Hook 1 冒烟（rule planner，免 GPU）：`outputs/arch_check_run3/round1_plan.json`
  - `error_type=unstressed_function_word_deletion`，`target_phenomenon=function_word_deletion`
  - `word_range={min:10,max:23,mean:18.21}`
  - 8 refs / 5 error examples / 12 contexts / 10 critical confusions
  - 10 条候选全部通过动态词长与规则校验。

**下一步（需要 GPU 配额）**

重新生成 snapshot（不要复用旧 snapshot，否则根因标签仍是旧值），再跑 planner + 回环：

```bash
python3 scripts/run_round1_minimal.py --stage hook1 \
  --run-dir outputs/round3_minimal_run1 \
  --target-samples 200 --prompt-margin 160 \
  --prompt-planner-kind api --prompt-planner-config outputs/prompt_planner.json \
  --loopback --loopback-voice-count 3 \
  --train-anchors outputs/round2_anchors/anchors.jsonl
```

注意：planner 默认 `max_calls` 已调到 80，`temperature=0.75`；回环 320+ 条候选在 1×K100 上预计 1.5–2 h。当前 `asr-data` 32 卡仍被用户的 `gtr-*` 作业占满。
