# 环境搭建与移植指南

本仓库是 **TTS-ASR 数据合成与评测 Agent**，核心包为 `tts_asr_agent/`。它需要两套外部资源：

1. 本机/容器内的 Python 环境（含 `dots_tts`、PyTorch、`kaldialign` 等）；
2. 一个上游 **RSI / OpenASR** 仓库，用于读取 Dev/Test 清单、Base 预测与 K=12 聚类结果。

仓库本身只包含代码、配置、文档和少量示例音频，`outputs/`、`demo_output/`、`build/` 等均被 `.gitignore` 忽略。

---

## 1. Python 环境

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
pip install '.[augment]'          # 可选：RIR/噪声增强
pip install kaldialign soundfile soxr
```

`dots_tts` 是独立仓库，按其 `DEPLOYMENT.md` 安装推理环境与权重。GPU 合成要求 PyTorch 可见加速卡；预检与 mock 流程可在 CPU 上运行。

`faster-whisper` 仅用于独立 ASR 验收（可选）：

```bash
pip install faster-whisper
```

---

## 2. 路径配置

所有脚本与 Python 入口通过环境变量定位资源。复制模板并填写你的路径：

```bash
cp configs/local.env.example configs/local.env
set -a; . configs/local.env; set +a
```

| 变量 | 用途 | 默认 |
|---|---|---|
| `TTT_ROOT` | 本仓库根目录 | 脚本自动推断 |
| `TTT_HOME` | 容器内 `HOME` | `$HOME` |
| `RSI_ROOT` | 上游 RSI 仓库 | `$HOME/rsi/RSI-sure-tagger-base` |
| `RSI_MODELS_ROOT` | Qwen3-ASR 等模型权重 | `$HOME/rsi/models` |
| `RSI_CODE_ROOT` | Qwen3-ASR / 第三方 ASR 源码 | `$HOME/rsi/code` |
| `RSI_OPENASR_ROOT` | hf_openasr 源码 | `$RSI_CODE_ROOT/hf_openasr` |
| `RSI_DATA_ROOT` | 音频素材与 OpenASR 数据 | `$HOME/rsi/data` |
| `DOTS_REPO` | `dots.tts` 仓库 | `$HOME/rsi/dots-tts` |
| `RSI_PYTHON` | 分布式启动解释器 | `python3` |
| `RSI_REGISTRY` | 容器镜像仓库前缀 | `localhost` |
| `VC_MOUNT_ROOTS` | 提交到容器的挂载根（空格分隔） | `$TTT_ROOT $RSI_ROOT $RSI_MODELS_ROOT $RSI_CODE_ROOT` |
| `VC_MOUNT_PREFIX` | 旧集群 bind-mount 别名前缀（可留空） | 空 |

`configs/local.env` 已在 `.gitignore` 中。

> **关于 `/aistor`**：`tts_asr_agent/split_registry.py` 保留了 `/aistor` 前缀归一化逻辑，用于把
> `/aistor/hpc_storXX/...` 与 `/hpc_storXX/...` 视为同一路径。普通机器上不会触发；
> 如需复用，可配合 `VC_MOUNT_PREFIX` 设置。

---

## 3. 上游 RSI 数据

默认配置读取 `RSI_ROOT` 下的：

- `runs/openasr_rsi_upstream_train_v1/data/dev.jsonl`
- `runs/openasr_rsi_upstream_train_v1/evaluator/audit_manifest.jsonl`
- `runs/openasr_rsi_upstream_train_v1/data/test_metadata.jsonl`
- `runs/qwen3_base_dev74617_8dcu_20261130/report/predictions.jsonl.gz`
- `runs/openasr_rsi_upstream_train_v1/reference/dev_fit_k12_v2/dev_assignments.jsonl`
- `runs/qwen3_rsi4_full_gt_24dcu_v1/train_gt_v2.jsonl`

这些文件由上游 RSI 流水线生成，不随本仓库分发。路径集中在 `scripts/run_round1_minimal.py` 的
`RSI_ROOT` / `UPSTREAM` / `PATHS` 定义中，可用环境变量覆盖。

---

## 4. LLM 规划器配置

`examples/*.json` 中的 `base_url` 是占位地址
`https://your-llm-endpoint.example.com/v1`，请替换为你的 OpenAI 兼容端点。API key 不写入仓库，
而是通过配置中的 `api_key_file` 指向一个本地文件（相对配置文件目录解析）：

```json
{
  "planner": {
    "base_url": "https://your-llm-endpoint.example.com/v1",
    "api_key_file": "~/.config/tts-asr-agent/api_key"
  }
}
```

`api_key_file`、`.env`、`*.key` 均已被 `.gitignore` 忽略。

---

## 5. 快速自检

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
python3 -m tts_asr_agent examples/dots_clean.json --preflight
```

集群提交包装脚本（`scripts/wrappers/vc_*.sh`）依赖原环境的 `vc` 命令；普通机器可忽略，
直接调用 `scripts/run_round1_minimal.py` 和 `tts_asr_agent` CLI。
