# 文档索引

当前项目采用 **V3 三层架构**：Tier 1 宏观诊断与实验控制、Tier 2 批次交付与异常升级控制器、Tier 3 微观生产与双阶段验收。

## 当前文档

### 架构与设计

- [V3 三层架构设计](design/TTS_ASR_Agent_Design_v3.md) — 当前架构定稿，必读
- [合成数据策略](design/TTS_ASR_Synthetic_Data_Strategy.md) — 数据配方、优先级与首轮实验矩阵
- [Tier 1 → Tier 2 Prompt 规划](design/TIER1_TO_TIER2_PROMPT_PLANNING.md) — 证据打包、LLM 候选生成与回环验收

### 运行与报告

- [环境搭建与移植](../SETUP.md) — 依赖、环境变量、上游数据与 LLM 配置
- [交接与当前状态](operations/HANDOFF.md) — 最新运行状态、阻塞项与下一步
- [Round 1 报告](operations/ROUND1_REPORT.md) — 首轮端到端实验复盘

## 历史归档

V3 之前的实现文档已移至 [archive/](archive/)，仅用于追溯，不再作为当前设计依据：

- [ARCHITECTURE.md](archive/ARCHITECTURE.md) — V2.1 单次造句 + 串行流水线
- [ARCHITECTURE.pdf](archive/ARCHITECTURE.pdf) — 上述架构的 PDF 版本
- [DESIGN.md](archive/DESIGN.md) — 初版总设
- [TTS_ASR_Agent_Design_v2.md](archive/TTS_ASR_Agent_Design_v2.md) — V2 两层架构愿景
- [GENERATION_ROADMAP.md](archive/GENERATION_ROADMAP.md) — 财报 60 条试产复盘与工程补课清单

归档说明见 [archive/README.md](archive/README.md)。
