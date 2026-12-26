# TokenOrbit

**大模型 Decode 过程 3D 残差流可视化工具（3D Residual Stream Visualizer for LLM Decode Trajectories）**

TokenOrbit 将大语言模型在自回归解码（Decode）单个 Token 时，从初始词嵌入 $h_0$ 经由每一层注意力（Attention）、前馈网络（MoE / MLP）与浅层 PLE 注入逐步演化至最终词表预测的全过程，以**严格线性正交 3D 矢量箭头**和**逐层 Logit Lens**直观呈现。

- **目标标杆架构**：`Qwen4-35B-A3B`（`hidden_size = 2048`、40 层 `3:1` 混合注意力 `[3 × Gated DeltaNet + 1 × QSA]`、256 选 8 + 1 共享专家的 MoE FFN、浅层 PLE 注入）
- **全面向下兼容**：任意标准 Dense Transformer（如 `Qwen2.5`、`Qwen3`、`Llama`、`Mistral`、多模态 VL 包装模型等），自动探测架构并优雅隐藏不适用面板
- **双模式运行**：既支持内置真实/模拟样本与拖拽 JSON 的**零后端纯静态离线回放**，也支持连接本地 **PyTorch + HuggingFace `transformers`** 后端通过 WebSocket 实时流式观测解码轨迹生长

---

## 核心数学原理

### 1. 为什么必须「范数-方向解耦」以对抗 Massive Activations？

现代大语言模型的残差流存在两大几何畸变现象：
1. **跨层范数剧增**：从 $h_0$ 到深层 $h_L$，残差向量 L2 范数往往增长数十倍至数百倍；
2. **Massive Activations（巨幅离群激活）**：极少数固定维度在特定层呈现超常幅值，导致原始向量直接投影时早期层全部塌缩在原点附近，整条 3D 轨迹被拉成一条几乎看不出语义转折的 1D 射线。

TokenOrbit 将每个残差状态严格解耦为两个独立维度：
- **原始幅值（`raw_norm`）**：完整保留高维原始 L2 范数 $\|h\|_2$，在 3D 场景中编码为**节点半径与光晕强度**，并在右侧示波器 Sparkline 曲线中独立绘制；
- **归一化方向（$\tilde{h} = N(h)$）**：投影前支持 `unit_sphere`（单位球面归一化，默认）、`rms_norm`（与 Transformer RMSNorm 几何一致）与 `none`（原始空间），将所有层的方向演进清晰展开在单位球面内。

### 2. 为什么矢量箭头模式严禁使用 UMAP / t-SNE？

残差流的核心代数结构是加法更新：

$$
h_{\text{after\_attn}}^{(l)} = h_{\text{pre}}^{(l)} + \Delta_{\text{attn}}^{(l)}, \qquad
h_{\text{after\_ffn}}^{(l)} = h_{\text{after\_attn}}^{(l)} + \Delta_{\text{ffn}}^{(l)}, \qquad
h_{\text{out}}^{(l)} = h_{\text{after\_ffn}}^{(l)} + \Delta_{\text{ple}}^{(l)}
$$

UMAP / t-SNE 属于非线性流形嵌入，会彻底破坏向量加法闭合性（$f(h + \Delta) \neq f(h) + f(\Delta)$），使得「注意力位移箭头 + FFN 位移箭头」无法首尾相连，也会伪造不存在的几何距离。

因此 TokenOrbit 强制采用**严格正交线性投影** $P \in \mathbb{R}^{3 \times d}$（满足 $P P^\top = I_3$，正交误差 $< 10^{-14}$）：

$$
P(h + \Delta) = P(h) + P(\Delta)
$$

在 MoE 层中，$\Delta_{\text{ffn}} = \Delta_{\text{shared}} + \Delta_{\text{routed}}$ 同样满足顺序无关的精确 3D 闭合拆分：

$$
\text{shared\_delta\_3d} + \text{routed\_delta\_3d} = \text{delta\_ffn\_3d}
$$

### 3. 三种可切换线性 3D 投影视角

| 投影模式 | 基向量构造方式 | 适用观察场景 |
| :--- | :--- | :--- |
| **`semantic_target`** *(默认)* | 对 `[input_emb, top1_unemb, top2_unemb]` 执行双修正 Gram-Schmidt 正交化（退化时自动规范基补全），同步投影 Top-K 词表 unembedding 锚点 | 最直观观察残差流如何从输入词出发、中途在候选词间摇摆并最终收敛至目标词锚点 |
| **`global_pca`** | 在整个生成序列所有 Token、所有层的归一化残差状态上拟合单一全局 3D PCA 基（附带 `explained_variance_ratio`） | 配合 **Ghost Trails（幽灵轨迹）**，在统一坐标系下横向对比不同 Token 的轨迹簇 |
| **`layer_pca`** | 仅在当前 Token 所有层的归一化残差状态上拟合局部 3D PCA 基 | 最大化单 Token 内部 40 层的三维展布，捕捉正交于目标平面的内部计算弧线 |

---

## Qwen4-35B-A3B 视觉配色与观察指南

| 残差组件 | 3D 矢量颜色 | 观察要点 |
| :--- | :--- | :--- |
| **Gated DeltaNet** (`deltanet`) | 青蓝 `#38bdf8` | 3:1 节奏中的连续 3 层线性注意力，表现为平滑递进的局部状态漂移 |
| **QSA / Standard Attention** (`qsa` / `standard`) | 琥珀橙 `#f59e0b` | Qwen4 中每 4 层出现一次（`L3, L7, ..., L39`，时间轴带琥珀刻度），产生显著的长程语义拉偏 |
| **MoE FFN / Dense MLP** (`delta_ffn`) | 翠绿 `#10b981` | 非线性语义精炼与候选词消歧；右侧 Inspector 在 MoE 层展示 **256 槽 16×16 专家激活矩阵**与 Top-8 路由权重 |
| **Split MoE（开启拆分）** | 共享专家青碧 `#2dd4bf` + 路由专家亮绿 `#4ade80` | 将单条 FFN 矢量拆成首尾相接的两段子箭头，直观比较共享基线与稀疏路由的方向贡献 |
| **浅层 PLE 注入** (`delta_ple`) | 紫罗兰 `#a855f7` | 时间轴带紫色刻度；在 Mock Qwen4 中重点突出 **Layer 2 PLE 跃迁**，将残差快速推离输入词嵌入邻域 |
| **起点与词表锚点** | `h₀` 与输入词使用冰蓝信标，首选词使用金色呼吸环 `#facc15`，次选词使用珊瑚色轨道环 `#fb7185` | 结合 Logit Lens Top-5 概率条与 Shannon 熵观察预测收敛过程 |

### 第一次观察轨迹

1. 顶栏的 **中文 / EN** 可切换语言，首次打开跟随浏览器，以后记住上次选择。问号按钮可以随时打开阅读指南。
2. 选择生成词元，在球体上方查看输入词、实际输出词及其概率。点击播放，从词嵌入 `h₀` 开始按子步观察。层号从 0 开始。
3. 拖动旋转、滚轮缩放，或选择正视、顶视。**聚焦** 会放大并跟随当前子步。点击向量或右侧趋势图可跳转，拖动相机会退出跟随。
4. 右侧的范数、余弦相似度和逐层预测（Logit Lens）取自该层输出或初始嵌入。金色锚点表示最终概率最高的候选词，采样时实际输出可能与之不同。

> **常用快捷键**：`Space` 播放/暂停 · `←` / `→` 单子步前后进 · `[` / `]` 切换 Token · `R` 重置 3D 相机视角

---

## 快速开始

### 环境要求
- Python `>= 3.11` 与 [`uv`](https://docs.astral.sh/uv/)
- Node.js `>= 20` 与 `npm`

### 1. 一键安装与前后端联调启动

```bash
make install
make dev
```

启动后访问 `http://localhost:5173`。Vite 已将 `/api`、`/health` 与 `/ws` 代理至本地 FastAPI `:8000`。

- 默认加载 `Qwen4-35B-A3B` 模拟样本，含 40 层和 12 个生成词元。
- 顶部样本菜单可切换至 PyTorch 实测的 `Qwen2.5-0.5B-Instruct` 稠密模型轨迹。
- 点击 **实时解码 / Live Decode**，通过 `/ws/v1/trace` 观察本机 PyTorch 模型逐词生成的 3D 轨迹。点击 **导出 / Export** 可保存 JSON 文件，供离线回放。
- 使用模拟引擎时，自定义提示词会决定第一个解码步骤的输入词元，后续生成内容使用预设序列。

### 2. 纯静态离线模式（无需启动后端）

```bash
cd frontend && npm install && npm run dev
```

支持通过顶部 **导入 / Import** 按钮或直接将任意符合 `Trace JSON v1.0.0` 协议的文件拖拽到浏览器窗口中查看。

---

## CLI 离线抓包命令（PyTorch + HuggingFace）

### 轻量真实模型试跑（推荐本机 Apple Silicon MPS / CPU 快速验证）

```bash
cd backend
uv run tokenorbit-trace \
  --adapter hf \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompt "The capital of France is" \
  --max-new-tokens 8 \
  --temperature 0.0 \
  --output ../frontend/public/samples/real-qwen-smoke.json
```

> 若网络访问 HuggingFace Hub 较慢，可在命令前临时附加环境变量 `HF_ENDPOINT=https://hf-mirror.com`。

### 接入目标标杆大模型（`Qwen/Qwen4-35B-A3B` 或本地权重路径）

```bash
cd backend
uv run tokenorbit-trace \
  --adapter hf \
  --model Qwen/Qwen4-35B-A3B \
  --prompt "In hybrid Transformers, residual streams evolve along" \
  --max-new-tokens 12 \
  --temperature 0.0 \
  --dtype bfloat16 \
  --output ../frontend/public/samples/qwen4-real.json
```

### 重新生成 Qwen4-35B-A3B 合成 Mock 样本

```bash
make sample
```

---

## 目录结构

```text
TokenOrbit/
├── Makefile                        # install / dev / test / sample 一键命令
├── shared/
│   └── schema/
│       ├── trace-protocol.md       # Trace JSON v1.0.0 协议与数学不变量规范
│       ├── trace.ts                # 共享 TypeScript 类型定义（前端 @shared/schema 复用）
│       └── trace.schema.json       # Pydantic 导出的标准 JSON Schema
├── backend/                        # Python 3.11+ (uv / pyproject.toml)
│   ├── core/
│   │   ├── schema.py               # Pydantic v2 Schema 与高维 RawCapture 结构
│   │   ├── normalization.py        # 范数-方向解耦（unit_sphere / rms_norm / none）与 MoE 差分分解
│   │   ├── projector.py            # 3 种严格正交线性 3D 投影器
│   │   ├── logit_lens.py           # NumPy Logit Lens（Mock 路径）
│   │   └── trace_builder.py        # 批处理 & 流式 StreamingTraceAssembler 管线
│   ├── adapters/
│   │   ├── base.py                 # 统一 BaseModelAdapter 接口
│   │   ├── hf_transformers.py      # PyTorch + HF 真实 Hook 采集器（批量 Logit Lens + 零泄漏 Hook）
│   │   ├── mock_qwen4.py           # Qwen4-35B-A3B 40L 混合 Mock 与 Dense 兼容 Mock
│   │   └── cli.py                  # tokenorbit-trace / tokenorbit-mock CLI
│   ├── server/
│   │   ├── model_manager.py        # LRU 模型缓存、硬件能力探测与本地 HF 缓存扫描
│   │   └── app.py                  # FastAPI REST + WS /ws/v1/trace 流式推送
│   └── tests/                      # pytest 数学、Hook 与 WS 集成测试
└── frontend/                       # Vite 6 + React 19 + TypeScript + Tailwind v4 + Three.js (R3F/Drei)
    ├── public/samples/
    │   ├── qwen4-35b-mock.json     # 40 层 12 Token Qwen4-35B-A3B 合成样本
    │   └── real-qwen-smoke.json    # 真实 Qwen2.5-0.5B-Instruct 24 层 8 Token 实测样本
    └── src/
        ├── i18n/                   # 中英文案、界面语言偏好和动态标签
        ├── components/Scene3D/     # 全息球面、实例化矢量、词表信标、幽灵轨迹与标签避让
        └── components/             # TopTokenStrip、LeftControlPanel、RightInspectorPanel、BottomTimelineBar、LiveDecodeModal
```

---

## 后端 API 速览

- `GET /health`：服务健康状态与协议版本
- `GET /api/v1/schema`：返回 `TraceDocument` JSON Schema
- `GET /api/v1/models`：返回内置适配器、PyTorch/MPS/CUDA 硬件状态、内存缓存模型、本地 HF 缓存扫描结果及推荐模型列表
- `POST /api/v1/traces/generate`：同步生成 Trace JSON（支持 `mock_qwen4` / `mock_dense` / `hf`）
- `WS /ws/v1/trace`：流式推流接口，按 `init → N×token → complete`（异常时 `error`）推送实时解码帧

---

## 开发与测试

```bash
# 运行全量后端 pytest+ 前端 TypeScript 类型检查与生产构建
make test
```
