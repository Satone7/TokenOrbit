# TokenOrbit

**大模型 Decode 过程 3D 残差流可视化工具（3D Residual Stream Visualizer for LLM Decode Trajectories）**

TokenOrbit 将大语言模型在自回归解码（Decode）单个 Token 时，从初始词嵌入 $`h_0`$ 经由每一层注意力（Attention）、前馈网络（MoE / MLP）与浅层 PLE 注入逐步演化至最终词表预测的全过程，以**严格线性正交 3D 矢量箭头**和**逐层 Logit Lens**直观呈现。

- **目标标杆架构**：`Qwen4-35B-A3B`（`hidden_size = 2048`、40 层 `3:1` 混合注意力 `[3 × Gated DeltaNet + 1 × QSA]`、256 选 8 + 1 共享专家的 MoE FFN、浅层 PLE 注入）
- **全面向下兼容**：任意标准 Dense Transformer（如 `Qwen2.5`、`Qwen3`、`Llama`、`Mistral`、多模态 VL 包装模型等），自动探测架构并优雅隐藏不适用面板
- **双模式运行**：既支持内置真实/模拟样本与拖拽 JSON 的**零后端纯静态离线回放**，也支持连接本地 **PyTorch + HuggingFace `transformers`** 后端通过 WebSocket 实时流式观测解码轨迹生长

---

## 核心数学原理

### 1. 为什么必须「范数-方向解耦」以对抗 Massive Activations？

现代大语言模型的残差流存在两大几何畸变现象：
1. **跨层范数剧增**：从 $`h_0`$ 到深层 $`h_L`$，残差向量 L2 范数往往增长数十倍至数百倍；
2. **Massive Activations（巨幅离群激活）**：极少数固定维度在特定层呈现超常幅值，导致原始向量直接投影时早期层全部塌缩在原点附近，整条 3D 轨迹被拉成一条几乎看不出语义转折的 1D 射线。

TokenOrbit 将每个残差状态严格解耦为两个独立维度：
- **原始幅值（`raw_norm`）**：完整保留高维原始 L2 范数 $`\|h\|_2`$，在 3D 场景中编码为**节点半径与光晕强度**，并在右侧示波器 Sparkline 曲线中独立绘制；
- **归一化方向（$`\tilde{h} = N(h)`$）**：投影前支持 `unit_sphere`（单位球面归一化，默认）、`rms_norm`（与 Transformer RMSNorm 几何一致）与 `none`（原始空间），将所有层的方向演进清晰展开在单位球面内。

### 2. 为什么矢量箭头模式严禁使用 UMAP / t-SNE？

残差流的核心代数结构是加法更新：

```math
h_{\text{after\_attn}}^{(l)} = h_{\text{pre}}^{(l)} + \Delta_{\text{attn}}^{(l)}, \qquad
h_{\text{after\_ffn}}^{(l)} = h_{\text{after\_attn}}^{(l)} + \Delta_{\text{ffn}}^{(l)}, \qquad
h_{\text{out}}^{(l)} = h_{\text{after\_ffn}}^{(l)} + \Delta_{\text{ple}}^{(l)}
```

UMAP / t-SNE 属于非线性流形嵌入，会彻底破坏向量加法闭合性（$`f(h + \Delta) \neq f(h) + f(\Delta)`$），使得「注意力位移箭头 + FFN 位移箭头」无法首尾相连，也会伪造不存在的几何距离。

因此 TokenOrbit 强制采用**严格正交线性投影** $`P \in \mathbb{R}^{3 \times d}`$（满足 $`P P^\top = I_3`$，正交误差 $`< 10^{-14}`$）：

```math
P(h + \Delta) = P(h) + P(\Delta)
```

在 MoE 层中，$`\Delta_{\text{ffn}} = \Delta_{\text{shared}} + \Delta_{\text{routed}}`$ 同样满足顺序无关的精确 3D 闭合拆分：

```math
\text{shared\_delta\_3d} + \text{routed\_delta\_3d} = \text{delta\_ffn\_3d}
```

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

## 宇宙模式（Universe）

按 **U** 在残差轨迹与词表宇宙之间切换。每颗星对应嵌入矩阵的一行，轨迹与星辰共享同一组词表主成分轴。关闭「叠加解码轨迹」可单独探索词表。

- **两个内置样例**。模拟 Qwen4 每个空间各有 16,000 颗星，切换 `lm_head` 与 `embed_tokens` 可对比同一词元在两个独立空间的位置。真实 Qwen2.5 样例从全部 151,936 行中抽取 24,000 行，保留样例的提示词、生成词和逐层候选词。该模型的输入与输出共享矩阵，只保存一份星图。
- **全量加载**。运行 `make dev`，确保本机 Hugging Face 缓存中已有 `Qwen/Qwen2.5-0.5B-Instruct` 的配置、权重和分词器。选择真实样例，在左侧点击「加载全量 151,936 颗星」。后端仅打开所需词表权重，按样例中的基投影全量词表。词表行数包含模型保留和填充的行，这些行用 `#ID` 标识。
- **探照灯**。播放或拖动时间轴，选中子步的残差终点将照亮附近星辰。滑块设置三维半径，右栏列出可见类别中距离最近的 8 个词元。列表中的三维距离不等同于高维余弦相似度或预测概率。
- **搜索与飞镜**。按 **/** 搜索 `Paris`、`巴黎`、文本片段或 `#59604`，按回车飞往匹配词元。也可以直接点击星辰，再点击浮动标签或右栏的 10 个近邻继续跳转。左栏可独显任一类别。点击「取消选中」或按 **R** 返回全景。

### 导出与导入星图

在 `backend/` 下运行以下命令。`--max-points 0` 表示全量，抽样只影响渲染数据，投影基始终从全量矩阵拟合。

```bash
# 单独导出本地 HF 权重目录或已缓存模型的词表
uv run tokenorbit-universe --hf-model Qwen/Qwen2.5-0.5B-Instruct --max-points 0 -o out/qwen

# 从 raw-v1 一次编译轨迹、逐层预测和同系星图
uv run tokenorbit-compile ./raw --hf-model ./weights --universe --max-points 24000 -o out/demo.json

# 也可通过 --trace 传入 raw-v1 目录或已对齐的同模型轨迹
uv run tokenorbit-universe --hf-model ./weights --trace ./raw -o out/full

# 直接运行 PyTorch 解码，捕获高维残差并导出对齐星图
uv run tokenorbit-trace --adapter hf --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompt "The capital of France is" --max-new-tokens 8 --universe --max-points 24000 --output out/live.json

# 生成模拟轨迹与两套独立星图
uv run tokenorbit-universe --mock-qwen4 --max-points 16000 -o out/mock
```

将 `demo.json`、`demo.universe.json`、`demo.universe.bin` **一同拖入**浏览器，或在导入窗口多选三个文件。单独的旧版 JSON 仍可正常回放轨迹。仅有三维坐标时无法恢复高维残差，需使用原始抓包重新编译。可复现的 Qwen4 模拟轨迹可通过 `--mock-qwen4 --trace trace.json --seed 42` 补齐。详见[星图格式和坐标约定](shared/schema/universe-v1.md)。

---

## 模型库、离线词头与本地演示

运行 `make dev` 后打开顶栏的 **模型库 / Model Hub**。模型清单随应用分发，只有点击刷新或下载时，后端才会联系 GitHub。默认直连，必要时可填可信的 HTTP(S) 加速前缀。浏览器会记住前缀，刷新失败时仍可使用本地清单。未连接后端时，面板提供 [GitHub Releases](https://github.com/Satone7/TokenOrbit/releases) 入口。

| 用途 | 下载项 | 可以做什么 |
| --- | --- | --- |
| 浏览词表 | 宇宙星空包 | 直接打开全量星空，搜索词元和邻域。双空间模型可切换输入与输出 |
| 补算逐层预测 | 输出头 | 用 `lm_head`、分词器及可用的最终归一化权重运行 Logit Lens，生成输出空间 |
| 对比输入与输出 | 完整双词头 | 额外安装 `embed_tokens`。从输出头升级时复用已校验的本地权重 |
| 共享嵌入模型 | 共享词头 | 一份矩阵承担输入与输出，星图也只保存一份 |

下载可取消。后端流式写入临时文件，逐项核对字节数和 SHA-256，只解出允许的普通文件，验证后切换到正式目录。面板可分别删除星图与权重。清单中的四个 Qwen 条目在真实资产发布前显示「待发布」。词头包仅供离线读出和词表投影，实时生成仍需完整模型。

### 发布者打包

从仓库根目录执行。先在本地核对源模型许可、分发资格和归属文件，按需保留原始许可及通知。

```bash
uv run --project backend tokenorbit-pack-head \
  --source /models/Qwen4-35B-A3B --slug qwen4-35b-a3b \
  --model-id Qwen/Qwen4-35B-A3B --display-name Qwen4-35B-A3B \
  --license Apache-2.0 --output-dir /tmp/release-out \
  --release-base-url https://github.com/Satone7/TokenOrbit/releases/download/model-assets-v1 \
  --update-catalog assets/model-catalog.json
```

工具按索引和 Safetensors 偏移读取目标张量，保留原始精度。单文件与多分片布局均可。`tokenizer-compat/` 中的标准分词器会平铺到包根目录。每个资产必须小于 2,000,000,000 字节。`--update-catalog` 会把 URL、大小、SHA-256 和 `published: true` 写入指定的本地清单。命令不上传文件，请在 Release 文件就绪后再发布清单。可省略该参数，先检查标准输出中的条目。

| Release 文件 | 手动安装到缓存根目录下的位置 |
| --- | --- |
| `<slug>-meta.tar.gz` | 解压至 `heads/<slug>/`，内含配置、分词器、精简索引、投影基及可选归一化与混合器权重 |
| `<slug>-lm-head.safetensors` | 改名为 `heads/<slug>/lm_head.safetensors` |
| `<slug>-embed-tokens.safetensors` | 双空间模型改名为 `heads/<slug>/embed_tokens.safetensors` |
| `<slug>-universe.tar.gz` | 解压至 `universes/<slug>/` 得到 `universe.json` 与 `universe.bin` |

手动安装完整词头时请下载清单列出的所有权重分片。图形界面单独安装输出头时会自动移除索引中未下载的输入分片。词头目录可以直接传给 `tokenorbit-compile` 和 `tokenorbit-universe`。

### 从手机抓包到本地轨迹库

```bash
export TOKENORBIT_CACHE_DIR="${TOKENORBIT_CACHE_DIR:-$HOME/.cache/tokenorbit}"
export TOKENORBIT_LOCAL_TRACES_DIR="${TOKENORBIT_LOCAL_TRACES_DIR:-$TOKENORBIT_CACHE_DIR/local-traces}"
HEAD="$TOKENORBIT_CACHE_DIR/heads/qwen4-35b-a3b"
mkdir -p "$TOKENORBIT_LOCAL_TRACES_DIR/phone-demo"
uv run --project backend tokenorbit-compile /path/to/raw-v1 --hf-model "$HEAD" \
  --lens-norm auto --universe -o "$TOKENORBIT_LOCAL_TRACES_DIR/phone-demo/trace.json"
```

`--lens-norm` 只控制 Logit Lens 的读出。原有 `--normalization` 继续控制三维投影。

- `auto` 优先使用检查点中的一维最终归一化权重。缺少该权重且 `manifest.json` 的 `device_info` 明确标注 `"post_norm": true` 或 `"output_hc_mixer_applied": true` 时，跳过归一化。其他缺权重情况回退为单位权重 RMSNorm。
- `none` 直接以 `lm_head` 读取已归约的向量。Qwen4 和 Qwen3.8 的四路残差需先在推理引擎中通过输出 HC mixer 归约。若捕获点在归约后且清单缺少标记，可显式选择此项。
- `rmsnorm` 强制使用 RMSNorm，缺少一维权重时使用全 1 向量及模型的 `rms_norm_eps`。查看编译报告的 `lens_norm` 和 `norm_source` 可确认实际路径。

缓存根目录默认为 `~/.cache/tokenorbit`，下设 `heads/`、`universes/`、`.downloads/` 和 `local-traces/`。需要更换位置时，在启动后端前设置上面的环境变量。私有轨迹目录支持顶层 `*.json` 或子目录中的 `trace.json`。可在轨迹旁放置 `universe.json` 与 `universe.bin`，也支持编译器导出的同名前缀星图。打开或重新打开模型库会重新扫描本地演示，随后在顶部样本菜单的「本地演示轨迹」组选取。使用带有宇宙投影的轨迹时，优先读取同目录星图，再匹配已安装的模型包并核对投影基。长序列可直接输入词元序号跳转，词元栏最多挂载 64 个生成词元，幽灵轨迹最多显示 48 条。

私有轨迹只通过本地后端读取，不会随下载或刷新发送给 GitHub。请将服务绑定到回环地址并将演示文件保留在仓库外，`local-demos/` 和 `*.local-trace.json` 也已加入 Git 忽略规则。

---

## 接入任意推理引擎（PC / 手机 / NPU / GPU）与 Agent SKILL

**建议端侧只抓 L0，在主机补齐语义信息。** 对一个请求，记录 prefill 最后位置和后续逐步解码的 `h_0`、每层注意力与前馈相加后的未归一化残差，以及生成词元 ID。手机和 NPU 无需重算全词表输出头。主机负责反量化、归一化、三种线性投影与 Logit Lens。

1. 按 [raw-v1 契约](shared/schema/raw-capture-v1.md) 建立 `manifest.json`、`tensors.bin` 和 `steps.jsonl`。可直接使用[零依赖 C++17 单头写入器](skills/tokenorbit-trace-export/references/tokenorbit_raw_writer.h)及[可编译示例与平台插桩指南](skills/tokenorbit-trace-export/references/platform-recipes.md)。通过 `TOKENORBIT_TRACE_DIR` 或应用调试开关启用采集，默认关闭。
2. 原样保存 f32、f16、bf16 或带 `scale` 和 `zero_point` 的 int8、uint8、int16、uint16 激活。按实际字节序与 `padded_dim` 记录尾部对齐。每步先刷新二进制，再追加并刷新一行 JSON。固定模型下端侧内存不随生成长度增长。L2 可另存混合注意力、MoE 共享专家贡献和 PLE。
3. 停止采集，将整个目录复制到主机，例如在 Android 调试导出目录运行 `adb pull /sdcard/Download/edge-run ./capture`。在仓库根目录执行下列命令，将产物拖入浏览器。

```bash
# 严格检查完整性，仅读取和验证
uv run --project backend tokenorbit-compile ./capture --validate-only --no-allow-partial

# 无模型权重也能回放，默认使用全局 PCA
uv run --project backend tokenorbit-compile ./capture -o trace.json

# 用匹配的本地模型升级至 L1，补算逐层预测、熵和词表锚点
uv run --project backend tokenorbit-compile ./capture --hf-model /models/matching-hf -o trace-l1.json
```

中途强杀后默认恢复完整前缀并报告跳过的行数。`--tokenizer` 可单独补齐词元文本。`--hf-model` 支持本地目录或模型 ID，优先按 Safetensors 索引读取最终归一化和输出头，权重绑定时使用词嵌入表。主机分块计算全词表概率，无需实例化模型骨干。若输出头采用专有量化或变换，可直接导出 L1 快照和最终候选行。更多参数见 `tokenorbit-compile --help`。

### 安装与使用技能

在仓库根目录执行 `make install-skill`，将 [tokenorbit-trace-export](skills/tokenorbit-trace-export/SKILL.md) 软链到 `~/.agents/skills/`。已有的其他安装不会被覆盖。`make test` 无需安装技能，也不会改动该目录。单独分发时复制整个技能目录，在主机 PATH 提供 `tokenorbit-compile`，或将 `TOKENORBIT_ROOT` 指向具备 uv 的 TokenOrbit 仓库。

可向维护引擎的 Agent 提出「用 `$tokenorbit-trace-export` 给这个引擎加默认关闭的单请求 L0 抓包，编译两步轨迹并核对闭合误差」。也可直接运行自检脚本。

```bash
python3 skills/tokenorbit-trace-export/scripts/compile_and_verify.py ./capture -o trace.json
```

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
├── skills/tokenorbit-trace-export/ # 可分发的采集技能、原生写入器与主机自检脚本
├── shared/
│   └── schema/
│       ├── raw-capture-v1.md       # 跨平台原始张量与步骤记录协议
│       ├── universe-v1.md          # 词表星图格式、二进制布局与投影基
│       ├── trace-protocol.md       # Trace JSON v1.0.0 协议与数学不变量规范
│       ├── trace.ts                # 共享 TypeScript 类型定义（前端 @shared/schema 复用）
│       └── trace.schema.json       # Pydantic 导出的标准 JSON Schema
├── backend/                        # Python 3.11+ (uv / pyproject.toml)
│   ├── core/
│   │   ├── raw_capture.py          # 原始记录校验、字节序、量化与填充
│   │   ├── raw_compiler.py         # tokenorbit-compile CLI、截断恢复和闭合检查
│   │   ├── raw_lens.py             # 读取目标权重及离线逐层预测
│   │   ├── universe.py             # 随机 PCA、词表权重提取、分类与星图打包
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
- `GET /api/v1/universe/meta` 和 `GET /api/v1/universe/binary` 分别提供单个空间的元数据和二进制星图。支持 `adapter`、`model_id`、`space`、`max_points`、`normalization` 和可选 `basis_id`，同一进程内复用最近生成的星图。`adapter=catalog&model_id=<slug>` 优先使用已安装星图，缺失时从本地词头生成。`adapter=local&model_id=<trace_id>` 读取轨迹旁的星图。
- `POST /api/v1/traces/generate`：同步生成 Trace JSON（支持 `mock_qwen4` / `mock_dense` / `hf`）
- `WS /ws/v1/trace`：流式推流接口，按 `init → N×token → complete`（异常时 `error`）推送实时解码帧

---

## 开发与测试

```bash
# 运行全量后端 pytest + 前端 TypeScript 类型检查与生产构建
make test
```
