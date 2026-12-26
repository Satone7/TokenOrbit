# TokenOrbit Raw Capture v1

`tokenorbit-raw-v1` 用于把一次推理请求的原始残差流传给主机。`raw_schema_version` 固定为 `"1.0.0"`。主机输出仍遵循 [TraceDocument v1.0.0](trace-protocol.md)。端侧只需文件写入、UTF-8 JSON 编码和模型原有的读回能力。

## 目录与提交顺序

```text
<trace_dir>/
  manifest.json
  steps.jsonl
  tensors.bin
```

1. 每次请求使用一个新的空目录、一个写入者。初始化时写一次 `manifest.json`，关闭文件。文本均为 UTF-8，无 BOM。
2. 每次只选目标请求的最后一个位置。第 0 步是 prefill 末位预测的第一个生成词元，之后每步输入是上一步输出。批次重排后仍按请求 ID 查找。只提交已接受的生成结果。
3. 把该步各张量逐个追加到 `tensors.bin`。记录绝对字节偏移与实际长度。文件无头部、分隔符或隐式对齐。允许显式偏移间隙及复用先前的完整引用。保留当前步的引用和少量元数据即可。对固定模型，写入端内存相对于生成长度为 O(1)。
4. 先 `fflush(tensors.bin)`，再向 `steps.jsonl` 追加该步一个紧凑 JSON 对象和 LF，随即 `fflush(steps.jsonl)`。检查写入和刷新结果，失败时停止采集。`fflush` 用于进程异常退出时保留已提交前缀。需要应对掉电的设备应按相同顺序调用平台的持久化 API。不要跨进程并写。
5. 停止写入后整体复制目录到主机。默认允许恢复最后一条未写完的 JSON 和二进制缺失的连续尾部，并对无引用尾部字节告警。完整但无末尾 LF 的 JSON 可读。中间损坏、缺层、非法字段、NaN/Inf、守恒失败及没有任何完整步骤均报错。验收可加 `--no-allow-partial` 拒绝截断和多余尾部。

## 初始化清单

```json
{
  "raw_schema_version": "1.0.0",
  "trace_id": "edge-001",
  "model": {"name":"mini","family":"decoder","hidden_size":4,"num_layers":1,"vocab_size":8},
  "endianness": "little",
  "default_dtype": "f32",
  "prompt": "Hi",
  "prompt_tokens": [{"token_id":1,"token":"Hi"}],
  "device_info": {"arch":"arm64","accelerator":"HTP","engine":"demo","quant":"W4A16"}
}
```

| 字段 | 约束 |
| --- | --- |
| `raw_schema_version`、`model` | 必填。模型必填非空 `name`、`hidden_size = D ≥ 3`、`num_layers = L ≥ 1`、`vocab_size = V ≥ 1`。V 是输出头行数。 |
| `model.family`、`model.is_mock` | 默认 `"unknown"`、`false`。 |
| `model.attention_pattern` | 可选，长度 L，元素为 `standard`、`deltanet` 或 `qsa`。省略时按层采集值推断。 |
| `model.is_moe`、`model.moe_config` | 可省略。配置与 TraceDocument 一致，包含正整数 `num_routed_experts`、`num_experts_per_tok` 和非负整数 `num_shared_experts`。建议显式提供。仅有路由记录时按最大专家 ID 加一、最大已选数和一个共享分支估计并告警。 |
| `model.has_ple`、`model.ple_layers` | 可省略。提供时须与每步实际出现的 PLE 层一致，层号从 0 开始。 |
| `endianness`、`default_dtype` | 默认 `little` 与 `f32`，也支持 `big`。整个平面文件共用一种字节序。 |
| `prompt`、`prompt_tokens` | 默认空字符串、空列表。每个词元对象为 `{"token_id":1,"token":"Hi"}`，ID 在 `[0,V)` 内。文本可省略或为 `null`。 |
| `trace_id`、`created_at`、`device_info` | 可选。默认取目录名和主机编译时间。建议提供 ISO 8601 时间和设备信息对象。扩展环境字段放在 `device_info`。该对象留在原始目录。 |

除 `device_info` 外，记录拒绝未知字段。整数使用 JSON 整数，数值均须有限，字符串须合法转义。

## 一维张量引用

```json
{"offset":64,"nbytes":16,"dtype":"uint16","quant":{"scale":0.125,"zero_point":32768},"padded_dim":8}
```

| `dtype` | 字节/元素 | 解释 |
| --- | ---: | --- |
| `f32` / `float32` | 4 | IEEE 754 binary32 |
| `f16` / `float16` | 2 | IEEE 754 binary16 |
| `bf16` / `bfloat16` | 2 | 主机按字节序读取 uint16，升为 uint32，左移 16 位并按 float32 位模式解释 |
| `int8`、`uint8` | 1 | 有符号二补码或无符号整数，必须带 `quant` |
| `int16`、`uint16` | 2 | 有符号二补码或无符号整数，必须带 `quant` |

- `offset` 是从文件起点算起的非负字节数。`nbytes = (padded_dim 或 D) × 元素字节数`。`dtype` 省略时取清单默认值。`padded_dim ≥ D` 表示实际存储的**元素数**。前 D 个元素连续且按隐藏维度排序。主机检查整段边界，只解析前 D 项。尾部允许填充，分块、交错、跨步和多个批次须先整理。
- 整数必须提供单个张量的仿射参数 `quant.scale > 0` 和 `quant.zero_point`，二者可为浮点。反量化为 `x = (float64(q) - zero_point) * scale`。浮点引用不带 `quant`。分组量化、多个通道比例和压缩的 4 位激活须先转换到支持的格式。
- Python 可改用 `{"file":"vectors/h0.npy"}`。路径相对抓包根目录且不能越界。每文件一个形状为 `(padded_dim,)` 或 `(D,)` 的数值数组，由 .npy 头提供数值类型和字节序。仍可声明 `padded_dim`、`dtype` 和 `quant`。用 uint16 存 bfloat16 原始位时显式声明 `"dtype":"bf16"`。不允许 pickle、`offset` 或 `nbytes`。全部引用均为 .npy 时可省略 `tensors.bin`。

## 每步记录与能力等级

### L0 · 隐状态

下面一行对应清单中的 D=4、L=1，依次写入三个原生 float32 向量，共 48 字节。

```json
{"step_index":0,"token_id":3,"token":null,"h_0":{"offset":0,"nbytes":16},"layers":[{"layer_idx":0,"h_after_attn":{"offset":16,"nbytes":16},"h_after_ffn":{"offset":32,"nbytes":16}}]}
```

- `step_index` 从 0 连续递增。必填 `h_0` 与长度为 L 的 `layers`。输出用 `token_id`、可选 `token`，或等价的 `output_token` 词元对象，二者互斥。可选 `output_prob` 为实际输出词元概率，范围 [0,1]。
- 可选 `input_token` 须与上一步输出或提示词末尾 ID 一致。缺省时按该规则推导。首步两者都缺失时，主机若有分词器会尝试按原始提示词推断并告警（不添加特殊词元）。仍缺失时发出警告，以 `<input>` 和占位 ID 0 表示未知输入。可选 `input_embedding` 默认为 `h_0`。词元文本缺失时主机可用 `--tokenizer` 补齐，未提供时显示 `#ID`。
- `layer_idx` 必须按 0 到 L−1 排列。`h_pre` 隐含为首层 `h_0` 或上一层 `h_out`。采集相加后的未归一化残差，最后一层同样在最终归一化之前采集。
- 每段可选状态、增量或两者。`h_after_attn = h_pre + delta_attn`，`h_after_ffn = h_after_attn + delta_ffn`。推荐提供状态。双写时按 float64 每分量最大绝对误差检查，默认容差 `1e-3`，通过后以边界状态重建增量。只有增量时主机顺序累加。
- 没有 L1 时 `logit_lens` 输出为 `{"top_k":[],"entropy":0.0}`，无词表锚点，未知输出概率以 0 占位。`auto` 默认 `global_pca`。`semantic_target` 用 `[h_0,h_L,h_mid]` 正交化，退化方向用规范基补全。`h_mid` 取第 ⌈L/2⌉ 个层输出，单层取注意力后状态。轴标签为 `Start (h0)`、`Final (hL) ⊥`、`Midpoint ⊥`。

### L1 · 语义信息

推荐保留 L0，在主机指定匹配的 `--hf-model`。也可在每步顶层同时添加下列两个成员。示例在上面的 48 字节后追加两行未归一化的输出头权重。

```json
{
  "logit_lens": [
    {"entropy":0.69314718,"top_k":[{"token_id":1,"token":"Hi","prob":0.5},{"token_id":3,"token":"!","prob":0.5}]},
    {"entropy":0.56233514,"top_k":[{"token_id":3,"token":"!","prob":0.75},{"token_id":1,"token":"Hi","prob":0.25}]}
  ],
  "top_candidates": [
    {"token_id":3,"token":"!","prob":0.75,"unembedding":{"offset":48,"nbytes":16}},
    {"token_id":1,"token":"Hi","prob":0.25,"unembedding":{"offset":64,"nbytes":16}}
  ]
}
```

- `logit_lens` 共 L+1 个快照，顺序为 `h_0` 及每层 `h_out`。`entropy` 为完整词表分布的 Shannon 熵，单位纳特。`top_k` 非空，按概率降序排列，ID 不重复，每项可带有限的 `logit`。保留全词表概率，禁止对 Top-K 再归一化。
- `top_candidates` 是最终层降序候选词的 K 行 unembedding。与最终快照重叠的名次必须一致。推荐 K=6，D=2048 时 6 个 float32 向量共 48 KiB。未记录 `output_prob` 时按实际 ID 查找，未命中使用占位 0。所有步骤应一致提供语义信息，或在主机统一补算。
- `--hf-model` 会从原始状态重新计算每步全部快照、输出概率和锚点，使用模型自己的最终归一化和完整词表 softmax，独立于可视化归一化。默认投影变为 `semantic_target`。本地优先读取 `model.safetensors.index.json` 或 `model.safetensors`，只取最终归一化与输出头（含偏置，绑定权重时取嵌入表）。兼容常见 RMSNorm、LayerNorm 和可内存映射的 PyTorch 权重。远程 ID 可能下载分词器与目标分片。专有输出变换、非标准权重命名或量化输出头请提供端侧 L1，或导出等价的常规浮点输出权重。单选 `--tokenizer` 仅补词元文本。

### L2 · 混合注意力、MoE 与 PLE

以下为附加到一个层对象的成员，L2 可独立于 L1。示例额外写入两个 float32 向量。

```json
{
  "attn_type":"qsa",
  "moe":{"top_experts":[{"id":2,"weight":0.8},{"id":0,"weight":0.2}],"delta_shared":{"offset":80,"nbytes":16}},
  "delta_ple":{"offset":96,"nbytes":16}
}
```

`attn_type` 默认使用清单的对应项，否则为 `standard`。`top_experts` 非空，路由专家 ID 唯一且从 0 编号，权重在 [0,1]。`delta_shared` 为门控后的共享专家总贡献。主机默认推导 `delta_routed = delta_ffn - delta_shared`，显式提供时检查两者之和。PLE 层提供 `delta_ple` 或 PLE 后的 `h_out` 或两者，满足 `h_out = h_after_ffn + delta_ple`。无 PLE 时省略两者。所有步骤保持同一注意力和 PLE 层分布。

## 编译与检查

在仓库根目录运行以下命令。第一条检查所有步骤、数学投影与 3D 闭合，第二条生成可直接导入的 JSON。

```bash
uv run --project backend tokenorbit-compile capture --validate-only --no-allow-partial
uv run --project backend tokenorbit-compile capture -o trace.json --hf-model /models/matching-hf
```

参数 `--normalization unit_sphere|rms_norm|none`、`--default-projection auto|semantic_target|global_pca|layer_pca`、`--residual-tol`、`--[no-]allow-partial` 可组合。报告列出等级、语义信息、词元数、层数、实读类型、非有限值检查、冗余残差误差、三种投影的最大闭合误差和跳过行数。没有冗余观测时残差误差为 0，只表明未发现矛盾。单位球模式要求最大三维闭合误差小于 `1e-12`。数据损坏返回非零退出码，诊断尽量标出行、层、字段和分量。

Python 可从 `core.raw_compiler` 调用 `load_raw_capture(directory, ...)` 取得 `(RawSequenceTrace, CompileReport)`，或 `compile_raw_capture(directory, ...)` 取得 `(TraceDocument, CompileReport)`。主机保留整段轨迹以拟合全局 PCA。内存常量约束适用于端侧生产者。
