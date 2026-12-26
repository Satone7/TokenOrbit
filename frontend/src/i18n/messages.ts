import type { TimelineStep } from "../types/visualizer";

export type Locale = "en" | "zh";

// Keep each translation pair together. Missing keys or either language fail type checking.
function messages(locale: Locale) {
  const tr = (english: string, chinese: string) => (locale === "zh" ? chinese : english);
  const input = tr("Input", "输入");
  const top1 = tr("Top-1", "首选");
  const top2 = tr("Top-2", "次选");
  const attention = tr("Attention", "注意力");
  const ffn = tr("Feed-forward", "前馈网络");
  const embedding = tr("Embedding", "词嵌入");
  const ple = tr("PLE injection", "PLE 逐层嵌入");
  const layer = (index: number) => tr(`Layer ${index}`, `第 ${index} 层`);
  const stage = { h0: embedding, attn: attention, ffn, ple };
  return {
    hub: {
      title: tr("Model Hub", "模型库"),
      subtitle: tr(
        "Explore vocabularies or compile captures locally.",
        "浏览词表星空，或下载词头在本机补算预测。"
      ),
      online: tr("Local server connected", "本地服务已连接"),
      offline: tr("Local server offline", "本地服务未连接"),
      static: tr(
        "Start the local server to install assets, or download manually from",
        "启动本地服务即可安装，也可手动下载资源"
      ),
      reconnect: tr("Reconnect", "重新连接"),
      refresh: tr("Refresh from GitHub", "刷新 GitHub 清单"),
      refreshed: tr("Catalog updated.", "清单已更新。"),
      fallback: tr(
        "GitHub unavailable. Using the local catalog.",
        "暂时无法访问 GitHub，已保留本地清单。"
      ),
      failed: tr(
        "Request failed. Check the server and try again.",
        "操作失败，请检查本地服务后重试。"
      ),
      mirror: tr("GitHub mirror prefix", "GitHub 加速前缀"),
      direct: tr("Optional · direct by default", "选填，默认直连"),
      invalid: tr("Use an HTTP or HTTPS URL.", "请输入 HTTP 或 HTTPS 地址。"),
      tied: tr("Tied", "共享词头"),
      dual: tr("Dual space", "双空间"),
      pending: tr("Coming soon", "待发布"),
      vocab: tr("tokens", "词元"),
      width: tr("dimensions", "维"),
      sky: tr("Universe", "宇宙星空包"),
      heads: tr("Model heads", "词头权重包"),
      output: tr("Output head", "输出头"),
      full: tr("Both heads", "完整双词头"),
      shared: tr("Shared head", "共享词头"),
      download: tr("Download from GitHub", "从 GitHub 下载星空"),
      downloadHead: tr("Download head", "下载词头"),
      open: tr("Open universe", "打开宇宙"),
      copy: tr("Copy compile command", "复制编译命令"),
      copied: tr("Command copied", "命令已复制"),
      remove: tr("Delete local copy", "删除本地缓存"),
      confirm: tr("Confirm delete", "确认删除"),
      close: tr("Close", "关闭"),
      cancel: tr("Cancel", "取消"),
      cancelled: tr("Download cancelled", "下载已取消"),
      cancelling: tr("Cancelling…", "取消中…"),
      installing: tr("Verifying and installing…", "正在校验与安装…"),
      checksum: tr("SHA-256 mismatch. File discarded.", "SHA-256 校验失败，文件已丢弃。"),
      size: tr("Incorrect file size. File discarded.", "文件大小不符，已丢弃。"),
      transfer: tr(
        "Download failed. Check your connection and disk space.",
        "下载失败，请检查网络与磁盘空间。"
      ),
      archive: tr(
        "Invalid or unsafe package. Installation blocked.",
        "资源包无效或不安全，已阻止安装。"
      ),
      local: tr("Local Traces", "本地演示轨迹"),
      stars: tr("Star inspector", "词元星辰详情"),
      library: tr("Local trace folder", "本地轨迹目录"),
      back: tr("Return to trace", "返回轨迹"),
      jump: tr("Jump to token", "跳转到词元"),
      previous: tr("Previous tokens", "前一组词元"),
      next: tr("Next tokens", "后一组词元"),
    },
    sky: {
      trajectory: tr("Trajectory", "轨迹模式"),
      universe: tr("Universe", "宇宙模式"),
      loading: tr("Mapping the vocabulary…", "正在载入词表星云…"),
      missing: tr(
        "Import the trace, .universe.json and .universe.bin together.",
        "请同时导入轨迹文件、.universe.json 和 .universe.bin。"
      ),
      unavailable: tr(
        "Could not load the matching star map. Check the pack or local backend.",
        "无法载入匹配的星图，请检查星空包或本地后端。"
      ),
      legacy: tr(
        "This trace has no vocabulary coordinates. Recompile its raw capture with --hf-model and --universe.",
        "此轨迹没有词表坐标。请用原始抓包加 --hf-model 和 --universe 重新编译。"
      ),
      back: tr("Return to trajectory", "返回轨迹模式"),
      output: tr("Output", "输出词表"),
      input: tr("Input", "输入嵌入"),
      tied: tr("Tied embeddings", "共享嵌入矩阵"),
      space: tr("Vocabulary space", "词表空间"),
      stars: tr("stars", "颗星"),
      sample: tr("Sample", "抽样"),
      full: tr("Full vocabulary", "全词表"),
      load: (n: string) => tr("Load all " + n + " stars", "加载全量 " + n + " 颗星"),
      local: tr("Local backend", "本地后端"),
      layers: tr("Overlays", "叠加图层"),
      overlay: tr("Decode trajectory", "叠加解码轨迹"),
      spot: tr("Thinking searchlight", "思考探照灯"),
      radius: tr("Radius", "探照灯半径"),
      filters: tr("Star categories", "星云类别"),
      all: tr("All", "全部"),
      solo: tr("Solo", "独显"),
      categories: [
        tr("CJK", "中日韩文字"),
        tr("Latin", "拉丁字母"),
        tr("Digits", "数字"),
        tr("Code & symbols", "代码与符号"),
        tr("Special", "特殊词元"),
        tr("Other", "其他"),
      ],
      placeholder: tr("Search text or #ID", "搜索词元或 #ID"),
      noMatch: tr("No match in this star map", "当前星图中未找到匹配词元"),
      pick: tr(
        "Select a star or search to explore its neighbors.",
        "点击星辰或搜索词元，查看相邻星团。"
      ),
      near: tr("Searchlight neighbors", "探照灯邻近词元"),
      cluster: tr("Nearest stars", "最近邻星团"),
      distance: tr("3D distance", "三维距离"),
      coord: tr("3D coordinates", "三维坐标"),
      details: tr("Selected star", "已选星辰"),
      noStars: tr("Enable a category to see stars.", "请选择一个星云类别。"),
      help: tr(
        "Distances use the same 3D projection as the trajectory. They do not measure full-space similarity.",
        "距离基于与轨迹相同的三维投影，不能代表高维空间中的相似度。"
      ),
      explore: tr("Explore vocabulary", "自由探索词表"),
      cancel: tr("Clear selection", "取消选中"),
      unlock: tr("Select a neighbor to fly there", "点击邻近词元飞往该处"),
      gestures: tr(
        "Drag to rotate · Scroll to zoom · Click a star to fly",
        "拖动旋转 · 滚轮缩放 · 点击星辰飞往该处"
      ),
      fly: tr("Fly to token", "飞向词元"),
    },
    title: tr("3D residual stream", "三维残差流"),
    help: tr("How to read the scene", "如何阅读这幅图"),
    guide: [
      tr(
        "Press U to explore the vocabulary. Use / to search for a token or #ID. The searchlight tracks the active step in vocabulary PCA space.",
        "按 U 探索词表宇宙，按 / 搜索词元或 #ID。探照灯在词表主成分空间中跟踪当前子步。"
      ),
      tr(
        "Choose a generated token. The pair above the sphere shows the input and the sampled output for this decode step.",
        "选择一个生成词元。球体上方显示本次解码的输入词元、实际输出和输出概率。"
      ),
      tr(
        "Start at h₀. Each arrow adds one update to the residual stream. Layers are numbered from 0. Choose Focus to follow the current step.",
        "从词嵌入 h₀ 出发，每支箭头代表一次残差更新。层号从 0 开始。点击「聚焦」可放大并跟随当前子步。"
      ),
      tr(
        "Logit Lens reads the prediction at each layer boundary. The gold anchor is the final top prediction. Sampling can select a different output.",
        "逐层预测显示每层结束时的预测分布。金色锚点对应最终概率最高的词元，采样结果可能与它不同。"
      ),
    ],
    diagnostic: tr("Backend response", "后端原始响应"),
    sample: tr("Select a trace", "选择轨迹样本"),
    mock: tr("Mock", "模拟"),
    real: tr("Real PyTorch", "PyTorch 实测"),
    layers: (n: number) => tr(`${n} layers`, `${n} 层`),
    hiddenSize: tr("Hidden size", "隐藏维度"),
    dense: tr("Dense", "稠密模型"),
    hybrid: tr("Hybrid", "混合注意力"),
    prompt: tr("Prompt", "提示词"),
    decode: tr("Generated", "生成词元"),
    token: tr("Token", "词元"),
    step: tr("Step", "步骤"),
    load: tr("Import", "导入"),
    loadHint: tr(
      "Choose a trace JSON file, optionally with its .universe.json and .universe.bin",
      "选择或拖入轨迹 JSON，可同时导入 .universe.json 和 .universe.bin"
    ),
    export: tr("Export", "导出"),
    exportHint: tr(
      "Export this trace as JSON for offline playback",
      "将当前轨迹导出为 JSON 以便离线回放"
    ),
    live: tr("Live Decode", "实时解码"),
    liveHint: tr(
      "Stream tokens from a local PyTorch or simulated model",
      "接收本地 PyTorch 或模拟模型推送的词元"
    ),
    connecting: tr("Connecting…", "连接中…"),
    follow: tr("Follow", "跟随"),
    followHint: tr("Follow the latest generated token", "自动跟随最新生成的词元"),
    stop: tr("Stop", "停止"),
    close: tr("Close", "关闭"),
    loading: tr("Loading residual stream…", "正在加载残差流…"),
    retry: tr("Retry sample", "重新加载样本"),
    drop: tr("Drop a trace JSON file to open it", "松开鼠标以导入轨迹 JSON 文件"),
    supported: tr(
      "TraceDocument v1.0.0 · Hybrid MoE and dense models",
      "TraceDocument v1.0.0 · 支持混合专家模型与稠密模型"
    ),
    errors: {
      sample: tr(
        "Could not load the sample. Check the connection and retry.",
        "无法加载样本，请检查连接后重试。"
      ),
      read: tr("Could not read the file.", "无法读取文件。"),
      json: tr("This file is not valid JSON.", "文件内容不是有效的 JSON。"),
      schema: tr(
        "Expected a TraceDocument with schema version 1.0.0.",
        "请选择版本为 1.0.0 的 TraceDocument 文件。"
      ),
      model: tr("Model or prompt metadata is incomplete.", "模型或提示词元数据不完整。"),
      empty: tr("No decoded tokens were found in this trace.", "轨迹中没有可用的解码词元。"),
      token: tr("Invalid token or layer data.", "词元或层数据无效。"),
      projection: tr(
        "A projection is missing or contains invalid coordinates.",
        "投影视图缺失或坐标无效。"
      ),
      connect: tr(
        "Cannot connect to the decode service. Check the address and start the backend with make dev.",
        "无法连接解码服务。请检查地址并用 make dev 启动后端。"
      ),
      disconnected: tr(
        "The stream ended before the trace was complete.",
        "连接提前断开，未收到完整轨迹。"
      ),
      protocol: tr("Unexpected data from the decode service.", "解码服务返回了异常数据。"),
      decode: tr(
        "Decode failed. Check the model path, runtime and backend log.",
        "解码失败，请检查模型路径、运行环境及后端日志。"
      ),
    },
    controls: tr("View controls", "视图控制"),
    collapse: tr("Collapse", "收起"),
    expand: tr("Expand", "展开"),
    projection: tr("Projection", "投影模式"),
    modes: {
      semantic_target: tr("Semantic", "语义目标轴"),
      global_pca: tr("Global PCA", "全局 PCA"),
      layer_pca: tr("Local PCA", "局部 PCA"),
    },
    geometry: tr("Geometry", "几何参考轴"),
    geometryHelp: tr(
      "With no vocabulary anchors, the axes follow the start, final and middle states.",
      "未记录词表锚点，按起点、终点和中间状态的方向构建正交参考轴。"
    ),
    modeHelp: {
      semantic_target: tr(
        "Axes follow the input and the two leading predictions, orthogonalized in order.",
        "依次将输入词和概率最高的两个候选词正交化，构成三条语义轴。"
      ),
      global_pca: tr(
        "One basis across all tokens and layers lets you compare paths directly.",
        "所有词元和层共用一组主成分轴，可直接比较不同词元的轨迹。"
      ),
      layer_pca: tr(
        "Axes capture the largest changes across layers for this token alone.",
        "仅使用当前词元各层的残差，提取变化最大的三个方向。"
      ),
    },
    axis: (label: string) =>
      label
        .replace(/^Start \(h0\)/, tr("Start (h₀)", "起点 (h₀)"))
        .replace(/^Final \(hL\)/, tr("Final (hL)", "终点 (hL)"))
        .replace(/^Midpoint/, tr("Midpoint", "中间状态"))
        .replace(/^Input(?= |$)/, input)
        .replace(/^Top-1(?= |$)/, top1)
        .replace(/^Top-2(?= |$)/, top2)
        .replace(/^Global PC(?=\d)/, tr("Global PC", "全局主成分 "))
        .replace(/^Local PC(?=\d)/, tr("Local PC", "局部主成分 "))
        .replace(/^Axis /, tr("Axis ", "坐标轴 ")),
    basis: tr("Projection details", "投影详情"),
    ortho: tr("Orthogonality error", "正交误差"),
    normalization: tr("Normalization", "归一化"),
    norms: {
      unit_sphere: tr("Unit sphere", "单位球面"),
      rms_norm: tr("RMS norm", "均方根归一化"),
      none: tr("Raw values", "原始值"),
    },
    variance: tr("Explained variance", "解释方差比"),
    vectors: tr("Residual vectors", "残差向量"),
    scene: tr("Scene", "场景"),
    deltanet: tr("DeltaNet attention", "DeltaNet 线性注意力"),
    mechanisms: {
      deltanet: tr("Gated DeltaNet · linear attention", "Gated DeltaNet 线性注意力"),
      qsa: tr("QSA · sparse attention", "QSA 稀疏注意力"),
      standard: tr("Standard attention", "标准注意力"),
    },
    moe: tr("MoE feed-forward", "MoE 前馈网络"),
    split: tr("Split experts", "拆分共享与路由专家"),
    shared: tr("Shared", "共享专家"),
    routed: tr("Routed", "路由专家"),
    anchors: tr("Vocabulary anchors", "词表锚点"),
    anchorLabels: tr("Anchor labels", "锚点标签"),
    sphere: tr("Unit sphere & axes", "单位球面与坐标轴"),
    ghost: tr("Ghost trails", "幽灵轨迹"),
    ghostHint: tr(
      "Show the paths of other tokens. Click an endpoint to switch tokens.",
      "显示其余词元的轨迹，点击终点即可切换词元。"
    ),
    ghostNotice: tr(
      "Switch to Global PCA to compare tokens on the same axes.",
      "切换到全局 PCA，即可在同一坐标系中比较各词元。"
    ),
    preview: tr("Preview future steps", "预览后续轨迹"),
    previewHint: tr(
      "Show upcoming steps dimly in progressive playback.",
      "逐步播放时淡显后续路径。"
    ),
    keys: tr("Shortcuts", "快捷键"),
    space: tr("Space", "空格"),
    play: tr("Play", "播放"),
    pause: tr("Pause", "暂停"),
    playing: tr("Playing", "播放中"),
    paused: tr("Paused", "已暂停"),
    end: tr("Complete", "已完成"),
    reset: tr("Reset", "重置"),
    perspective: tr("Perspective", "透视"),
    front: tr("Front", "正视"),
    top: tr("Top", "顶视"),
    focus: tr("Focus", "聚焦"),
    focusHint: tr("Zoom in and follow the current step", "放大并跟随当前子步"),
    gestures: tr(
      "Drag to rotate · Scroll to zoom · Click a vector to inspect",
      "拖动旋转 · 滚轮缩放 · 点击向量查看详情"
    ),
    layer,
    stage,
    embedding,
    attention,
    ffn,
    ple,
    input,
    top1,
    top2,
    stepLabel: (step: TimelineStep) =>
      step.stage === "h0" ? `h₀ · ${embedding}` : `${layer(step.layerIdx)} · ${stage[step.stage]}`,
    roles: { input, top1, top2, candidate: tr("Candidate", "候选") },
    output: tr("Output", "输出"),
    inspector: tr("Residual inspector", "残差流检视器"),
    norm: tr("L2 norm", "L2 范数"),
    similarity: tr("Cosine to final", "与终态余弦相似度"),
    outputMetrics: tr("Layer output", "层输出"),
    lens: tr("Logit Lens", "逐层预测"),
    lensHelp: tr(
      "Logit Lens applies the output head to this layer’s final residual state.",
      "Logit Lens 用模型输出头读取该层结束时的残差状态，估计下一个词元的分布。"
    ),
    prediction: tr("Leading prediction", "首选预测"),
    initial: tr("At embedding", "初始嵌入"),
    entropy: tr("Shannon entropy", "香农熵"),
    nats: tr("nats", "纳特"),
    noPrediction: tr("L0 · Raw hidden states", "L0 · 原始隐状态抓包"),
    offlineLens: tr(
      "No predictions were recorded. Run this command on the host with the matching model to compute them for each layer.",
      "当前轨迹未记录逐层预测。请在主机上使用匹配的模型运行以下命令，离线补算各层预测。"
    ),
    trends: tr("Across layers", "逐层变化"),
    jump: tr("Click to jump", "点击跳转"),
    experts: tr("MoE experts", "混合专家"),
    weights: tr("Routing weights", "路由专家权重"),
    matrix: tr("Expert activations", "专家激活矩阵"),
    expert: tr("Expert", "专家"),
    idle: tr("Inactive", "未激活"),
    active: (n: number) => tr(`${n} active`, `已激活 ${n} 个`),
    previous: tr("Previous step", "上一步"),
    next: tr("Next step", "下一步"),
    progressive: tr("Progressive", "逐步显示"),
    full: tr("Full path", "完整轨迹"),
    pathHint: tr(
      "Show the path up to this step or the full trajectory",
      "切换显示当前进度或完整轨迹"
    ),
    speed: tr("Playback speed", "播放速度"),
    timeline: tr("Residual stream timeline", "残差流时间轴"),
    liveTitle: tr("Live Decode", "实时解码"),
    online: tr("Connected", "已连接"),
    probing: tr("Checking…", "检测中…"),
    offline: tr("Offline", "未连接"),
    endpoint: tr("Backend address", "后端地址"),
    endpointHelp: tr("Leave blank to use the same-origin proxy", "留空使用同源代理"),
    endpointPlaceholder: tr(
      "Default proxy or http://127.0.0.1:8000",
      "默认代理，或填写 http://127.0.0.1:8000"
    ),
    check: tr("Check", "检测"),
    adapter: tr("Inference engine", "推理引擎"),
    engines: {
      hf: ["PyTorch + Hugging Face", tr("Capture real activations", "捕获真实模型激活值")],
      mock_qwen4: [
        tr("Qwen4-35B mock", "Qwen4-35B 模拟"),
        tr("40 layers · Hybrid MoE + PLE", "40 层 · 混合注意力与 MoE、PLE"),
      ],
      mock_dense: [
        tr("Dense mock", "稠密模型模拟"),
        tr("6 layers · Standard attention", "6 层 · 标准注意力"),
      ],
    },
    modelId: tr("Hugging Face model ID or local path", "Hugging Face 模型标识或本地路径"),
    modelRequired: tr(
      "Enter a model ID or local path for PyTorch.",
      "请填写 PyTorch 模型标识或本地路径。"
    ),
    loaded: tr("Loaded in memory", "已加载到内存"),
    cached: tr("Local Hugging Face cache", "本地 Hugging Face 缓存"),
    recommended: tr("Recommended models", "推荐模型"),
    noTorch: tr("PyTorch unavailable", "未安装 PyTorch"),
    promptRequired: tr("Enter a prompt to start decoding.", "请输入提示词。"),
    mockHint: tr(
      "Mock engines use a preset continuation. The prompt sets the input token and temperature has no effect.",
      "模拟引擎按预设顺序生成词元。提示词决定起点，采样温度不影响结果。"
    ),
    maxTokens: tr("Token limit", "最多生成词元数"),
    temperature: tr("Temperature", "采样温度"),
    invalidNumber: tr(
      "Use 1–64 whole tokens and a temperature between 0 and 5.",
      "词元数须为 1 至 64 的整数，温度范围为 0 至 5。"
    ),
    offlineHint: tr(
      "For offline playback, import or drop a JSON file.",
      "离线回放可直接导入或拖入 JSON 文件。"
    ),
    cancel: tr("Cancel", "取消"),
    start: tr("Start decode", "开始解码"),
  };
}

export const translations = { en: messages("en"), zh: messages("zh") };
export type ErrorKey = keyof typeof translations.en.errors;
