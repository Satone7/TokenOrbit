import type {
  ModelMetadata,
  NormalizationMode,
  ProjectionMode,
  TokenRef,
  TokenTrace,
  TraceDocument,
} from "@shared/schema";

export type LiveAdapterType = "hf" | "mock_qwen4" | "mock_dense";

export interface RuntimeCapabilities {
  torch_available: boolean;
  torch_version: string | null;
  transformers_version: string | null;
  cuda_available: boolean;
  mps_available: boolean;
  default_device: string;
}

export interface BuiltinAdapterInfo {
  id: string;
  name: string;
  description: string;
}

export interface CachedModelInfo {
  model_id: string;
  device: string;
  dtype: string;
  num_layers: number;
  hidden_size: number;
  is_moe: boolean;
  has_ple: boolean;
}

export interface LocalHFModelInfo {
  model_id: string;
  snapshot_path: string;
  cache_root: string;
  size_mb: number;
}

export interface RecommendedModelInfo {
  model_id: string;
  family: string;
  params: string;
  role: string;
  description: string;
}

export interface ModelsResponse {
  runtime: RuntimeCapabilities;
  builtin_adapters: BuiltinAdapterInfo[];
  cached_models: CachedModelInfo[];
  local_hf_models: LocalHFModelInfo[];
  recommended_models: RecommendedModelInfo[];
}

export interface LiveDecodeParams {
  adapter: LiveAdapterType;
  model_id: string;
  prompt: string;
  max_new_tokens: number;
  temperature: number;
  top_p: number;
  seed: number;
  device: string;
  dtype: string;
  normalization: NormalizationMode;
  default_projection: ProjectionMode;
  followLatest: boolean;
  backendUrl: string;
}

export interface LiveStreamStatus {
  active: boolean;
  connecting: boolean;
  receivedCount: number;
  targetCount: number;
  modelName: string;
  followLatest: boolean;
}

export type WsTraceMessage =
  | {
      type: "init";
      trace_id: string;
      model: ModelMetadata;
      prompt: string;
      prompt_tokens: TokenRef[];
    }
  | {
      type: "token";
      step_index: number;
      token: TokenTrace;
    }
  | {
      type: "complete";
      trace: TraceDocument;
    }
  | {
      type: "error";
      message: string;
    };

/**
 * Derive REST base URL and WebSocket URL from an optional custom backend address.
 * Empty string defaults to same-origin (proxied cleanly via Vite dev server or reverse proxy).
 */
export function resolveBackendUrls(customBaseUrl: string): {
  restBase: string;
  wsTraceUrl: string;
} {
  const trimmed = customBaseUrl.trim().replace(/\/+$/, "");
  if (!trimmed) {
    const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return {
      restBase: "",
      wsTraceUrl: `${wsProto}//${window.location.host}/ws/v1/trace`,
    };
  }

  let normalized = trimmed;
  if (!/^https?:\/\//i.test(normalized) && !/^wss?:\/\//i.test(normalized)) {
    normalized = `http://${normalized}`;
  }

  const restBase = normalized
    .replace(/^ws:\/\//i, "http://")
    .replace(/^wss:\/\//i, "https://");
  const wsBase = restBase
    .replace(/^http:\/\//i, "ws://")
    .replace(/^https:\/\//i, "wss://");

  return {
    restBase,
    wsTraceUrl: `${wsBase}/ws/v1/trace`,
  };
}
