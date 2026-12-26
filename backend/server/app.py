"""FastAPI application for TokenOrbit.

REST endpoints:
  - GET  /health                    Service health & schema version
  - GET  /api/v1/schema             JSON Schema generated from `TraceDocument`
  - GET  /api/v1/models             Builtin adapters, runtime hardware, cached/local HF models, recommended models
  - GET  /api/v1/traces/sample      Cached default Qwen4-35B-A3B mock trace
  - GET  /api/v1/catalog           Release catalog, local bundles and download progress
  - GET  /api/v1/local-traces      Summaries of local-only captures
  - GET  /api/v1/universe/meta     Vocabulary map description and projection basis
  - GET  /api/v1/universe/binary   Packed vocabulary stars and UTF-8 dictionary
  - POST /api/v1/traces/mock        Backward-compatible mock trace endpoint
  - POST /api/v1/traces/generate    Unified trace generator (`mock_qwen4` | `mock_dense` | `hf`)

WebSocket endpoint:
  - WS   /ws/v1/trace               Real-time streaming decode push:
      1. {"type": "init", "trace_id": ..., "model": ..., "prompt": ..., "prompt_tokens": ...}
      2. {"type": "token", "step_index": i, "token": TokenTrace}
      3. {"type": "complete", "trace": TraceDocument}
      4. {"type": "error", "message": ...}
"""

from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ValidationError

from adapters.mock_qwen4 import MockDenseAdapter, MockQwen4Adapter
from core.schema import (
    TRACE_SCHEMA_VERSION,
    NormalizationMode,
    ProjectionMode,
    TraceDocument,
)
from core.trace_builder import StreamingTraceAssembler

from .asset_hub import AssetHub, asset_router
from .model_manager import (
    RECOMMENDED_MODELS,
    ModelManager,
    default_model_manager,
    runtime_capabilities,
    scan_local_hf_cache,
)
from .universe import UniverseCache, universe_router


class MockTraceRequest(BaseModel):
    adapter: Literal["qwen4", "dense"] = "qwen4"
    prompt: str | None = None
    num_tokens: int = Field(default=12, ge=1, le=64)
    seed: int = 42
    normalization: NormalizationMode = "unit_sphere"
    default_projection: ProjectionMode = "semantic_target"


class GenerateTraceRequest(BaseModel):
    adapter: Literal["mock_qwen4", "mock_dense", "hf"] = "mock_qwen4"
    model_id: str | None = None
    prompt: str | None = None
    max_new_tokens: int = Field(default=12, ge=1, le=64)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    seed: int = 42
    device: str = "auto"
    dtype: str = "auto"
    normalization: NormalizationMode = "unit_sphere"
    default_projection: ProjectionMode = "semantic_target"


@lru_cache(maxsize=1)
def _default_sample_trace() -> TraceDocument:
    return MockQwen4Adapter().generate_trace(num_tokens=12, seed=42)


_SENTINEL = object()


def _next_or_sentinel(iterator: Any) -> Any:
    try:
        return next(iterator)
    except StopIteration:
        return _SENTINEL


def create_app(
    model_manager: ModelManager | None = None, *, asset_hub: AssetHub | None = None
) -> FastAPI:
    manager = model_manager or default_model_manager

    application = FastAPI(
        title="TokenOrbit API",
        version="0.2.0",
        description="3D Residual Stream Visualization & Live PyTorch/HF Streaming API",
    )
    application.state.model_manager = manager
    universe_cache = UniverseCache(manager)
    hub = asset_hub or AssetHub()
    application.state.asset_hub = hub
    application.include_router(asset_router(hub))
    application.include_router(universe_router(universe_cache, hub))

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "tokenorbit-backend",
            "schema_version": TRACE_SCHEMA_VERSION,
        }

    @application.get("/api/v1/schema")
    def get_trace_schema() -> dict[str, Any]:
        return TraceDocument.model_json_schema()

    @application.get("/api/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "runtime": runtime_capabilities(),
            "builtin_adapters": [
                {
                    "id": "mock_qwen4",
                    "name": "Qwen4-35B-A3B (Mock)",
                    "description": "40L 3:1 hybrid [DeltaNet + QSA], 256-choose-8 MoE + 1 shared expert, shallow PLE.",
                },
                {
                    "id": "mock_dense",
                    "name": "Dense-Small-6L (Mock)",
                    "description": "Compact 6-layer standard Dense Transformer for baseline testing.",
                },
            ],
            "cached_models": manager.cached_models(),
            "local_hf_models": scan_local_hf_cache(),
            "recommended_models": RECOMMENDED_MODELS,
        }

    @application.get("/api/v1/traces/sample", response_model=TraceDocument)
    def get_sample_trace() -> TraceDocument:
        return _default_sample_trace()

    @application.post("/api/v1/traces/mock", response_model=TraceDocument)
    def generate_mock_trace(req: MockTraceRequest) -> TraceDocument:
        adapter = MockQwen4Adapter() if req.adapter == "qwen4" else MockDenseAdapter()
        return adapter.generate_trace(
            prompt=req.prompt,
            num_tokens=req.num_tokens,
            seed=req.seed,
            normalization=req.normalization,
            default_projection=req.default_projection,
        )

    @application.post("/api/v1/traces/generate", response_model=TraceDocument)
    def generate_trace(req: GenerateTraceRequest) -> TraceDocument:
        try:
            adapter = manager.resolve_adapter(
                req.adapter,
                model_id=req.model_id,
                device=req.device,
                dtype=req.dtype,
            )
            return adapter.generate_trace(
                prompt=req.prompt,
                num_tokens=req.max_new_tokens,
                seed=req.seed,
                temperature=req.temperature,
                top_p=req.top_p,
                universes=universe_cache.for_trace(req),
                normalization=req.normalization,
                default_projection=req.default_projection,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.websocket("/ws/v1/trace")
    async def ws_stream_trace(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            payload = await websocket.receive_json()
            try:
                req = GenerateTraceRequest.model_validate(payload)
            except ValidationError as exc:
                await websocket.send_json({"type": "error", "message": str(exc)})
                await websocket.close(code=1008)
                return

            adapter = await asyncio.to_thread(
                manager.resolve_adapter,
                req.adapter,
                model_id=req.model_id,
                device=req.device,
                dtype=req.dtype,
            )
            init, token_iter = await asyncio.to_thread(
                lambda: adapter.stream_raw_tokens(
                    prompt=req.prompt,
                    num_tokens=req.max_new_tokens,
                    seed=req.seed,
                    temperature=req.temperature,
                    top_p=req.top_p,
                )
            )

            await websocket.send_json(
                {
                    "type": "init",
                    "trace_id": init.trace_id,
                    "model": init.model.model_dump(mode="json"),
                    "prompt": init.prompt,
                    "prompt_tokens": [t.model_dump(mode="json") for t in init.prompt_tokens],
                }
            )

            assembler = StreamingTraceAssembler(
                trace_id=init.trace_id,
                model=init.model,
                prompt=init.prompt,
                prompt_tokens=init.prompt_tokens,
                normalization=req.normalization,
                default_projection=req.default_projection,
                logit_lens=init.logit_lens,
                universes=await asyncio.to_thread(universe_cache.for_trace, req),
            )

            try:
                while True:
                    raw_tok = await asyncio.to_thread(_next_or_sentinel, token_iter)
                    if raw_tok is _SENTINEL:
                        break
                    tok_trace = await asyncio.to_thread(assembler.push, raw_tok)
                    await websocket.send_json(
                        {
                            "type": "token",
                            "step_index": tok_trace.step_index,
                            "token": tok_trace.model_dump(mode="json"),
                        }
                    )
            finally:
                close_fn = getattr(token_iter, "close", None)
                if callable(close_fn):
                    close_fn()

            final_doc = await asyncio.to_thread(assembler.finalize)
            await websocket.send_json(
                {
                    "type": "complete",
                    "trace": final_doc.model_dump(mode="json"),
                }
            )
            await websocket.close(code=1000)
        except WebSocketDisconnect:
            return
        except Exception as exc:
            try:
                await websocket.send_json({"type": "error", "message": str(exc)})
                await websocket.close(code=1011)
            except Exception:
                pass

    return application


app = create_app()
