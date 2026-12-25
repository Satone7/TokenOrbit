"""FastAPI application skeleton for TokenOrbit.

Exposes:
  - GET  /health                   Service health & version check
  - GET  /api/v1/schema            JSON Schema generated from `TraceDocument`
  - GET  /api/v1/traces/sample     Cached default Qwen4-35B-A3B mock trace
  - POST /api/v1/traces/mock       Generate a fresh mock trace (qwen4 or dense)
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from adapters.mock_qwen4 import MockDenseAdapter, MockQwen4Adapter
from core.schema import (
    TRACE_SCHEMA_VERSION,
    NormalizationMode,
    ProjectionMode,
    TraceDocument,
)


class MockTraceRequest(BaseModel):
    adapter: Literal["qwen4", "dense"] = "qwen4"
    prompt: str | None = None
    num_tokens: int = Field(default=12, ge=1, le=64)
    seed: int = 42
    normalization: NormalizationMode = "unit_sphere"
    default_projection: ProjectionMode = "semantic_target"


@lru_cache(maxsize=1)
def _default_sample_trace() -> TraceDocument:
    return MockQwen4Adapter().generate_trace(num_tokens=12, seed=42)


def create_app() -> FastAPI:
    application = FastAPI(
        title="TokenOrbit API",
        version="0.1.0",
        description="3D Residual Stream Visualization API for LLM Decode Trajectories",
    )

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
    def get_trace_schema() -> dict:
        return TraceDocument.model_json_schema()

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

    return application


app = create_app()
