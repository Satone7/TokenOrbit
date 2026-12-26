"""Bounded per-app cache. Neither GET endpoint instantiates a transformer model."""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from core.schema import NormalizationMode
from core.universe import (
    Space,
    Universe,
    build_weight_universes,
    encode_universe_pack,
    load_hf_universes,
    mock_universes,
)

from .asset_hub import AssetHub, local_origin
from .model_manager import ModelManager


class UniverseCache:
    def __init__(self, manager: ModelManager):
        self.manager = manager
        self.lock = threading.RLock()
        self.frames = OrderedDict()
        self.packs = OrderedDict()

    def frames_for(
        self, adapter, model_id, normalization, seed=42, prompt=None, basis_id=None, revision=None
    ):
        key = (
            (adapter, None, normalization, seed, prompt)
            if adapter != "hf"
            else (adapter, model_id, normalization, revision)
        )
        with self.lock:
            if basis_id:
                # Live mock captures can have a private prompt. Look up the
                # already generated frame by digest without putting prompts in URLs.
                for k, spaces in reversed(self.frames.items()):
                    if (k == key or (adapter != "hf" and k[:3] == key[:3])) and any(
                        u.basis_id == basis_id for u in spaces.values()
                    ):
                        self.frames.move_to_end(k)
                        return spaces
            if key in self.frames:
                self.frames.move_to_end(key)
                return self.frames[key]
            if adapter != "hf":
                result = mock_universes(
                    adapter, seed=seed, prompt=prompt, normalization=normalization
                )
            else:
                if not model_id:
                    raise ValueError("model_id is required for HF vocabulary")
                sample = (
                    Path(__file__).resolve().parents[2]
                    / "frontend/public/samples/real-qwen-smoke.universe.json"
                )
                pinned = json.loads(sample.read_text())["spaces"] if sample.is_file() else None
                try:
                    result = load_hf_universes(model_id, normalization, pinned=pinned)
                except ValueError:
                    # In-process adapters may have no files (tests and embedded runtimes).
                    loaded = self.manager.cached_instance(model_id)
                    if loaded is None:
                        raise
                    emb = loaded.probe.embed_tokens.weight
                    head = getattr(loaded.probe.lm_head, "weight", emb)
                    weights = {"input": emb}
                    if head.data_ptr() != emb.data_ptr():
                        weights["output"] = head
                    result = build_weight_universes(
                        weights, loaded.tokenizer, normalization, pinned
                    )
            self.frames[key] = result
            if len(self.frames) > 4:
                self.frames.popitem(last=False)
            return result

    def for_trace(self, req) -> dict[Space, Universe] | None:
        try:
            return self.frames_for(
                req.adapter, req.model_id, req.normalization, req.seed, req.prompt
            )
        except (ValueError, OSError, AttributeError, RuntimeError, TypeError, KeyError) as exc:
            # Unsupported weight layouts must not prevent legacy decoding.
            logging.getLogger(__name__).warning("Vocabulary projection unavailable: %s", exc)
            return None

    def get(self, adapter, model_id, space, limit, normalization, basis_id, revision=None):
        with self.lock:
            frames = self.frames_for(
                adapter, model_id, normalization, basis_id=basis_id, revision=revision
            )
            if space not in frames and not frames["output"].is_tied:
                raise ValueError("The input embedding shard is not installed")
            u = frames.get(space, frames["output"])
            if basis_id and u.basis_id != basis_id:
                raise ValueError("Trace and vocabulary basis IDs differ")
            # Equal PCA bases can still have different token dictionaries or roles.
            key = (u, limit)
            if key not in self.packs:
                meta, data = encode_universe_pack(u, limit)
                self.packs[key] = ({**meta, "available_spaces": list(frames)}, data)
                if len(self.packs) > 8:
                    self.packs.popitem(last=False)
            self.packs.move_to_end(key)
            return self.packs[key]


def universe_router(cache: UniverseCache, hub: AssetHub) -> APIRouter:
    router = APIRouter()

    def resolve(
        request: Request,
        adapter: Literal["mock_qwen4", "mock_dense", "hf", "catalog", "local"] = "mock_qwen4",
        model_id: str | None = None,
        space: Space = "output",
        max_points: int = Query(0, ge=0),
        normalization: NormalizationMode = "unit_sphere",
        basis_id: str | None = None,
    ):
        try:
            revision = None
            if adapter in ("catalog", "local"):
                local_origin(request)
                result = hub.map_or_head(
                    adapter, model_id or "", space, max_points, normalization, basis_id
                )
                if not isinstance(result, Path):
                    return result
                adapter, model_id = "hf", str(result)
                revision = result.stat().st_mtime_ns
            return cache.get(
                adapter, model_id, space, max_points, normalization, basis_id, revision
            )
        except (ValueError, OSError, RuntimeError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    pack_dependency = Depends(resolve)

    @router.get("/api/v1/universe/meta")
    def metadata(pack=pack_dependency):
        return pack[0]

    @router.get(
        "/api/v1/universe/binary",
        response_class=Response,
        responses={200: {"content": {"application/octet-stream": {}}}},
    )
    def binary(pack=pack_dependency):
        meta, data = pack
        return Response(
            data,
            media_type="application/octet-stream",
            headers={"X-Universe-Basis": meta["basis_id"], "Cache-Control": "private, no-cache"},
        )

    return router
