"""Lightweight in-memory HF model cache and local HuggingFace hub cache scanner."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from adapters.base import BaseModelAdapter
from adapters.hf_transformers import HFTransformersAdapter, resolve_device
from adapters.mock_qwen4 import MockDenseAdapter, MockQwen4Adapter

RECOMMENDED_MODELS: list[dict[str, Any]] = [
    {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "family": "qwen2",
        "params": "0.5B",
        "role": "lightweight_smoke",
        "description": "Lightweight dense Transformer ideal for quick local Apple Silicon MPS/CPU smoke tests.",
    },
    {
        "model_id": "Qwen/Qwen3-0.6B",
        "family": "qwen3",
        "params": "0.6B",
        "role": "lightweight_smoke",
        "description": "Compact modern Qwen3 dense model with clean residual geometry and fast decode.",
    },
    {
        "model_id": "Qwen/Qwen4-35B-A3B",
        "family": "qwen4",
        "params": "35B-A3B (MoE)",
        "role": "benchmark_target",
        "description": "Target benchmark architecture: 40L 3:1 hybrid [Gated DeltaNet + QSA], 256-choose-8 MoE + 1 shared expert, shallow PLE.",
    },
]


def runtime_capabilities() -> dict[str, Any]:
    """Report installed PyTorch / Transformers runtime and hardware accelerator availability."""
    info: dict[str, Any] = {
        "torch_available": False,
        "torch_version": None,
        "transformers_version": None,
        "cuda_available": False,
        "mps_available": False,
        "default_device": "cpu",
    }
    try:
        import torch

        info["torch_available"] = True
        info["torch_version"] = str(torch.__version__)
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["mps_available"] = bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
        info["default_device"] = str(resolve_device("auto"))
    except Exception:
        pass

    # Opening the dialog and starting a first decode can hit separate threads.
    # Read package metadata without racing the lazy Transformers module import.
    try:
        info["transformers_version"] = version("transformers")
    except PackageNotFoundError:
        pass

    return info


def _resolve_hf_hub_cache_dirs(extra_dir: Path | None = None) -> list[Path]:
    dirs: list[Path] = []
    if extra_dir is not None:
        dirs.append(extra_dir)
    for env_var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.environ.get(env_var)
        if val:
            dirs.append(Path(val).expanduser())
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        dirs.append(Path(hf_home).expanduser() / "hub")
    dirs.append(Path.home() / ".cache" / "huggingface" / "hub")

    unique: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        try:
            resolved = d.resolve()
        except OSError:
            resolved = d
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def scan_local_hf_cache(cache_dir: Path | None = None) -> list[dict[str, Any]]:
    """Scan local HuggingFace hub cache directories for downloaded model repositories."""
    found: dict[str, dict[str, Any]] = {}

    for root in _resolve_hf_hub_cache_dirs(cache_dir):
        if not root.exists() or not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            snapshots_dir = entry / "snapshots"
            if not snapshots_dir.is_dir():
                continue
            snapshot_candidates = [
                p for p in snapshots_dir.iterdir() if p.is_dir() and (p / "config.json").exists()
            ]
            if not snapshot_candidates:
                continue
            # Pick most recently modified snapshot containing config.json
            latest = max(snapshot_candidates, key=lambda p: p.stat().st_mtime)
            model_id = entry.name[len("models--") :].replace("--", "/")
            if model_id in found:
                continue

            # Approximate disk footprint from blobs/ (avoiding slow symlink double-count)
            blobs_dir = entry / "blobs"
            size_bytes = 0
            if blobs_dir.is_dir():
                for blob in blobs_dir.iterdir():
                    if blob.is_file():
                        try:
                            size_bytes += blob.stat().st_size
                        except OSError:
                            pass

            found[model_id] = {
                "model_id": model_id,
                "snapshot_path": str(latest),
                "cache_root": str(root),
                "size_mb": round(size_bytes / (1024.0 * 1024.0), 1),
            }

    return list(found.values())


class ModelManager:
    """Thread-safe LRU cache for loaded `HFTransformersAdapter` instances."""

    def __init__(self, max_cached: int = 2) -> None:
        if max_cached < 1:
            raise ValueError("max_cached must be >= 1")
        self._max_cached = max_cached
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, str, str], HFTransformersAdapter] = OrderedDict()

    def register_instance(
        self,
        model_id: str,
        adapter: HFTransformersAdapter,
        *,
        device: str = "auto",
        dtype: str = "auto",
    ) -> None:
        """Manually register a pre-loaded HF adapter (useful for tests or warmup)."""
        key = (model_id, device, dtype)
        with self._lock:
            self._cache[key] = adapter
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_cached:
                self._cache.popitem(last=False)

    def get_hf_adapter(
        self,
        model_id: str,
        *,
        device: str = "auto",
        dtype: str = "auto",
    ) -> HFTransformersAdapter:
        """Return a cached `HFTransformersAdapter` or load and cache it on demand."""
        key = (model_id, device, dtype)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            # Also match an already-registered model_id under ("auto", "auto") when requested with default args
            for existing_key, existing_adapter in self._cache.items():
                if existing_key[0] == model_id and device == "auto" and dtype == "auto":
                    self._cache.move_to_end(existing_key)
                    return existing_adapter

        # Load outside lock so other endpoints (e.g. /health, /models) stay responsive
        adapter = HFTransformersAdapter(model_id=model_id, device=device, dtype=dtype)
        with self._lock:
            self._cache[key] = adapter
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_cached:
                self._cache.popitem(last=False)
        return adapter

    def resolve_adapter(
        self,
        adapter_name: str,
        *,
        model_id: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
    ) -> BaseModelAdapter:
        """Resolve unified adapter specifier (`mock_qwen4`, `mock_dense`, `hf`)."""
        norm_name = adapter_name.strip().lower()
        if norm_name in ("mock_qwen4", "qwen4"):
            return MockQwen4Adapter()
        if norm_name in ("mock_dense", "dense"):
            return MockDenseAdapter()
        if norm_name == "hf":
            if not model_id:
                raise ValueError("`model_id` is required when adapter='hf'")
            return self.get_hf_adapter(model_id, device=device, dtype=dtype)
        raise ValueError(
            f"Unsupported adapter {adapter_name!r}. Expected 'mock_qwen4', 'mock_dense', or 'hf'."
        )

    def cached_instance(self, model_id: str) -> HFTransformersAdapter | None:
        """Look up an existing adapter without triggering a model load."""
        with self._lock:
            return next((a for k, a in self._cache.items() if k[0] == model_id), None)

    def cached_models(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "model_id": model_id,
                    "device": str(adapter.device),
                    "dtype": str(adapter.dtype),
                    "num_layers": adapter.metadata.num_layers,
                    "hidden_size": adapter.metadata.hidden_size,
                    "is_moe": adapter.metadata.is_moe,
                    "has_ple": adapter.metadata.has_ple,
                }
                for (model_id, _, _), adapter in self._cache.items()
            ]

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


default_model_manager = ModelManager()
