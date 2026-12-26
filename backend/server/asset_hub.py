"""On-demand release assets with bounded streaming and atomic per-bundle installs."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tarfile
import threading
import time
from dataclasses import asdict, dataclass
from http.client import HTTPException as TransportError
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from fastapi import APIRouter, Depends, HTTPException
from fastapi import Request as WebRequest
from fastapi.responses import FileResponse
from pydantic import BaseModel, field_validator

from core.head_packager import META_FILES, UNIVERSE_FILES
from core.model_catalog import (
    CATALOG_PATH,
    Asset,
    Bundle,
    Catalog,
    CatalogModel,
    Slug,
    http_url,
)
from core.raw_lens import Checkpoint
from core.universe import (
    Universe,
    decode_universe_pack,
    encode_universe_pack,
    restore_projector,
)

from .local_traces import LocalTraces, adjacent_map

REMOTE_CATALOG = (
    "https://raw.githubusercontent.com/Satone7/TokenOrbit/main/assets/model-catalog.json"
)
ACTIVE = {"downloading", "installing", "cancelling"}
CHUNK = 256 * 1024


class Mirror(BaseModel):
    mirror_prefix: str | None = None

    @field_validator("mirror_prefix")
    @classmethod
    def prefix(cls, value):
        return http_url(value.strip()) if value and value.strip() else None


class Download(Mirror):
    slug: Slug
    bundle: Bundle


class Cancel(BaseModel):
    slug: Slug


def _open(url: str, prefix: str | None):
    if prefix:
        url = prefix + ("" if prefix.endswith(("/", "=")) else "/") + url
    return urlopen(
        Request(
            http_url(url),
            headers={"User-Agent": "TokenOrbit-Model-Hub/1", "Accept-Encoding": "identity"},
        ),
        timeout=15,
    )


@dataclass
class Progress:
    slug: str
    bundle: Bundle
    total_bytes: int
    status: str = "downloading"
    current_file: str = ""
    downloaded_bytes: int = 0
    mb_per_second: float = 0
    error: str = ""

    def snapshot(self):
        return {**asdict(self), "percent": round(100 * self.downloaded_bytes / self.total_bytes, 2)}


class InstallError(ValueError):
    """A short, translatable cause for the downloader UI."""


def _extract(archive: Path, target: Path, allowed: set[str], stop: threading.Event):
    # All release members are flat. Only create new files in an empty staging
    # directory, never follow archive links or use tarfile.extractall().
    size = 0
    with tarfile.open(archive, "r|gz") as tar:
        for entry in tar:
            if stop.is_set():
                raise InstallError("cancelled")
            if entry.name not in allowed or not entry.isfile() or entry.size < 0:
                raise InstallError("unsafe_archive")
            size += entry.size
            if size > 512 * 1024 * 1024:
                raise InstallError("unsafe_archive")
            src = tar.extractfile(entry)
            if src is None:
                raise InstallError("invalid_archive")
            with src, (target / entry.name).open("xb") as f:
                while block := src.read(CHUNK):
                    if stop.is_set():
                        raise InstallError("cancelled")
                    f.write(block)


def _finish_head(folder: Path, model: CatalogModel, bundle: Bundle):
    from safetensors import safe_open

    index = folder / "model.safetensors.index.json"
    data = json.loads(index.read_bytes())
    weights = data["weight_map"]
    # A partial untied installation must never point at an absent input shard.
    if bundle == "head_output" and not model.is_tied:
        weights = {k: v for k, v in weights.items() if v != "embed_tokens.safetensors"}
    if (
        not (folder / "config.json").is_file()
        or not (folder / "tokenizer.json").is_file()
        or not weights
    ):
        raise InstallError("invalid_archive")
    config = json.loads((folder / "config.json").read_bytes())
    cfg = config.get("text_config", config)
    roles = Checkpoint.roles(weights, cfg)
    if (
        cfg.get("vocab_size") != model.vocab_size
        or cfg.get("hidden_size") != model.hidden_size
        or cfg.get("num_hidden_layers") != model.num_layers
        or weights.get(roles.get("head")) != "lm_head.safetensors"
        or model.is_tied != (roles.get("head") == roles.get("input"))
        or (
            not model.is_tied
            and bundle == "head_full"
            and weights.get(roles.get("input")) != "embed_tokens.safetensors"
        )
    ):
        raise InstallError("invalid_archive")
    total = 0
    for shard in set(weights.values()):
        if shard not in ("norm.safetensors", "lm_head.safetensors", "embed_tokens.safetensors"):
            raise InstallError("unsafe_archive")
        file = folder / shard
        with safe_open(file, framework="pt", device="cpu", backend="mmap") as sf:
            if set(sf.keys()) != {key for key, v in weights.items() if v == shard}:
                raise InstallError("invalid_archive")
            # Validate dimensions from the header without faulting in the matrices.
            for key in {roles.get("input"), roles["head"]}:
                if (
                    key
                    and weights[key] == shard
                    and sf.get_slice(key).get_shape() != [model.vocab_size, model.hidden_size]
                ):
                    raise InstallError("invalid_archive")
        with file.open("rb") as stream:
            total += file.stat().st_size - 8 - int.from_bytes(stream.read(8), "little")
    data.update(weight_map=weights, metadata={"total_size": total})
    index.write_text(json.dumps(data, indent=2))


def _read_map(index: Path, space: str, basis_id: str | None, normalization: str, limit: int):
    info = json.loads(index.read_bytes())["spaces"]
    key = "output" if info["output"]["is_tied"] else space
    meta = info[key].copy()
    if (basis_id and basis_id != meta["basis_id"]) or meta["normalization"] != normalization:
        raise ValueError("Trace and vocabulary basis IDs differ")
    with index.with_suffix(".bin").open("rb") as f:
        offset = meta.pop("offset", 0)
        if (
            offset < 0
            or meta["length"] <= 0
            or offset + meta["length"] > os.fstat(f.fileno()).st_size
        ):
            raise ValueError("Invalid universe byte range")
        f.seek(offset)
        data = f.read(meta["length"])
    if len(data) != meta["length"] or hashlib.sha256(data).hexdigest() != meta["payload_sha256"]:
        raise ValueError("Universe binary checksum mismatch")
    if limit and limit < meta["rendered_count"] and meta["is_full_vocab"]:
        unpacked = decode_universe_pack(meta, data)
        frame = Universe(
            restore_projector(meta),
            unpacked["positions"],
            unpacked["norms"],
            unpacked["categories"],
            unpacked["texts"],
            key,
            meta["is_tied"],
            meta["weights_id"],
        )
        meta, data = encode_universe_pack(frame, limit)
    meta["available_spaces"] = list(info)
    return meta, data


def _check_map(folder: Path, model: CatalogModel):
    index = folder / "universe.json"
    for space in ["output"] if model.is_tied else ["output", "input"]:
        m, _ = _read_map(index, space, None, "unit_sphere", 0)
        if (
            m["space"] != space
            or m["vocab_size"] != model.vocab_size
            or m["rendered_count"] != model.vocab_size
            or m["is_tied"] != model.is_tied
        ):
            raise InstallError("invalid_archive")
        if restore_projector(m).basis.shape != (3, model.hidden_size):
            raise InstallError("invalid_archive")


def _canonical(value: str) -> str:
    return re.sub("[^a-z0-9]", "", value.lower().split("/")[-1])


class AssetHub:
    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        catalog_path: Path | None = None,
        refresh_url: str = REMOTE_CATALOG,
        traces_dir: Path | None = None,
    ):
        self.root = (
            Path(cache_dir or os.getenv("TOKENORBIT_CACHE_DIR", "~/.cache/tokenorbit"))
            .expanduser()
            .resolve()
        )
        self.traces = LocalTraces(
            Path(traces_dir or os.getenv("TOKENORBIT_LOCAL_TRACES_DIR", self.root / "local-traces"))
        )
        self.catalog_path = Path(catalog_path or os.getenv("TOKENORBIT_CATALOG_PATH", CATALOG_PATH))
        self.refresh_url = refresh_url
        self.lock = threading.RLock()
        self.jobs: dict[str, Progress] = {}
        self.stops: dict[str, threading.Event] = {}
        # Test runs and read-only static clients must not mutate the home directory.
        self.catalog = Catalog.load(self.catalog_path)
        saved = self.root / "catalog.json"
        if saved.is_file():
            try:
                self.catalog = Catalog.load(saved)
            except (ValueError, OSError):
                pass

    def match(self, query: str) -> CatalogModel | None:
        if not query:
            return None
        query_key = _canonical(query)
        for model in self.catalog.models:
            if query in (model.slug, model.model_id, model.display_name):
                return model
            for name in (model.slug, model.model_id, model.display_name):
                if _canonical(name) and query_key.startswith(_canonical(name)):
                    return model
        # Fallback: unique shorthand match (e.g. "Qwen4-35B" -> "qwen4-35b-a3b",
        # "Qwen3.8-125B" -> "qwen3.8-flash-next-125b-a6b") when unambiguous.
        tokens = [t for t in re.split(r"[^a-z0-9]+", query.lower().split("/")[-1]) if t]
        if len(tokens) >= 2:
            hits = []
            for model in self.catalog.models:
                hay = [
                    t
                    for t in re.split(r"[^a-z0-9]+", model.slug.lower())
                    if t
                ]
                it = iter(hay)
                if all(tok in it for tok in tokens):
                    hits.append(model)
            if len(hits) == 1:
                return hits[0]
        return None

    def model(self, slug: str):
        result = next((m for m in self.catalog.models if m.slug == slug), None)
        if result is None:
            raise HTTPException(404, "unknown_model")
        return result

    def directory(self, kind: str, slug: str) -> Path:
        parent = self.root / kind
        path = parent / slug
        if parent.is_symlink() or path.is_symlink():
            raise ValueError("Unsafe cache location")
        return path

    def installed(self, m: CatalogModel):
        h = self.directory("heads", m.slug)
        u = self.directory("universes", m.slug)
        sky = all((u / name).is_file() for name in UNIVERSE_FILES)
        out = all(
            (h / name).is_file()
            for name in (
                "config.json",
                "lm_head.safetensors",
                "model.safetensors.index.json",
                "tokenizer.json",
            )
        )
        full = out and (m.is_tied or (h / "embed_tokens.safetensors").is_file())
        return {
            "universe_installed": sky,
            "head_output_installed": out,
            "head_full_installed": full,
            "local_head_path": str(h) if out else None,
        }

    def snapshot(self):
        with self.lock:
            return {
                "version": 1,
                "models": [{**m.model_dump(), **self.installed(m)} for m in self.catalog.models],
                "downloads": [p.snapshot() for p in self.jobs.values()],
                "local_traces_dir": str(self.traces.root),
            }

    def refresh(self, prefix: str | None):
        try:
            with _open(self.refresh_url, prefix) as response:
                data = response.read(2**20 + 1)
                if len(data) > 2**20:
                    raise ValueError("Catalog too large")
            catalog = Catalog.model_validate_json(data)
            if not catalog.models:
                raise ValueError("Empty catalog")
            if self.refresh_url == REMOTE_CATALOG:
                for model in catalog.models:
                    for asset in model.assets.values():
                        if not asset.url.startswith(
                            "https://github.com/Satone7/TokenOrbit/releases/download/"
                        ):
                            raise ValueError("Unexpected asset origin")
            with self.lock:
                catalog.write(self.root / "catalog.json")
                self.catalog = catalog
        except (OSError, ValueError, TransportError):
            return {**self.snapshot(), "refreshed": False}
        return {**self.snapshot(), "refreshed": True}

    def _ensure_idle(self, slug: str):
        if slug in self.jobs and self.jobs[slug].status in ACTIVE:
            raise HTTPException(409, "busy")

    def download(self, req: Download):
        with self.lock:
            model = self.model(req.slug)
            self._ensure_idle(req.slug)
            if not model.published:
                raise HTTPException(409, "unpublished")
            if self.installed(model)[req.bundle + "_installed"]:
                raise HTTPException(409, "installed")
            total = sum(model.assets[k].size_bytes for k in model.files(req.bundle))
            job = self.jobs[req.slug] = Progress(req.slug, req.bundle, total)
            stop = self.stops[req.slug] = threading.Event()
            threading.Thread(
                target=self._run, args=(model, job, stop, req.mirror_prefix), daemon=True
            ).start()
            return job.snapshot()

    def cancel(self, slug: str):
        with self.lock:
            if slug not in self.jobs or self.jobs[slug].status not in ACTIVE:
                raise HTTPException(404, "no_download")
            self.stops[slug].set()
            self.jobs[slug].status = "cancelling"
            return self.jobs[slug].snapshot()

    def delete(self, slug: str, bundle: Bundle | None):
        with self.lock:
            self.model(slug)
            self._ensure_idle(slug)
            for kind in (
                ["heads", "universes"]
                if bundle is None
                else ["universes" if bundle == "universe" else "heads"]
            ):
                folder = self.directory(kind, slug)
                if folder.is_dir():
                    shutil.rmtree(folder)
            self.jobs.pop(slug, None)
        return self.snapshot()

    @staticmethod
    def _fetch(asset: Asset, part: Path, job: Progress, stop: threading.Event, prefix: str | None):
        digest = hashlib.sha256()
        received = 0
        start = time.monotonic()
        with _open(asset.url, prefix) as response, part.open("xb") as out:
            while True:
                if stop.is_set():
                    raise InstallError("cancelled")
                block = response.read1(CHUNK)
                if not block:
                    break
                received += len(block)
                if received > asset.size_bytes:
                    raise InstallError("size")
                out.write(block)
                digest.update(block)
                job.downloaded_bytes += len(block)
                job.mb_per_second = round(received / 1e6 / max(0.001, time.monotonic() - start), 2)
        if received != asset.size_bytes:
            raise InstallError("size")
        if digest.hexdigest() != asset.sha256:
            raise InstallError("checksum")

    def _run(self, model: CatalogModel, job: Progress, stop: threading.Event, prefix: str | None):
        error = ""
        try:
            kind = "universes" if job.bundle == "universe" else "heads"
            target = self.directory(kind, model.slug)
            target.parent.mkdir(parents=True, exist_ok=True)
            staging = self.root / ".downloads"
            if staging.is_symlink():
                raise InstallError("unsafe_archive")
            staging.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=staging, prefix=model.slug + "-") as tmp:
                folder = Path(tmp) / "ready"
                folder.mkdir()
                for role in model.files(job.bundle):
                    if stop.is_set():
                        raise InstallError("cancelled")
                    asset = model.assets[role]
                    job.current_file = urlsplit(asset.url).path.split("/")[-1]
                    part = Path(tmp) / (role + ".part")
                    final = folder / (role + ".safetensors")
                    existing = target / final.name
                    # When upgrading an untied output head, reuse its verified
                    # local bytes instead of transferring another gigabyte.
                    if (
                        role == "lm_head"
                        and existing.is_file()
                        and not existing.is_symlink()
                        and existing.stat().st_size == asset.size_bytes
                    ):
                        with existing.open("rb") as stream:
                            if hashlib.file_digest(stream, "sha256").hexdigest() == asset.sha256:
                                try:
                                    os.link(existing, final)
                                except OSError:
                                    shutil.copyfile(existing, final)
                                job.downloaded_bytes += asset.size_bytes
                                continue
                    self._fetch(asset, part, job, stop, prefix)
                    if role in ("meta", "universe"):
                        _extract(
                            part, folder, UNIVERSE_FILES if role == "universe" else META_FILES, stop
                        )
                        part.unlink()
                    else:
                        part.replace(final)
                job.status = "installing"
                if kind == "heads":
                    _finish_head(folder, model, job.bundle)
                else:
                    _check_map(folder, model)
                with self.lock:
                    if stop.is_set():
                        raise InstallError("cancelled")
                    backup = Path(tmp) / "previous"
                    if target.exists():
                        target.replace(backup)
                    try:
                        folder.replace(target)
                    except OSError:
                        if backup.exists():
                            backup.replace(target)
                        raise
                    job.status = "complete"
        except InstallError as exc:
            error = str(exc)
        except (OSError, TransportError):
            error = "transfer"
        except Exception:
            # The worker has no caller to propagate errors to. Keep internal
            # diagnostics on the server and send clients a stable error code.
            logging.getLogger(__name__).exception("Failed to install %s", model.slug)
            error = "invalid_archive"
        finally:
            with self.lock:
                if job.status != "complete":
                    job.error = error
                    job.status = "cancelled" if stop.is_set() else "failed"
                if self.stops.get(model.slug) is stop:
                    self.stops.pop(model.slug, None)

    def map_or_head(
        self,
        adapter: str,
        model_id: str,
        space: str,
        limit: int,
        normalization: str,
        basis: str | None,
    ):
        if adapter == "local":
            index = adjacent_map(self.traces.path(model_id))
            if not index:
                raise ValueError("No adjacent map")
            return _read_map(index, space, basis, normalization, limit)
        with self.lock:
            m = self.match(model_id)
            if m is None:
                raise ValueError("Unknown catalog model")
            state = self.installed(m)
            if state["universe_installed"] and normalization == "unit_sphere":
                return _read_map(
                    self.directory("universes", m.slug) / "universe.json",
                    space,
                    basis,
                    normalization,
                    limit,
                )
            if state["head_output_installed"]:
                return Path(state["local_head_path"])
            raise ValueError("No installed assets for this space or normalization")


def local_origin(request: WebRequest):
    # The existing live API permits cross-origin clients. Do not expose local
    # files or cache mutations to arbitrary websites through that CORS policy.
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).hostname not in (
        "localhost",
        "127.0.0.1",
        "::1",
        request.url.hostname,
    ):
        raise HTTPException(403, "local_only")


def asset_router(hub: AssetHub):
    router = APIRouter(prefix="/api/v1", dependencies=[Depends(local_origin)])

    @router.get("/catalog")
    def catalog():
        return hub.snapshot()

    @router.post("/catalog/refresh")
    def refresh(req: Mirror | None = None):
        return hub.refresh(req.mirror_prefix if req else None)

    @router.post("/catalog/download", status_code=202)
    def download(req: Download):
        return hub.download(req)

    @router.post("/catalog/cancel")
    def cancel(req: Cancel):
        return hub.cancel(req.slug)

    @router.delete("/catalog/{slug}")
    def delete(slug: Slug, bundle: Bundle | None = None):
        return hub.delete(slug, bundle)

    @router.get("/local-traces")
    def traces():
        result = hub.traces.list()
        with hub.lock:
            for item in result:
                model = hub.match(item["model_name"])
                item["catalog_slug"] = model.slug if model else None
        return {"traces": result}

    @router.get("/local-traces/{trace_id}")
    def trace(trace_id: str):
        try:
            path = hub.traces.path(trace_id)
        except (OSError, ValueError):
            raise HTTPException(404, "unknown_trace") from None
        return FileResponse(
            path, media_type="application/json", headers={"Cache-Control": "private, no-store"}
        )

    return router
