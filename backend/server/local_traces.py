"""Local-only trace library. Public IDs are opaque, never client-supplied paths."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import ijson


def summary(path: Path) -> dict:
    # Stream token boundaries so listing a 1,000-step capture never builds
    # every float, attention block and alternate projection in Python.
    info = {"token_count": 0, "has_logit_lens": False, "has_universe": False}
    with path.open("rb") as stream:
        for key, event, value in ijson.parse(stream, use_float=True):
            if key == "tokens.item" and event == "start_map":
                info["token_count"] += 1
            elif key == "model.name" and event == "string":
                info["model_name"] = value
            elif key == "model.num_layers" and event == "number":
                info["num_layers"] = int(value)
            elif key == "schema_version" and event == "string":
                info["version"] = value
            elif key == "tokens.item.universe_projections.output.basis_id" and event == "string":
                info["has_universe"] = bool(value)
            elif (
                key
                in (
                    "tokens.item.layers.item.logit_lens.top_k.item",
                    "tokens.item.embedding.logit_lens.top_k.item",
                )
                and event == "start_map"
            ):
                info["has_logit_lens"] = True
    if (
        info.pop("version", None) != "1.0.0"
        or not info.get("model_name")
        or not info.get("num_layers")
        or not info["token_count"]
    ):
        raise ValueError("Not a trace")
    return info


def adjacent_map(trace: Path) -> Path | None:
    choices = [trace.with_suffix(".universe.json")]
    if trace.name == "trace.json":
        choices.insert(0, trace.with_name("universe.json"))
    for index in choices:
        if all(
            file.is_file() and not file.is_symlink() for file in (index, index.with_suffix(".bin"))
        ):
            return index
    return None


class LocalTraces:
    def __init__(self, root: Path):
        self.root = root.expanduser().resolve()
        self.lock = threading.Lock()
        self.cache = {}

    def _files(self):
        if not self.root.is_dir():
            return
        for p in self.root.rglob("*.json"):
            if (
                p.name == "universe.json"
                or p.name.endswith(".universe.json")
                or p.name.startswith(".")
            ):
                continue
            if p.parent != self.root and p.name != "trace.json":
                continue
            if p.is_symlink() or not p.is_file() or p.resolve() != p:
                continue
            key = hashlib.sha256(p.relative_to(self.root).as_posix().encode()).hexdigest()[:24]
            yield key, p

    def path(self, trace_id: str) -> Path:
        for key, path in self._files():
            if key == trace_id:
                with self.lock:
                    try:
                        self._record(key, path)
                    except (ijson.JSONError, OverflowError) as exc:
                        raise ValueError("Invalid trace") from exc
                return path
        raise FileNotFoundError("Unknown trace")

    def _record(self, key: str, path: Path) -> dict:
        stat = path.stat()
        stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if key not in self.cache or self.cache[key][0] != stamp:
            title = (
                path.parent.name
                if path.name == "trace.json" and path.parent != self.root
                else path.stem.removesuffix(".local-trace")
            )
            self.cache[key] = (
                stamp,
                {"id": key, "title": title, "size_bytes": stat.st_size, **summary(path)},
            )
        return self.cache[key][1]

    def list(self):
        result = []
        with self.lock:
            for key, path in sorted(self._files(), key=lambda pair: pair[1]):
                try:
                    result.append(
                        {
                            **self._record(key, path),
                            "has_local_universe": adjacent_map(path) is not None,
                        }
                    )
                except (OSError, ValueError, ijson.JSONError, OverflowError):
                    continue
        return result
