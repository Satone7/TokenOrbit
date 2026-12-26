"""Produce independently downloadable HF readout shards and full Universe packs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

from .model_catalog import (
    MAX_ASSET_SIZE,
    RELEASE_URL,
    Asset,
    Catalog,
    CatalogModel,
    Slug,
    http_url,
)
from .raw_lens import Checkpoint
from .universe import load_hf_universes, write_universe_pack

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "merges.txt",
    "vocab.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "chat_template.jinja",
)
LICENSE_FILES = ("LICENSE", "LICENSE.txt", "LICENSE.md", "NOTICE", "NOTICE.txt")
META_FILES = {
    "config.json",
    "model.safetensors.index.json",
    "norm.safetensors",
    "universe-bases.json",
    *TOKENIZER_FILES,
    *LICENSE_FILES,
}
UNIVERSE_FILES = {"universe.json", "universe.bin"}


def _archive(folder: Path, target: Path):
    with tarfile.open(target, "w:gz", compresslevel=6) as tar:
        for f in sorted(folder.iterdir()):
            tar.add(f, arcname=f.name, recursive=False)


def _save(tensors: dict, path: Path):
    from safetensors.torch import save_file

    if sum(t.nbytes for t in tensors.values()) >= MAX_ASSET_SIZE:
        raise ValueError(f"{path.name} would exceed the release size limit")
    save_file(tensors, path, metadata={"format": "pt"})


def _extract(source: Path, slug: str, staging: Path):
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    cfg = config.get("text_config", config)
    cp = Checkpoint(str(source))
    weights = cp.weight_map()
    roles = cp.roles(weights, cfg)
    if "input" not in roles or "head" not in roles:
        raise ValueError("Expected input embeddings and an output head or tied weights")
    tied = roles["input"] == roles["head"]
    cfg["tie_word_embeddings"] = tied
    small = {key for name, key in roles.items() if name in ("norm", "norm_bias")}
    # Output HC mixer only. Never select per-layer mixers or backbone tensors.
    small.update(
        k
        for k in weights
        if k.startswith(
            (
                "model.language_model.hyper_connection_mixer.",
                "model.hyper_connection_mixer.",
                "hyper_connection_mixer.",
                "language_model.hyper_connection_mixer.",
            )
        )
    )
    head = [roles["head"]]
    if "head_bias" in roles:
        head.append(roles["head_bias"])
    shards = {"lm_head.safetensors": head}
    if not tied:
        shards["embed_tokens.safetensors"] = [roles["input"]]
    if small:
        shards["norm.safetensors"] = sorted(small)
    meta = staging / "meta"
    meta.mkdir()
    index = {}
    total = 0
    outputs = {}
    # Read the target tensor offsets only. Finish one shard before opening the next.
    for filename, keys in shards.items():
        ts = cp.read(weights, {key: key for key in keys})
        target = meta / filename
        if filename != "norm.safetensors":
            outputs[filename.split(".")[0]] = staging / (slug + "-" + filename.replace("_", "-"))
            main = ts[keys[0]]
            if list(main.shape) != [cfg["vocab_size"], cfg["hidden_size"]]:
                raise ValueError(f"{keys[0]} shape does not match config.json")
            del main
        _save(ts, target)
        index.update(dict.fromkeys(keys, filename))
        total += sum(t.nbytes for t in ts.values())
        del ts
    (meta / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": index}, indent=2)
    )
    (meta / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    compat = source / "tokenizer-compat"
    tokenizer = compat if (compat / "tokenizer.json").is_file() else source
    if not (tokenizer / "tokenizer.json").is_file():
        raise ValueError("A standard tokenizer.json is required at root or in tokenizer-compat/")
    for directory, names in ((tokenizer, TOKENIZER_FILES), (source, LICENSE_FILES)):
        for name in names:
            if (directory / name).is_file():
                shutil.copyfile(directory / name, meta / name)
    # Fit using the actual release files, then pin that frame for other hosts.
    spaces = load_hf_universes(meta)
    for role, target in outputs.items():
        (meta / (role + ".safetensors")).replace(target)
    sky = staging / "sky"
    sky.mkdir()
    write_universe_pack(sky / "map", spaces)
    for ext in ("json", "bin"):
        (sky / f"map.universe.{ext}").rename(sky / f"universe.{ext}")
    metadata = json.loads((sky / "universe.json").read_bytes())["spaces"]
    fields = (
        "basis_f64",
        "basis_id",
        "weights_id",
        "axis_labels",
        "normalization",
        "explained_variance_ratio",
    )
    bases = {space: {k: entry[k] for k in fields} for space, entry in metadata.items()}
    (meta / "universe-bases.json").write_text(json.dumps(bases))
    for role, folder in (("meta", meta), ("universe", sky)):
        outputs[role] = staging / f"{slug}-{role}.tar.gz"
        _archive(folder, outputs[role])
    return outputs, cfg, tied


def pack_head(
    *,
    source: Path,
    slug: str,
    model_id: str,
    display_name: str,
    license: str,
    output_dir: Path,
    release_base_url: str = RELEASE_URL,
    update_catalog: Path | None = None,
) -> CatalogModel:
    slug = TypeAdapter(Slug).validate_python(slug)
    base = http_url(release_base_url).rstrip("/")
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as tmp:
        outputs, cfg, tied = _extract(source, slug, Path(tmp))
        assets = {}
        for key, path in outputs.items():
            with path.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            assets[key] = Asset(
                url=f"{base}/{path.name}", size_bytes=path.stat().st_size, sha256=sha
            )
        model = CatalogModel(
            slug=slug,
            model_id=model_id,
            display_name=display_name,
            license=license,
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_hidden_layers"],
            vocab_size=cfg["vocab_size"],
            is_tied=tied,
            published=True,
            assets=assets,
        )
        if update_catalog:
            catalog = (
                Catalog.load(update_catalog)
                if update_catalog.exists()
                else Catalog(version=1, models=[])
            )
        for path in outputs.values():
            path.replace(output_dir / path.name)
        if update_catalog:
            for i, existing in enumerate(catalog.models):
                if existing.slug == slug:
                    catalog.models[i] = model
                    break
            else:
                catalog.models.append(model)
            catalog.write(update_catalog)
        return model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    for key in ("slug", "model-id", "display-name", "license"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--release-base-url", default=RELEASE_URL)
    parser.add_argument("--update-catalog", type=Path)
    try:
        model = pack_head(**vars(parser.parse_args(argv)))
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f"tokenorbit-pack-head: {exc}", file=sys.stderr)
        return 1
    print(model.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
