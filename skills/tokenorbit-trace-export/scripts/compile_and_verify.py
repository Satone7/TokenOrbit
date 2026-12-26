#!/usr/bin/env python3
"""Run tokenorbit-compile and check its exported JSON. Pass --output to keep a trace."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def command():
    executable = shutil.which("tokenorbit-compile")
    if executable:
        return [executable]
    root = Path(os.environ.get("TOKENORBIT_ROOT", Path(__file__).resolve().parents[3]))
    backend = root / "backend"
    if (backend / "pyproject.toml").is_file() and shutil.which("uv"):
        return ["uv", "run", "--project", str(backend), "tokenorbit-compile"]
    raise ValueError(
        "Install tokenorbit-compile on PATH or set TOKENORBIT_ROOT to a checkout with uv"
    )


def verify(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    tokens = doc["tokens"]
    if doc["schema_version"] != "1.0.0" or not tokens:
        raise ValueError(f"{path}: expected TraceDocument v1.0.0 with at least one token")
    for index, token in enumerate(tokens):
        for mode in ("semantic_target", "global_pca", "layer_pca"):
            layers = token["projections"][mode]["layers"]
            if token["step_index"] != index or len(layers) != doc["model"]["num_layers"]:
                raise ValueError(f"{path}: incomplete step {index}, projection {mode}")
    print(f"PASS · TraceDocument v1.0.0 · {len(tokens)} tokens · {doc['default_projection']}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        usage="%(prog)s RAW_DIR [-o TRACE.json] [--validate-only] [compiler options]",
    )
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args, options = parser.parse_known_args()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            output = args.output or Path(tmp) / "trace.json"
            action = ["--validate-only"] if args.validate_only else ["--output", str(output)]
            result = subprocess.run([*command(), *action, *options], check=False)
            if result.returncode:
                return result.returncode
            if args.validate_only:
                print("PASS · raw-v1 validation")
            else:
                verify(output)
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Trace verification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
