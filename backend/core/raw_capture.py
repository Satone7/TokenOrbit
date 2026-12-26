"""On-disk tokenorbit-raw-v1 records. No torch, tokenizer or device runtime required."""

from __future__ import annotations

import json
import math
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .schema import AttentionType, ExpertWeight, MoEConfig


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Token(Record):
    token_id: int = Field(ge=0)
    token: str | None = None


class Model(Record):
    name: str = Field(min_length=1)
    family: str = "unknown"
    hidden_size: int = Field(ge=3)
    num_layers: int = Field(ge=1)
    vocab_size: int = Field(ge=1)
    is_mock: bool = False
    attention_pattern: list[AttentionType] | None = None
    is_moe: bool | None = None
    moe_config: MoEConfig | None = None
    has_ple: bool | None = None
    ple_layers: list[int] | None = None


DType = Literal[
    "f32", "f16", "bf16", "float32", "float16", "bfloat16", "int8", "uint8", "int16", "uint16"
]
_ALIASES = {"float32": "f32", "float16": "f16", "bfloat16": "bf16"}
_CODES = {
    "f32": "f4",
    "f16": "f2",
    "bf16": "u2",
    "int8": "i1",
    "uint8": "u1",
    "int16": "i2",
    "uint16": "u2",
}


class Manifest(Record):
    raw_schema_version: Literal["1.0.0"]
    trace_id: str | None = None
    created_at: str | None = None
    model: Model
    prompt: str = ""
    prompt_tokens: list[Token] = Field(default_factory=list)
    device_info: dict = Field(default_factory=dict)
    endianness: Literal["little", "big"] = "little"
    default_dtype: DType = "f32"


class Quant(Record):
    scale: float = Field(gt=0)
    zero_point: float


class Tensor(Record):
    offset: int | None = Field(default=None, ge=0)
    nbytes: int | None = Field(default=None, gt=0)
    dtype: DType | None = None
    padded_dim: int | None = Field(default=None, gt=0)
    quant: Quant | None = None
    file: str | None = None

    @model_validator(mode="after")
    def storage(self):
        if self.file is None:
            if self.offset is None or self.nbytes is None:
                raise ValueError("tensors.bin requires offset and nbytes")
        elif self.offset is not None or self.nbytes is not None:
            raise ValueError(".npy and offset/nbytes are mutually exclusive")
        return self


class Prediction(Token):
    prob: float = Field(ge=0, le=1)
    logit: float | None = None


class Lens(Record):
    top_k: list[Prediction] = Field(min_length=1)
    entropy: float = Field(ge=0)


class Candidate(Token):
    prob: float = Field(ge=0, le=1)
    unembedding: Tensor


class Experts(Record):
    top_experts: list[ExpertWeight] = Field(min_length=1)
    delta_shared: Tensor
    delta_routed: Tensor | None = None


class Layer(Record):
    layer_idx: int = Field(ge=0)
    attn_type: AttentionType | None = None
    h_after_attn: Tensor | None = None
    delta_attn: Tensor | None = None
    h_after_ffn: Tensor | None = None
    delta_ffn: Tensor | None = None
    h_out: Tensor | None = None
    delta_ple: Tensor | None = None
    moe: Experts | None = None


class Step(Record):
    step_index: int = Field(ge=0)
    input_token: Token | None = None
    output_token: Token
    output_prob: float | None = Field(default=None, ge=0, le=1)
    h_0: Tensor
    input_embedding: Tensor | None = None
    layers: list[Layer]
    logit_lens: list[Lens] | None = None
    top_candidates: list[Candidate] | None = Field(default=None, min_length=1)

    @model_validator(mode="before")
    @classmethod
    def compact_output(cls, data):
        if isinstance(data, dict) and "token_id" in data:
            data = dict(data)
            if "output_token" in data:
                raise ValueError("use either token_id or output_token")
            data["output_token"] = {
                "token_id": data.pop("token_id"),
                "token": data.pop("token", None),
            }
        return data


def read_json(data: bytes):
    """Reject non-standard NaN/Infinity and overflow (including device metadata)."""

    def finite(s: str) -> float:
        n = float(s)
        if not math.isfinite(n):
            raise ValueError(f"NaN/Inf in JSON number {s}")
        return n

    return json.loads(data.decode("utf-8"), parse_constant=finite, parse_float=finite)


class TruncatedTensor(ValueError):
    """A correctly sized binary reference extends beyond the committed data."""


class TensorReader(ExitStack):
    """Decode the logical prefix only. Alignment bytes need not be initialized."""

    def __init__(self, root: Path, manifest: Manifest):
        super().__init__()
        self.root = root.resolve()
        self.dim = manifest.model.hidden_size
        self.default = manifest.default_dtype
        self.order = "<" if manifest.endianness == "little" else ">"
        self.dtypes: set[str] = set()
        self.end = 0
        path = self.root / "tensors.bin"
        self.size = path.stat().st_size if path.exists() else 0
        self.stream = self.enter_context(path.open("rb")) if path.exists() else None

    def read(self, ref: Tensor, field: str) -> np.ndarray:
        padded = ref.padded_dim or self.dim
        if padded < self.dim:
            raise ValueError(f"{field}: padded_dim {padded} < hidden_size {self.dim}")
        name = ref.dtype or self.default
        if ref.file is not None:
            path = (self.root / ref.file).resolve()
            if (
                Path(ref.file).is_absolute()
                or not path.is_relative_to(self.root)
                or path.suffix != ".npy"
            ):
                raise ValueError(f"{field}: expected a relative .npy file within the capture")
            try:
                data = np.load(path, mmap_mode="r", allow_pickle=False)
            except (OSError, ValueError, EOFError) as exc:
                raise ValueError(f"{field}: cannot read {ref.file}: {exc}") from exc
            if not isinstance(data, np.ndarray) or data.shape != (padded,):
                raise ValueError(f"{field}: expected .npy shape ({padded},)")
            name = ref.dtype or data.dtype.name
            if _CODES.get(_ALIASES.get(name, name)) != data.dtype.str[1:]:
                raise ValueError(
                    f"{field}: unsupported or mismatched .npy dtype {data.dtype} vs {name}"
                )
            data = data[: self.dim]
        else:
            assert ref.offset is not None and ref.nbytes is not None
            dtype = np.dtype(self.order + _CODES[_ALIASES.get(name, name)])
            expected = padded * dtype.itemsize
            if ref.nbytes != expected:
                raise ValueError(f"{field}: nbytes {ref.nbytes} != {expected} ({padded} × {name})")
            end = ref.offset + expected
            if self.stream is None:
                raise ValueError(f"{field}: missing tensors.bin")
            if end > self.size:
                raise TruncatedTensor(
                    f"{field}: truncated tensors.bin, need [{ref.offset}, {end}), have {self.size} bytes"
                )
            self.stream.seek(ref.offset)
            data = np.fromfile(self.stream, dtype=dtype, count=self.dim)
            if len(data) != self.dim:
                raise TruncatedTensor(f"{field}: short read from tensors.bin at {ref.offset}")
            self.end = max(self.end, end)

        name = _ALIASES.get(name, name)
        if name == "bf16":
            # Cast before shifting to handle big-endian uint16 on little-endian hosts.
            data = (data.astype(np.uint32) << 16).view(np.float32)
        out = data.astype(np.float64)
        if data.dtype.kind in "iu":
            if ref.quant is None:
                raise ValueError(f"{field}: {name} requires quant.scale and quant.zero_point")
            out = (out - ref.quant.zero_point) * ref.quant.scale
        elif ref.quant:
            raise ValueError(f"{field}: quant is only valid for integer activations")
        if not np.isfinite(out).all():
            bad = int(np.flatnonzero(~np.isfinite(out))[0])
            raise ValueError(f"{field}[{bad}]: NaN/Inf in {name} activation")
        self.dtypes.add(name)
        return out
