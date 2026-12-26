"""Versioned release manifest shared by the packager and local asset service."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

CATALOG_PATH = Path(__file__).with_name("model-catalog.json")
if not CATALOG_PATH.is_file():
    CATALOG_PATH = Path(__file__).resolve().parents[2] / "assets/model-catalog.json"
RELEASE_URL = "https://github.com/Satone7/TokenOrbit/releases/download/model-assets-v1"
MAX_ASSET_SIZE = 2_000_000_000
Slug = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._-]{0,99}$")]
Bundle = Literal["head_output", "head_full", "universe"]
Role = Literal["meta", "lm_head", "embed_tokens", "universe"]


def http_url(value: str) -> str:
    url = urlsplit(value)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.port == 0
        or url.fragment
        or "\\" in value
        or any(ord(c) < 33 for c in value)
    ):
        raise ValueError("Expected an HTTP(S) URL without credentials or fragment")
    return value


class Asset(BaseModel):
    url: str
    size_bytes: int = Field(gt=0, lt=MAX_ASSET_SIZE)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    _url = field_validator("url")(http_url)


class CatalogModel(BaseModel):
    model_config = ConfigDict(strict=True)
    slug: Slug
    model_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    license: str = Field(min_length=1)
    hidden_size: int = Field(ge=3)
    num_layers: int = Field(gt=0)
    vocab_size: int = Field(gt=0)
    is_tied: bool
    published: bool = False
    assets: dict[Role, Asset] = Field(default_factory=dict)

    def files(self, bundle: Bundle) -> tuple[Role, ...]:
        if bundle == "universe":
            return ("universe",)
        if self.is_tied or bundle == "head_output":
            return ("meta", "lm_head")
        return ("meta", "lm_head", "embed_tokens")

    @model_validator(mode="after")
    def check_assets(self):
        if self.published and set(self.assets) != {"universe", *self.files("head_full")}:
            raise ValueError("Incomplete release assets")
        return self


class Catalog(BaseModel):
    version: Literal[1]
    models: list[CatalogModel]

    @model_validator(mode="after")
    def unique_slugs(self):
        if len({m.slug for m in self.models}) != len(self.models):
            raise ValueError("Duplicate model slug")
        return self

    @classmethod
    def load(cls, path: Path):
        return cls.model_validate_json(path.read_bytes())

    def write(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write((self.model_dump_json(indent=2) + "\n").encode())
                f.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
