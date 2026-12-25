"""Model adapters for capturing residual stream traces."""

from .base import BaseModelAdapter
from .mock_qwen4 import MockDenseAdapter, MockQwen4Adapter

__all__ = [
    "BaseModelAdapter",
    "MockDenseAdapter",
    "MockQwen4Adapter",
]
