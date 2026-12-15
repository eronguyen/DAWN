"""Tests run on the CPU with tiny models, except those that run the training graph (bf16 CUDA
autocast), which are skipped without a GPU.

    python -m pytest tests -q
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("the training graph needs CUDA autocast")
    return torch.device("cuda:0")
