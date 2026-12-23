"""Pytest configuration: bound CPU thread count to prevent Intel macOS OpenMP spin-wait contention."""

from __future__ import annotations

import os

import torch

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
torch.set_num_threads(min(2, torch.get_num_threads()))
