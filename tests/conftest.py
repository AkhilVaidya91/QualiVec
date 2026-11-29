"""Shared pytest fixtures for the QualiVec test suite.

All fixtures use small, synthetic data so the tests run quickly and never
download models or call external APIs.
"""

import matplotlib

matplotlib.use("Agg")  # headless backend for CI

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def reference_data():
    """A tiny reference-vector dictionary with two orthogonal classes."""
    return {
        "embeddings": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "classes": ["Positive", "Negative"],
        "nodes": ["great product", "terrible product"],
        "class_to_idx": {"Positive": 0, "Negative": 1},
    }


@pytest.fixture
def query_embeddings():
    """Queries: close to Positive, close to Negative, and unrelated to both."""
    return np.array([
        [0.95, 0.05, 0.0],
        [0.05, 0.95, 0.0],
        [0.0, 0.0, 1.0],
    ])


@pytest.fixture
def sample_df():
    """A 20-row DataFrame with two balanced strata."""
    return pd.DataFrame({
        "sentence": [f"sentence {i}" for i in range(20)],
        "group": ["a"] * 10 + ["b"] * 10,
    })
