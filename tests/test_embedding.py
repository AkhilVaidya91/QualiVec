"""Tests for ``qualivec.embedding``.

These tests only exercise input validation, so no model is downloaded.
"""

import pytest

from qualivec.embedding import EmbeddingModel


def test_invalid_model_type():
    with pytest.raises(ValueError, match="model_type"):
        EmbeddingModel(model_type="not-a-provider", verbose=False)
