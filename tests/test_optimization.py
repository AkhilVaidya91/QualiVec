"""Tests for ``qualivec.optimization``."""

import pytest

from qualivec.optimization import ThresholdOptimizer


@pytest.fixture
def optimizer():
    return ThresholdOptimizer(verbose=False)


def test_optimize_finds_threshold_in_range(optimizer, reference_data, query_embeddings):
    true_labels = ["Positive", "Negative", "Other"]
    results = optimizer.optimize(
        query_embeddings, reference_data, true_labels,
        start=0.1, end=0.9, step=0.1, bootstrap=False,
    )
    assert 0.1 <= results["optimal_threshold"] <= 0.9
    # Any threshold that rejects the unrelated query gives perfect accuracy.
    assert results["optimal_metrics"]["accuracy"] == 1.0
    assert results["n_thresholds"] == 9


def test_optimize_with_bootstrap(optimizer, reference_data, query_embeddings):
    results = optimizer.optimize(
        query_embeddings, reference_data, ["Positive", "Negative", "Other"],
        start=0.5, end=0.9, step=0.2, n_bootstrap=5, random_seed=0,
    )
    assert results["optimal_confidence_intervals"] is not None


def test_invalid_range(optimizer, reference_data, query_embeddings):
    with pytest.raises(ValueError):
        optimizer.optimize(query_embeddings, reference_data, ["A"] * 3, start=0.9, end=0.1)


def test_invalid_metric(optimizer, reference_data, query_embeddings):
    with pytest.raises(ValueError):
        optimizer.optimize(query_embeddings, reference_data, ["A"] * 3, metric="auc")
