"""Tests for ``qualivec.evaluation``."""

import matplotlib.pyplot as plt
import pytest

from qualivec.evaluation import Evaluator

TRUE = ["A", "B", "A", "B", "A", "B"]


@pytest.fixture
def evaluator():
    return Evaluator(verbose=False)


def test_perfect_predictions(evaluator):
    results = evaluator.evaluate(TRUE, TRUE)
    assert results["accuracy"] == 1.0
    assert results["f1_macro"] == 1.0
    assert results["n_samples"] == len(TRUE)


def test_partial_predictions(evaluator):
    predicted = ["A", "A", "A", "B", "A", "B"]
    results = evaluator.evaluate(TRUE, predicted)
    assert results["accuracy"] == pytest.approx(5 / 6)
    assert results["confusion_matrix"].shape == (2, 2)


def test_length_mismatch(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate(["A"], ["A", "B"])


def test_bootstrap_evaluate(evaluator):
    results = evaluator.bootstrap_evaluate(
        TRUE, TRUE, n_iterations=20, confidence_levels=[0.95], random_seed=0
    )
    assert results["n_iterations"] == 20
    assert results["point_estimates"]["accuracy"] == 1.0
    assert results["confidence_intervals"]["accuracy"][0.95] == (1.0, 1.0)


def test_plot_confusion_matrix(evaluator):
    results = evaluator.evaluate(TRUE, TRUE)
    evaluator.plot_confusion_matrix(
        results["confusion_matrix"], results["confusion_matrix_labels"]
    )
    plt.close("all")
