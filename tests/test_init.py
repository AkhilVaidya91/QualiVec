"""Tests for the top-level ``qualivec`` package."""

import qualivec


def test_version_is_defined():
    assert isinstance(qualivec.__version__, str)
    assert qualivec.__version__.count(".") >= 1


def test_public_classes_are_exported():
    for name in [
        "DataLoader",
        "Sampler",
        "EmbeddingModel",
        "SemanticMatcher",
        "Evaluator",
        "ThresholdOptimizer",
        "Classifier",
    ]:
        assert hasattr(qualivec, name), f"qualivec.{name} is not exported"


def test_main_prints_version(capsys):
    qualivec.main()
    assert qualivec.__version__ in capsys.readouterr().out
