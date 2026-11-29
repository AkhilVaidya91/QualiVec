"""Tests for ``qualivec.classification``.

These tests cover the classifier's behaviour before models are loaded, so no
model is downloaded.
"""

import pytest

from qualivec.classification import Classifier
from qualivec.matching import SemanticMatcher


def test_classifier_init():
    classifier = Classifier(verbose=False)
    assert classifier.embedding_model is None
    assert classifier.matcher is None


def test_classifier_accepts_custom_matcher():
    matcher = SemanticMatcher(threshold=0.5, verbose=False)
    assert Classifier(matcher=matcher, verbose=False).matcher is matcher


def test_prepare_reference_vectors_requires_models(tmp_path):
    with pytest.raises(ValueError, match="load_models"):
        Classifier(verbose=False).prepare_reference_vectors(str(tmp_path / "ref.csv"))


def test_classify_requires_models(tmp_path):
    with pytest.raises(ValueError, match="load_models"):
        Classifier(verbose=False).classify(str(tmp_path / "corpus.csv"), reference_data={})
