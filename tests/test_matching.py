"""Tests for ``qualivec.matching``."""

import pandas as pd
import pytest

from qualivec.matching import SemanticMatcher


def test_invalid_threshold():
    with pytest.raises(ValueError):
        SemanticMatcher(threshold=1.5)


def test_match_assigns_best_class(reference_data, query_embeddings):
    matcher = SemanticMatcher(threshold=0.7, verbose=False)
    results = matcher.match(query_embeddings, reference_data)
    assert list(results["predicted_class"]) == ["Positive", "Negative", "Other"]
    assert results.loc[2, "matched_node"] == ""


def test_match_zero_threshold_never_returns_other(reference_data, query_embeddings):
    matcher = SemanticMatcher(threshold=0.0, verbose=False)
    results = matcher.match(query_embeddings, reference_data)
    assert "Other" not in set(results["predicted_class"])


def test_match_return_similarities(reference_data, query_embeddings):
    matcher = SemanticMatcher(verbose=False)
    results = matcher.match(query_embeddings, reference_data, return_similarities=True)
    assert "all_similarities" in results.columns
    assert len(results.loc[0, "all_similarities"]) == 2


def test_classify_corpus_keeps_original_columns(reference_data, query_embeddings):
    corpus = pd.DataFrame({"sentence": ["good", "bad", "unrelated"]})
    matcher = SemanticMatcher(threshold=0.7, verbose=False)
    results = matcher.classify_corpus(query_embeddings, reference_data, corpus)
    assert {"sentence", "predicted_class", "similarity_score"} <= set(results.columns)
    assert len(results) == 3
