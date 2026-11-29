"""Tests for ``qualivec.data``."""

import pandas as pd
import pytest

from qualivec.data import DataLoader


@pytest.fixture
def loader():
    return DataLoader(verbose=False)


def test_load_corpus(tmp_path, loader):
    path = tmp_path / "corpus.csv"
    pd.DataFrame({"sentence": ["a", "b", "c"]}).to_csv(path, index=False)
    df = loader.load_corpus(str(path))
    assert len(df) == 3
    assert "sentence" in df.columns


def test_load_corpus_missing_column(tmp_path, loader):
    path = tmp_path / "corpus.csv"
    pd.DataFrame({"text": ["a"]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        loader.load_corpus(str(path))


def test_load_corpus_missing_file(tmp_path, loader):
    with pytest.raises(FileNotFoundError):
        loader.load_corpus(str(tmp_path / "does_not_exist.csv"))


def test_load_reference_vectors(tmp_path, loader):
    path = tmp_path / "reference.csv"
    pd.DataFrame({"class": ["A", "B"], "matching_node": ["x", "y"]}).to_csv(path, index=False)
    df = loader.load_reference_vectors(str(path))
    assert list(df["class"]) == ["A", "B"]


def test_load_reference_vectors_missing_column(tmp_path, loader):
    path = tmp_path / "reference.csv"
    pd.DataFrame({"class": ["A"]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        loader.load_reference_vectors(str(path))


def test_load_labeled_data(tmp_path, loader):
    path = tmp_path / "labeled.csv"
    pd.DataFrame({"sentence": ["a", "b"], "label": ["A", "B"]}).to_csv(path, index=False)
    df = loader.load_labeled_data(str(path))
    assert len(df) == 2


def test_save_dataframe_roundtrip(tmp_path, loader):
    path = tmp_path / "out.csv"
    original = pd.DataFrame({"sentence": ["a", "b"]})
    loader.save_dataframe(original, str(path))
    pd.testing.assert_frame_equal(pd.read_csv(path), original)


def test_validate_labels(loader):
    reference = pd.DataFrame({"class": ["A", "B"]})
    assert loader.validate_labels(pd.DataFrame({"label": ["A", "B"]}), reference) is True
    assert loader.validate_labels(pd.DataFrame({"label": ["A", "C"]}), reference) is False
