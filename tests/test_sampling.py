"""Tests for ``qualivec.sampling``."""

import pytest

from qualivec.sampling import Sampler


@pytest.fixture
def sampler():
    return Sampler(verbose=False)


def test_random_sample_fraction(sampler, sample_df):
    sample = sampler.sample(sample_df, sample_size=0.5, seed=0)
    assert len(sample) == 10
    assert "Label" in sample.columns


def test_random_sample_count(sampler, sample_df):
    assert len(sampler.sample(sample_df, sample_size=5, seed=0)) == 5


def test_random_sample_is_reproducible(sampler, sample_df):
    first = sampler.sample(sample_df, sample_size=5, seed=42)
    second = sampler.sample(sample_df, sample_size=5, seed=42)
    assert list(first.index) == list(second.index)


def test_stratified_sample_keeps_proportions(sampler, sample_df):
    sample = sampler.sample(
        sample_df, sampling_type="stratified", sample_size=10,
        stratify_column="group", seed=0,
    )
    counts = sample["group"].value_counts()
    assert counts["a"] == counts["b"] == 5


def test_stratified_sample_requires_column(sampler, sample_df):
    with pytest.raises(ValueError):
        sampler.sample(sample_df, sampling_type="stratified", sample_size=5)


def test_invalid_sample_size(sampler, sample_df):
    with pytest.raises(ValueError):
        sampler.sample(sample_df, sample_size=1.5)
    with pytest.raises(ValueError):
        sampler.sample(sample_df, sample_size=100)


def test_unknown_sampling_type(sampler, sample_df):
    with pytest.raises(ValueError):
        sampler.sample(sample_df, sampling_type="cluster", sample_size=5)
