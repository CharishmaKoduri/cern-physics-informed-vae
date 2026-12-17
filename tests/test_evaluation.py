
import numpy as np
import pytest
import torch

from src.evaluate import reconstruction_scores
from src.vae import VAE


def test_reconstruction_scores_shape():
    model = VAE()
    x = np.random.default_rng(7).normal(size=(20, 11)).astype(np.float32)

    scores = reconstruction_scores(model, x)

    assert scores.shape == (20,)
    assert np.isfinite(scores).all()
    assert np.all(scores >= 0)


def test_reconstruction_scores_are_deterministic():
    model = VAE()
    x = np.random.default_rng(7).normal(size=(20, 11)).astype(np.float32)

    first = reconstruction_scores(model, x)
    second = reconstruction_scores(model, x)

    np.testing.assert_allclose(first, second)


def test_reconstruction_scores_reject_invalid_input():
    model = VAE()

    with pytest.raises(ValueError):
        reconstruction_scores(model, np.ones((10, 5)))

    with pytest.raises(ValueError):
        reconstruction_scores(model, np.full((10, 11), np.nan))


def test_reconstruction_scores_reject_empty_input():
    model = VAE()

    with pytest.raises(ValueError):
        reconstruction_scores(model, np.empty((0, 11)))
