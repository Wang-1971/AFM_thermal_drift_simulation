"""Tests for image-error metrics, SSIM, and metric flattening."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation import image_error_metrics, structural_similarity, flatten_metrics


def test_ssim_is_one_for_identical_images():
    rng = np.random.default_rng(0)
    image = rng.normal(size=(64, 64))
    assert structural_similarity(image, image, data_range=5.0) == pytest.approx(1.0)


def test_ssim_decreases_for_noisy_image():
    rng = np.random.default_rng(1)
    reference = rng.normal(size=(64, 64))
    observed = reference + 0.1 * rng.normal(size=reference.shape)
    similarity = structural_similarity(reference, observed, data_range=5.0)
    assert 0.0 < similarity < 1.0


def test_image_error_metrics_known_values():
    reference = np.zeros((10, 10))
    observed = np.ones((10, 10))
    metrics = image_error_metrics(reference, observed)
    assert metrics["rmse_nm"] == pytest.approx(1.0)
    assert metrics["mae_nm"] == pytest.approx(1.0)
    assert metrics["mean_signed_error_nm"] == pytest.approx(1.0)
    assert metrics["max_abs_error_nm"] == pytest.approx(1.0)
    assert metrics["n_pixels_compared"] == 100
    # Two constant images with different means have near-zero local SSIM when
    # the data range is fixed at 1 nm.
    assert 0.0 <= metrics["ssim"] < 0.01
    assert metrics["ssim_data_range_nm"] == pytest.approx(1.0)


def test_invalid_mask_is_reported_and_ssim_requires_complete_image():
    reference = np.zeros((8, 8))
    observed = np.ones((8, 8))
    observed[0, 0] = np.nan
    mask = np.ones_like(reference, dtype=bool)
    mask[0, 0] = False
    metrics = image_error_metrics(reference, observed, valid_mask=mask)
    assert metrics["n_pixels_excluded"] == 1
    assert metrics["n_pixels_compared"] == 63
    assert metrics["rmse_nm"] == pytest.approx(1.0)
    assert metrics["ssim"] is None


def test_flatten_metrics_preserves_numeric_leaves():
    nested = {"a": 1.0, "b": {"c": 2, "features": [1, 2]}}
    flattened = flatten_metrics(nested)
    assert flattened["a"] == 1.0
    assert flattened["b_c"] == 2
    assert flattened["b_features"].startswith("<list")
