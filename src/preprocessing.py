
"""Leakage-safe preprocessing for the CMS VAE benchmark."""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_data(
    features: np.ndarray,
    labels: np.ndarray,
    random_state: int = 42,
) -> Dict[str, np.ndarray]:
    """Split background events and scale using background training data only.

    Labels:
        0: background
        1: signal

    Signal events are excluded from model training and validation.
    They are retained for evaluation only.
    """
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels)

    if features.ndim != 2 or labels.ndim != 1:
        raise ValueError("Features must be 2D and labels must be 1D.")

    if len(features) != len(labels):
        raise ValueError("Features and labels must have equal lengths.")

    if len(features) < 10:
        raise ValueError("At least 10 events are required.")

    if not np.isfinite(features).all():
        raise ValueError("Features contain NaN or infinite values.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must contain only 0 (background) or 1 (signal).")

    background = features[labels == 0]
    signal = features[labels == 1]

    if len(background) < 10:
        raise ValueError("At least 10 background events are required.")

    if len(signal) < 1:
        raise ValueError("At least one signal event is required.")

    background_train, background_temp = train_test_split(
        background,
        test_size=0.30,
        random_state=random_state,
        shuffle=True,
    )

    background_val, background_test = train_test_split(
        background_temp,
        test_size=0.50,
        random_state=random_state,
        shuffle=True,
    )

    scaler = StandardScaler()
    background_train_scaled = scaler.fit_transform(background_train)
    background_val_scaled = scaler.transform(background_val)
    background_test_scaled = scaler.transform(background_test)
    signal_scaled = scaler.transform(signal)

    return {
        "X_train": background_train_scaled.astype(np.float32),
        "X_val": background_val_scaled.astype(np.float32),
        "X_background_test": background_test_scaled.astype(np.float32),
        "X_signal_test": signal_scaled.astype(np.float32),
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
    }
