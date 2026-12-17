# SPDX-License-Identifier: GPL-3.0-or-later
"""bpy-free temporal filters used by manual grounding."""

import math


def _gaussian_weights(sigma, radius):
    if sigma <= 0.0 or radius <= 0:
        return [1.0]
    weights = [math.exp(-0.5 * (k / sigma) ** 2) for k in range(-radius, radius + 1)]
    total = sum(weights)
    return [w / total for w in weights]


def gaussian(values, sigma, radius=None):
    """Truncated Gaussian smoothing with edge-replicate padding."""
    values = list(values)
    if not values:
        return []
    radius = int(math.ceil(3.0 * sigma)) if radius is None else radius
    weights = _gaussian_weights(sigma, radius)
    radius = len(weights) // 2
    last = len(values) - 1
    return [sum(w * values[min(last, max(0, i + k - radius))] for k, w in enumerate(weights))
            for i in range(len(values))]


def lower_envelope(values, window=6, sigma=2.0):
    """Smooth curve that is never above `values` at any sample.

    A moving minimum over +/-window followed by a Gaussian truncated at the same radius:
    every term averaged at sample i is a minimum over a range that contains i.
    """
    values = list(values)
    if not values or window <= 0:
        return values
    last = len(values) - 1
    minimum = [min(values[max(0, i - window):min(last, i + window) + 1]) for i in range(len(values))]
    radius = min(window, int(math.ceil(3.0 * sigma)))
    smoothed = gaussian(minimum, sigma, radius)
    return [min(s, v) for s, v in zip(smoothed, values)]
