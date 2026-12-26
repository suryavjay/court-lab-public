"""Score a row using the exported logistic equation."""

import math


def predict(x, coefficients):
    if len(x) != len(coefficients["weights"]):
        raise ValueError("Features do not match fitted artifact")
    z = coefficients["intercept"] + math.fsum(w * v for w, v in zip(coefficients["weights"], x))
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
