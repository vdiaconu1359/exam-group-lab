"""Small, dependency-free inference routine for the fitted logistic regression."""

from math import exp, fsum

SUBJECTS = ("math", "reading", "writing")


def probabilities(model, scores):
    if tuple(model["features"]) != SUBJECTS:
        raise ValueError("Unexpected feature order")
    scaled = [(x - mean) / scale for x, mean, scale in
              zip(scores, model["mean"], model["scale"], strict=True)]
    logits = [bias + fsum(w * x for w, x in zip(weights, scaled, strict=True))
              for weights, bias in zip(model["weights"], model["bias"], strict=True)]
    peak = max(logits)
    values = [exp(x - peak) for x in logits]
    total = fsum(values)
    return dict(zip(model["classes"], [v / total for v in values], strict=True))
