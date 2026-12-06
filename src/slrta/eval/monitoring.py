"""Aggregate clean evaluation outcomes for a fraud-monitoring scorecard."""

import math


def monitoring_metrics(labels, probabilities, threshold, bins=10):
    """Summarize alert workload and calibration of a frozen test evaluation."""
    labels, probabilities = list(labels), [float(p) for p in probabilities]
    threshold = float(threshold)
    if len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must align")
    if not isinstance(bins, int) or not 1 <= bins <= 100:
        raise ValueError("bins must be an integer between 1 and 100")
    if not 0 <= threshold <= 1 or any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("probabilities and threshold must be finite values in [0, 1]")
    if any(y not in (0, 1) for y in labels):
        raise ValueError("labels must be binary")

    groups = [[0, 0.0, 0] for _ in range(bins)]
    fp = tp = fn = tn = 0
    for label, probability in zip(labels, probabilities):
        bucket = groups[min(int(probability * bins), bins - 1)]
        bucket[0] += 1
        bucket[1] += probability
        bucket[2] += int(label)
        if probability >= threshold:
            if label:
                tp += 1
            else:
                fp += 1
        elif label:
            fn += 1
        else:
            tn += 1
    count = len(labels)
    calibration = [
        {
            "lower": i / bins, "upper": (i + 1) / bins, "count": n,
            "mean_probability": score_sum / n if n else None,
            "observed_positive_rate": positive / n if n else None,
        }
        for i, (n, score_sum, positive) in enumerate(groups)
    ]
    ece = math.fsum(
        abs(group["mean_probability"] - group["observed_positive_rate"]) * group["count"]
        for group in calibration if group["count"]
    )
    return {
        "n_samples": count, "threshold": threshold,
        "alerts": tp + fp, "true_alerts": tp, "false_alerts": fp, "missed_positives": fn,
        "false_alerts_per_1000_evaluated_nodes": 1000.0 * fp / count if count else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "brier_score": math.fsum((p - y) ** 2 for p, y in zip(probabilities, labels)) / count if count else None,
        "expected_calibration_error": ece / count if count else None,
        "calibration_bins": calibration,
    }
