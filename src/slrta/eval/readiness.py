"""Release checks for clean, chronological defender-side evaluation only."""

import hashlib
import math
import re
from pathlib import Path


def snapshot_digest(directory):
    """Identify the ordered snapshot content without exposing rows or host paths."""
    paths = sorted(Path(directory).glob("graph_*.pt"), key=lambda path: int(path.stem.rsplit("_", 1)[1]))
    if not paths:
        raise ValueError("No graph snapshots to identify")
    digests = hashlib.sha256()
    for path in paths:
        with path.open("rb") as handle:
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digests.update(f"{path.name}:{digest.hexdigest()}\n".encode())
    return digests.hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def evaluate(summary, policy):
    """Return release blockers; check frozen-policy evidence rather than retuning it."""
    errors = []
    for key in ("min_positive_count", "min_negative_count"):
        if type(policy.get(key)) is not int or policy[key] < 1:
            errors.append(f"policy {key} must be a positive integer")
    for key in ("min_average_precision", "max_calibration_error"):
        value = policy.get(key)
        if not finite(value) or not 0 <= value <= 1:
            errors.append(f"policy {key} must be between 0 and 1")
    max_false = policy.get("max_false_alerts_per_1000_evaluated_nodes")
    if not finite(max_false) or not 0 <= max_false <= 1000:
        errors.append("policy max_false_alerts_per_1000_evaluated_nodes must be between 0 and 1000")
    if errors:
        return errors

    evidence = summary.get("clean_evaluation", {})
    if not isinstance(evidence, dict):
        return ["missing clean evaluation evidence"]
    if evidence.get("protocol_version") != 1 or evidence.get("all_first_seen_masks") is not True:
        errors.append("clean chronological evidence must use first-observation masks")
    for key, value in (
        ("checkpoint_sha256", summary.get("checkpoint_sha256")),
        ("snapshot_sha256", evidence.get("snapshot_sha256")),
    ):
        if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
            errors.append(f"missing or invalid {key}")
    stages = summary.get("split")
    if not isinstance(stages, dict):
        return errors + ["missing chronological split"]
    windows = [stages.get(k) for k in ("train", "val", "test")]
    if not all(isinstance(window, list) and window for window in windows):
        return errors + ["missing chronological split"]
    indices = [i for window in windows for i in window]
    if not all(type(i) is int for i in indices) or indices != list(range(len(indices))):
        errors.append("splits overlap, are out of order, or skip snapshots")
    rows = summary.get("test_per_snapshot_metrics")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows) or [
        row.get("snapshot_index") for row in rows
    ] != windows[-1]:
        errors.append("per-snapshot evidence does not match the held-out split")

    val_metrics, test_metrics, workload, classes = (
        summary.get(key) for key in ("val_metrics", "test_metrics", "test_monitoring", "class_distribution")
    )
    if not all(isinstance(block, dict) for block in (val_metrics, test_metrics, workload, classes)):
        return errors + ["missing test metrics or alert workload"]
    cutoff = summary.get("selected_threshold")
    if not finite(cutoff) or not 0 <= cutoff <= 1 or any(
        block.get("threshold") != cutoff for block in (val_metrics, test_metrics, workload)
    ):
        errors.append("validation-selected threshold was not frozen consistently")
    cohort = classes.get("test", {})
    if not isinstance(cohort, dict):
        return errors + ["missing held-out class support"]
    positives, negatives = cohort.get("positive"), cohort.get("negative")
    if type(positives) is not int or positives < policy["min_positive_count"]:
        errors.append("insufficient held-out positive support")
    if type(negatives) is not int or negatives < policy["min_negative_count"]:
        errors.append("insufficient held-out negative support")
    if type(positives) is int and type(negatives) is int and any(
        block.get("n_samples") != positives + negatives for block in (test_metrics, workload)
    ):
        errors.append("test support differs across evidence sections")
    perf = test_metrics.get("pr_auc")
    calibration = workload.get("expected_calibration_error")
    false_alerts = workload.get("false_alerts_per_1000_evaluated_nodes")
    if not finite(perf) or not policy["min_average_precision"] <= perf <= 1:
        errors.append("held-out average precision is missing or below policy")
    if not finite(calibration) or not 0 <= calibration <= policy["max_calibration_error"]:
        errors.append("held-out calibration error is missing or above policy")
    if not finite(false_alerts) or not 0 <= false_alerts <= max_false:
        errors.append("held-out false alert burden is missing or above policy")
    return errors
