import pytest

from slrta.eval.monitoring import monitoring_metrics


def test_alert_burden_and_calibration():
    m = monitoring_metrics([0, 0, 1, 1], [0.1, 0.8, 0.3, 1], 0.5, bins=2)
    assert (m["alerts"], m["false_alerts"], m["true_alerts"], m["missed_positives"]) == (2, 1, 1, 1)
    assert m["false_alerts_per_1000_evaluated_nodes"] == 250
    assert m["false_positive_rate"] == 0.5
    assert m["brier_score"] == pytest.approx(0.285)
    assert m["expected_calibration_error"] == pytest.approx(0.35)
    assert m["calibration_bins"][-1]["count"] == 2


def test_missing_support_does_not_look_like_zero_error():
    m = monitoring_metrics([], [], 0.5)
    assert m["brier_score"] is None
    assert m["expected_calibration_error"] is None
    assert m["false_positive_rate"] is None
    assert all(bucket["mean_probability"] is None for bucket in m["calibration_bins"])


@pytest.mark.parametrize("inputs", [([0], [], 0.5), ([2], [0.2], 0.5), ([1], [float("nan")], 0.5), ([1], [0.7], 1.1)])
def test_rejects_invalid_inputs(inputs):
    with pytest.raises(ValueError):
        monitoring_metrics(*inputs)
