# Clean fraud-monitoring scorecard

The clean dynamic training output (`dynamic_results.json`) now includes `test_monitoring` and a `monitoring` section for each test snapshot. These are aggregate reports of held-out labeled nodes when first observed, at the frozen validation-selected threshold. They do not expose transaction records or tune an alert threshold on the test set.

- **Alert workload:** number of alerts, false alerts and missed positives. The normalized denominator is 1,000 evaluated nodes, not elapsed days; snapshot indices do not establish monitored wall time.
- **Calibration:** Brier score, ten equal-width reliability bins and support-weighted expected calibration error. Empty bins are explicitly marked; compare their support before treating the results as reliable.
- **Monitoring:** compare workload and calibration by snapshot next to the existing precision/recall metrics. These are offline estimates on labeled data, not production performance.

A rerun with a licensed, chronologically held-out dataset is necessary before publishing any new performance figures.

## Acceptance gate

Keep a reviewed JSON policy before inspecting test results: provide
`min_positive_count`, `min_negative_count`, `min_average_precision`,
`max_calibration_error`, and `max_false_alerts_per_1000_evaluated_nodes`. Choose
those limits for the specific review team's workload and fraud costs; there is
no generic default policy.

```sh
python scripts/check_clean_model_readiness.py --report outputs/metrics/dynamic_results.json --policy policy.json
```

The command reports structured reasons and exits non-zero when evidence is
missing or out of policy. The report identifies the trusted input snapshots
and checkpoint by digest. Holdout support, first-observation masks, split
chronology, a frozen threshold, calibration and alert workload are checked.
A synthetic test of the gate is not model validation. This command does not
run the model or any attack workflow.
