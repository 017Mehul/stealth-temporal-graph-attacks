# Clean fraud-monitoring scorecard

The clean dynamic training output (`dynamic_results.json`) now includes `test_monitoring` and a `monitoring` section for each test snapshot. These are aggregate reports of held-out labeled nodes when first observed, at the frozen validation-selected threshold. They do not expose transaction records or tune an alert threshold on the test set.

- **Alert workload:** number of alerts, false alerts and missed positives. The normalized denominator is 1,000 evaluated nodes, not elapsed days; snapshot indices do not establish monitored wall time.
- **Calibration:** Brier score, ten equal-width reliability bins and support-weighted expected calibration error. Empty bins are explicitly marked; compare their support before treating the results as reliable.
- **Monitoring:** compare workload and calibration by snapshot next to the existing precision/recall metrics. These are offline estimates on labeled data, not production performance.

A rerun with a licensed, chronologically held-out dataset is necessary before publishing any new performance figures.
