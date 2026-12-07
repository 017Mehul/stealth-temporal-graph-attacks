from pathlib import Path
import json
import subprocess
import sys

from slrta.eval.readiness import evaluate, snapshot_digest


def inputs():
    metrics = {"threshold": 0.4, "pr_auc": 0.85, "n_samples": 100}
    report = {
        "clean_evaluation": {"protocol_version": 1, "snapshot_sha256": "a" * 64, "all_first_seen_masks": True},
        "checkpoint_sha256": "b" * 64,
        "split": {"train": [0, 1], "val": [2], "test": [3, 4]},
        "test_per_snapshot_metrics": [{"snapshot_index": 3}, {"snapshot_index": 4}],
        "selected_threshold": 0.4,
        "val_metrics": metrics.copy(),
        "test_metrics": metrics.copy(),
        "test_monitoring": {
            "threshold": 0.4, "n_samples": 100,
            "expected_calibration_error": 0.09, "false_alerts_per_1000_evaluated_nodes": 30,
        },
        "class_distribution": {"test": {"positive": 25, "negative": 75}},
    }
    policy = {
        "min_positive_count": 20, "min_negative_count": 70, "min_average_precision": 0.8,
        "max_calibration_error": 0.1, "max_false_alerts_per_1000_evaluated_nodes": 40,
    }
    return report, policy


def test_accepts_supported_clean_evidence():
    assert evaluate(*inputs()) == []


def test_rejects_overlap_missing_provenance_and_missing_or_bad_metrics():
    report, policy = inputs()
    report["split"]["val"] = [1]
    report["test_metrics"].update(pr_auc=None, threshold=0.5)
    report["clean_evaluation"].pop("snapshot_sha256")
    report["test_monitoring"]["false_alerts_per_1000_evaluated_nodes"] = 41
    assert len(evaluate(report, policy)) == 5


def test_cli_exit_codes(tmp_path):
    report, policy = inputs()
    rp, pp = tmp_path / "report.json", tmp_path / "policy.json"
    rp.write_text(json.dumps(report))
    pp.write_text(json.dumps(policy))
    cli = Path(__file__).resolve().parents[1] / "scripts" / "check_clean_model_readiness.py"
    cmd = [sys.executable, str(cli), "--report", str(rp), "--policy", str(pp)]
    assert subprocess.run(cmd, check=False).returncode == 0
    policy["min_positive_count"] = 26
    pp.write_text(json.dumps(policy))
    assert subprocess.run(cmd, check=False).returncode == 1


def test_snapshot_digest_protects_identity(tmp_path):
    path = tmp_path / "graph_0.pt"
    path.write_bytes(b"synthetic-sequence")
    original = snapshot_digest(tmp_path)
    path.write_bytes(b"changed-sequence")
    assert snapshot_digest(tmp_path) != original
