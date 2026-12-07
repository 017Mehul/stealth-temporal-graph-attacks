"""Validate an offline clean fraud-monitoring report against an explicit release policy."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slrta.eval.readiness import evaluate  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    args = parser.parse_args()
    try:
        report, policy = (json.loads(path.read_text(encoding="utf-8")) for path in (args.report, args.policy))
        if not isinstance(report, dict) or not isinstance(policy, dict):
            raise ValueError("expected report and policy JSON objects")
        errors = evaluate(report, policy)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({"decision": "blocked" if errors else "passed", "blockers": errors}, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
