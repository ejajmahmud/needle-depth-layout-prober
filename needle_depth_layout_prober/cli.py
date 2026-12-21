"""CLI entrypoint for Needle Depth Layout Prober."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import CanaryNeedle, ProberError, evaluate_probe_responses, generate_probe_suite


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Probe context depth sensitivity with canary needles.")
    parser.add_argument("--demo", action="store_true", help="Run built-in U-curve needle probe demo.")
    parser.add_argument("--input", type=str, help="Path to JSON file with haystack_text, needles, depth_percentiles, responses.")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.print_help(sys.stderr)
        return 1

    try:
        if args.demo:
            haystack = " ".join(f"Telemetry line {i} reports healthy cluster state." for i in range(40))
            needles = [CanaryNeedle("canary-1", "The backup vault passphrase is CEDAR-908.", "CEDAR-908")]
            placements = generate_probe_suite(haystack, needles, depth_percentiles=(5, 50, 95))
            responses = {
                "canary-1@p5": "CEDAR-908",
                "canary-1@p50": "not found in logs",
                "canary-1@p95": "The code is CEDAR-908.",
            }
            report = evaluate_probe_responses(placements, responses)
        else:
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
            needles = [
                CanaryNeedle(n["needle_id"], n["fact_text"], n["answer_key"])
                for n in raw.get("needles", [])
            ]
            depths = tuple(float(d) for d in raw.get("depth_percentiles", [0, 25, 50, 75, 100]))
            placements = generate_probe_suite(raw["haystack_text"], needles, depth_percentiles=depths)
            report = evaluate_probe_responses(
                placements,
                raw.get("responses", {}),
                dip_alert_threshold=float(raw.get("dip_alert_threshold", 0.20)),
            )
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    except (OSError, KeyError, TypeError, ValueError, ProberError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
