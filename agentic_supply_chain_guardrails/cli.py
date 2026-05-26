"""CLI entry point for the guardrail benchmark.

Usage:
    guardrail-bench [--requests N] [--seed S] [--solver-latency MS]
                    [--failure-prob P] [--json-output PATH]
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from .benchmark import BenchmarkRunner, print_report
from .models import ScenarioConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="guardrail-bench",
        description="Benchmark the agentic supply chain guardrail pipeline",
    )
    parser.add_argument(
        "-n", "--requests",
        type=int,
        default=100,
        help="Number of pipeline executions to benchmark (default: 100)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--solver-latency",
        type=float,
        default=80.0,
        help="Simulated solver latency in ms (default: 80)",
    )
    parser.add_argument(
        "--failure-prob",
        type=float,
        default=0.05,
        help="Solver failure probability 0-1 (default: 0.05)",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default=None,
        help="Path to write JSON report (optional)",
    )
    parser.add_argument(
        "--latency-budget",
        type=float,
        default=500.0,
        help="Total pipeline latency budget in ms (default: 500)",
    )
    parser.add_argument(
        "--vehicles",
        type=int,
        default=12,
        help="Number of available vehicles (default: 12)",
    )
    parser.add_argument(
        "--spike-demand",
        type=int,
        default=120,
        help="Spike demand per hour (default: 120)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Main CLI entry point."""
    args = parse_args(argv)

    config = ScenarioConfig(
        solver_latency_ms=args.solver_latency,
        solver_failure_probability=args.failure_prob,
        total_latency_budget_ms=args.latency_budget,
        available_vehicles=args.vehicles,
        spike_demand_per_hour=args.spike_demand,
    )

    runner = BenchmarkRunner(
        config=config,
        num_requests=args.requests,
        seed=args.seed,
    )

    # Run the async benchmark
    report = asyncio.run(runner.run())

    # Print terminal report
    print_report(report)

    # Optionally write JSON
    if args.json_output:
        with open(args.json_output, "w") as f:
            f.write(report.to_json())
        print(f"\nJSON report written to: {args.json_output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
