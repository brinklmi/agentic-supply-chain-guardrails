"""Benchmark Harness.

Runs N pipeline executions, collects latency distributions, and produces
a structured report (JSON + terminal table) showing where time is spent.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field
from typing import Optional

from rich.console import Console
from rich.table import Table

from .engine import PipelineEngine
from .models import PipelineOutcome, PipelineTrace, ScenarioConfig
from .scenario import ScenarioGenerator
from .simulator import CuOptSimulator


@dataclass
class BenchmarkReport:
    """Structured benchmark results."""

    num_requests: int = 0
    e2e_latencies_ms: list[float] = field(default_factory=list)
    l1_latencies_ms: list[float] = field(default_factory=list)
    solver_latencies_ms: list[float] = field(default_factory=list)
    l2_latencies_ms: list[float] = field(default_factory=list)
    l3_overheads_ms: list[float] = field(default_factory=list)
    guardrail_percentages: list[float] = field(default_factory=list)
    outcomes: dict[str, int] = field(default_factory=dict)
    retries_total: int = 0
    fallback_count: int = 0
    rejection_count: int = 0

    @property
    def e2e_p50(self) -> float:
        if not self.e2e_latencies_ms:
            return 0.0
        sorted_vals = sorted(self.e2e_latencies_ms)
        return sorted_vals[len(sorted_vals) // 2]

    @property
    def e2e_p95(self) -> float:
        if not self.e2e_latencies_ms:
            return 0.0
        sorted_vals = sorted(self.e2e_latencies_ms)
        idx = int(len(sorted_vals) * 0.95)
        return sorted_vals[min(idx, len(sorted_vals) - 1)]

    @property
    def e2e_p99(self) -> float:
        if not self.e2e_latencies_ms:
            return 0.0
        sorted_vals = sorted(self.e2e_latencies_ms)
        idx = int(len(sorted_vals) * 0.99)
        return sorted_vals[min(idx, len(sorted_vals) - 1)]

    @property
    def avg_guardrail_percentage(self) -> float:
        if not self.guardrail_percentages:
            return 0.0
        return statistics.mean(self.guardrail_percentages)

    @property
    def fallback_rate(self) -> float:
        if self.num_requests == 0:
            return 0.0
        return self.fallback_count / self.num_requests

    def to_dict(self) -> dict:
        """Export as JSON-serializable dict."""
        return {
            "summary": {
                "num_requests": self.num_requests,
                "e2e_latency_p50_ms": round(self.e2e_p50, 2),
                "e2e_latency_p95_ms": round(self.e2e_p95, 2),
                "e2e_latency_p99_ms": round(self.e2e_p99, 2),
                "avg_guardrail_percentage": round(self.avg_guardrail_percentage, 1),
                "fallback_activation_rate": round(self.fallback_rate * 100, 1),
                "total_retries": self.retries_total,
            },
            "outcomes": self.outcomes,
            "latency_breakdown": {
                "l1_pre_solver_avg_ms": round(statistics.mean(self.l1_latencies_ms), 2) if self.l1_latencies_ms else 0,
                "solver_avg_ms": round(statistics.mean(self.solver_latencies_ms), 2) if self.solver_latencies_ms else 0,
                "l2_post_solver_avg_ms": round(statistics.mean(self.l2_latencies_ms), 2) if self.l2_latencies_ms else 0,
                "l3_overhead_avg_ms": round(statistics.mean(self.l3_overheads_ms), 2) if self.l3_overheads_ms else 0,
            },
            "targets": {
                "e2e_p50_target_ms": 300,
                "e2e_p95_target_ms": 450,
                "e2e_p99_target_ms": 500,
                "guardrail_percentage_target": 40,
                "fallback_rate_target_pct": 5,
            },
            "target_compliance": {
                "e2e_p50_pass": self.e2e_p50 < 300,
                "e2e_p95_pass": self.e2e_p95 < 450,
                "e2e_p99_pass": self.e2e_p99 < 500,
                "guardrail_pct_pass": self.avg_guardrail_percentage < 40,
                "fallback_rate_pass": self.fallback_rate < 0.05,
            },
        }

    def to_json(self, indent: int = 2) -> str:
        """Export as formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)


class BenchmarkRunner:
    """Runs the benchmark harness.

    Parameters
    ----------
    config : ScenarioConfig
        Scenario configuration.
    num_requests : int
        Number of pipeline executions to run.
    seed : int | None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        config: Optional[ScenarioConfig] = None,
        num_requests: int = 100,
        seed: Optional[int] = None,
    ):
        self.config = config or ScenarioConfig()
        self.num_requests = num_requests
        self.seed = seed

    async def run(self) -> BenchmarkReport:
        """Execute the full benchmark and return the report."""
        # Set up components
        simulator = CuOptSimulator(
            latency_ms=self.config.solver_latency_ms,
            failure_probability=self.config.solver_failure_probability,
            seed=self.seed,
        )
        engine = PipelineEngine(
            simulator=simulator,
            latency_budget_ms=self.config.total_latency_budget_ms,
            fallback_threshold_ms=self.config.fallback_threshold_ms,
            max_retries=self.config.max_retries,
        )
        generator = ScenarioGenerator(config=self.config, seed=self.seed)

        # Generate requests
        requests = generator.generate_batch(self.num_requests, spike_ratio=0.7)

        # Execute pipeline for each request
        report = BenchmarkReport(num_requests=self.num_requests)

        for request in requests:
            trace = await engine.execute(request)
            self._record_trace(trace, report)

        return report

    def _record_trace(self, trace: PipelineTrace, report: BenchmarkReport) -> None:
        """Record a single pipeline trace into the report."""
        report.e2e_latencies_ms.append(trace.total_latency_ms)
        report.l1_latencies_ms.append(trace.l1_latency_ms)
        report.solver_latencies_ms.append(trace.solver_latency_ms)
        report.l2_latencies_ms.append(trace.l2_latency_ms)
        report.l3_overheads_ms.append(trace.l3_overhead_ms)
        report.guardrail_percentages.append(trace.guardrail_percentage)
        report.retries_total += trace.retries

        outcome_name = trace.outcome.value
        report.outcomes[outcome_name] = report.outcomes.get(outcome_name, 0) + 1

        if trace.fallback_used:
            report.fallback_count += 1
        if trace.outcome == PipelineOutcome.REJECTED:
            report.rejection_count += 1


def print_report(report: BenchmarkReport) -> None:
    """Print a rich terminal table with benchmark results."""
    console = Console()

    # Header
    console.print("\n[bold cyan]═══ Agentic Supply Chain Guardrails — Benchmark Report ═══[/bold cyan]\n")

    # Latency table
    latency_table = Table(title="Latency Distribution (ms)")
    latency_table.add_column("Metric", style="bold")
    latency_table.add_column("Value", justify="right")
    latency_table.add_column("Target", justify="right")
    latency_table.add_column("Status", justify="center")

    def status_icon(passed: bool) -> str:
        return "[green]✓[/green]" if passed else "[red]✗[/red]"

    report_dict = report.to_dict()
    compliance = report_dict["target_compliance"]

    latency_table.add_row(
        "E2E P50", f"{report.e2e_p50:.1f}", "< 300", status_icon(compliance["e2e_p50_pass"])
    )
    latency_table.add_row(
        "E2E P95", f"{report.e2e_p95:.1f}", "< 450", status_icon(compliance["e2e_p95_pass"])
    )
    latency_table.add_row(
        "E2E P99", f"{report.e2e_p99:.1f}", "< 500", status_icon(compliance["e2e_p99_pass"])
    )
    latency_table.add_row(
        "Guardrail %", f"{report.avg_guardrail_percentage:.1f}%", "< 40%",
        status_icon(compliance["guardrail_pct_pass"])
    )
    latency_table.add_row(
        "Fallback Rate", f"{report.fallback_rate * 100:.1f}%", "< 5%",
        status_icon(compliance["fallback_rate_pass"])
    )

    console.print(latency_table)

    # Breakdown table
    breakdown_table = Table(title="\nPer-Layer Latency Breakdown (avg ms)")
    breakdown_table.add_column("Layer", style="bold")
    breakdown_table.add_column("Avg Latency (ms)", justify="right")
    breakdown_table.add_column("Budget (ms)", justify="right")

    breakdown = report_dict["latency_breakdown"]
    breakdown_table.add_row("L1 Pre-Solver", f"{breakdown['l1_pre_solver_avg_ms']:.2f}", "50")
    breakdown_table.add_row("Solver", f"{breakdown['solver_avg_ms']:.2f}", "200")
    breakdown_table.add_row("L2 Post-Solver", f"{breakdown['l2_post_solver_avg_ms']:.2f}", "100")
    breakdown_table.add_row("L3 Overhead", f"{breakdown['l3_overhead_avg_ms']:.2f}", "10")

    console.print(breakdown_table)

    # Outcomes table
    outcomes_table = Table(title="\nPipeline Outcomes")
    outcomes_table.add_column("Outcome", style="bold")
    outcomes_table.add_column("Count", justify="right")
    outcomes_table.add_column("Percentage", justify="right")

    for outcome, count in sorted(report.outcomes.items()):
        pct = (count / report.num_requests) * 100
        outcomes_table.add_row(outcome, str(count), f"{pct:.1f}%")

    console.print(outcomes_table)

    # Summary
    console.print(f"\n[bold]Total Requests:[/bold] {report.num_requests}")
    console.print(f"[bold]Total Retries:[/bold] {report.retries_total}")
    console.print()
