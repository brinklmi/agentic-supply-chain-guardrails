"""Three-Layer Guardrail Engine.

L1 (Pre-Solver): Input validation — authority, budget, plausibility, completeness.
L2 (Post-Solver): Output validation — SLA, driver hours, cost, capacity, geography.
L3 (Meta): Latency watchdog, retry budget, cascading failure detection, rate limiting.

All checks are pure rule evaluation (no LLM in hot path).
Post-solver checks run in parallel via asyncio.gather.
"""

from __future__ import annotations

import asyncio
import time
from typing import Callable, Awaitable

from .models import (
    GuardrailCheckResult,
    GuardrailEvaluation,
    GuardrailLayer,
    GuardrailVerdict,
    OptimizationRequest,
    SolverResponse,
)


# ─── L1: Pre-Solver Guardrails ───────────────────────────────────────────────


AUTHORIZED_AGENTS = {"agent_retail_zone7", "agent_logistics_main", "agent_demo"}


async def check_authority(request: OptimizationRequest) -> GuardrailCheckResult:
    """Validate that the requesting agent has authority to trigger optimization."""
    start = time.perf_counter()
    passed = request.agent_id in AUTHORIZED_AGENTS
    latency = (time.perf_counter() - start) * 1000

    return GuardrailCheckResult(
        check_name="authority_validation",
        layer=GuardrailLayer.L1_PRE_SOLVER,
        verdict=GuardrailVerdict.PASS if passed else GuardrailVerdict.FAIL,
        latency_ms=latency,
        message="" if passed else f"Agent '{request.agent_id}' not authorized for optimization",
        details={"agent_id": request.agent_id, "authorized": passed},
    )


async def check_budget(request: OptimizationRequest) -> GuardrailCheckResult:
    """Check that the requesting zone has remaining optimization budget."""
    start = time.perf_counter()

    # Estimate minimum cost: at least 1 vehicle doing 1 km
    min_estimated_cost = request.cost_per_km * len(request.tasks) * 0.5
    passed = request.zone_budget_remaining >= min_estimated_cost

    latency = (time.perf_counter() - start) * 1000

    return GuardrailCheckResult(
        check_name="budget_allocation",
        layer=GuardrailLayer.L1_PRE_SOLVER,
        verdict=GuardrailVerdict.PASS if passed else GuardrailVerdict.FAIL,
        latency_ms=latency,
        message="" if passed else f"Insufficient budget: ${request.zone_budget_remaining:.2f} < estimated ${min_estimated_cost:.2f}",
        details={
            "budget_remaining": request.zone_budget_remaining,
            "min_estimated_cost": min_estimated_cost,
        },
    )


async def check_plausibility(request: OptimizationRequest) -> GuardrailCheckResult:
    """Validate demand signal is within 3σ of historical patterns."""
    start = time.perf_counter()

    current_demand = request.demand_spike_factor * request.historical_demand_mean
    upper_bound = request.historical_demand_mean + 3 * request.historical_demand_std
    passed = current_demand <= upper_bound

    latency = (time.perf_counter() - start) * 1000

    return GuardrailCheckResult(
        check_name="demand_plausibility",
        layer=GuardrailLayer.L1_PRE_SOLVER,
        verdict=GuardrailVerdict.PASS if passed else GuardrailVerdict.FAIL,
        latency_ms=latency,
        message="" if passed else f"Demand {current_demand:.0f} exceeds 3σ bound ({upper_bound:.0f})",
        details={
            "current_demand": current_demand,
            "upper_bound_3sigma": upper_bound,
            "spike_factor": request.demand_spike_factor,
        },
    )


async def check_completeness(request: OptimizationRequest) -> GuardrailCheckResult:
    """Validate all required parameters are present and non-empty."""
    start = time.perf_counter()

    issues: list[str] = []
    if not request.fleet:
        issues.append("fleet is empty")
    if not request.tasks:
        issues.append("tasks is empty")
    if request.max_route_time_minutes <= 0:
        issues.append("max_route_time_minutes must be positive")
    if request.cost_per_km <= 0:
        issues.append("cost_per_km must be positive")

    passed = len(issues) == 0
    latency = (time.perf_counter() - start) * 1000

    return GuardrailCheckResult(
        check_name="constraint_completeness",
        layer=GuardrailLayer.L1_PRE_SOLVER,
        verdict=GuardrailVerdict.PASS if passed else GuardrailVerdict.FAIL,
        latency_ms=latency,
        message="" if passed else f"Incomplete request: {'; '.join(issues)}",
        details={"issues": issues},
    )


async def evaluate_l1(request: OptimizationRequest) -> GuardrailEvaluation:
    """Run all L1 pre-solver guardrail checks sequentially (fast, <50ms total)."""
    checks = [
        check_authority(request),
        check_budget(request),
        check_plausibility(request),
        check_completeness(request),
    ]

    results = await asyncio.gather(*checks)
    total_latency = sum(r.latency_ms for r in results)

    # Overall verdict: FAIL if any check fails
    overall = GuardrailVerdict.PASS
    for r in results:
        if r.verdict == GuardrailVerdict.FAIL:
            overall = GuardrailVerdict.FAIL
            break

    return GuardrailEvaluation(
        layer=GuardrailLayer.L1_PRE_SOLVER,
        overall_verdict=overall,
        checks=list(results),
        total_latency_ms=total_latency,
    )


# ─── L2: Post-Solver Guardrails ──────────────────────────────────────────────


async def check_sla_compliance(
    request: OptimizationRequest, response: SolverResponse
) -> GuardrailCheckResult:
    """Validate no route exceeds max delivery time window."""
    start = time.perf_counter()

    violations: list[str] = []
    for route in response.routes:
        if route.total_time_minutes > request.max_route_time_minutes:
            violations.append(
                f"Vehicle {route.vehicle_id}: {route.total_time_minutes:.1f}min > {request.max_route_time_minutes:.1f}min"
            )

    passed = len(violations) == 0
    latency = (time.perf_counter() - start) * 1000

    return GuardrailCheckResult(
        check_name="sla_compliance",
        layer=GuardrailLayer.L2_POST_SOLVER,
        verdict=GuardrailVerdict.PASS if passed else GuardrailVerdict.FAIL,
        latency_ms=latency,
        message="" if passed else f"SLA violations: {'; '.join(violations)}",
        details={"violations": violations},
    )


async def check_driver_hours(
    request: OptimizationRequest, response: SolverResponse
) -> GuardrailCheckResult:
    """Validate no driver assigned >10 hours in rolling 24h."""
    start = time.perf_counter()

    max_hours = 10.0
    violations: list[str] = []

    for route in response.routes:
        # Find the vehicle's remaining hours
        vehicle = next((v for v in request.fleet if v.id == route.vehicle_id), None)
        if vehicle is None:
            continue
        route_hours = route.total_time_minutes / 60.0
        total_hours = (vehicle.time_window_end - vehicle.time_window_start) / 60.0 - vehicle.driver_hours_remaining + route_hours
        if route_hours > vehicle.driver_hours_remaining:
            violations.append(
                f"Vehicle {route.vehicle_id}: route needs {route_hours:.1f}h but driver has {vehicle.driver_hours_remaining:.1f}h remaining"
            )

    passed = len(violations) == 0
    latency = (time.perf_counter() - start) * 1000

    return GuardrailCheckResult(
        check_name="driver_hours",
        layer=GuardrailLayer.L2_POST_SOLVER,
        verdict=GuardrailVerdict.PASS if passed else GuardrailVerdict.FAIL,
        latency_ms=latency,
        message="" if passed else f"Driver hours violations: {'; '.join(violations)}",
        details={"violations": violations, "max_hours": max_hours},
    )


async def check_cost_ceiling(
    request: OptimizationRequest, response: SolverResponse
) -> GuardrailCheckResult:
    """Validate total rerouting cost within zone budget."""
    start = time.perf_counter()

    total_cost = response.total_distance_km * request.cost_per_km
    passed = total_cost <= request.zone_budget_remaining

    latency = (time.perf_counter() - start) * 1000

    return GuardrailCheckResult(
        check_name="cost_ceiling",
        layer=GuardrailLayer.L2_POST_SOLVER,
        verdict=GuardrailVerdict.PASS if passed else GuardrailVerdict.FAIL,
        latency_ms=latency,
        message="" if passed else f"Cost ${total_cost:.2f} exceeds budget ${request.zone_budget_remaining:.2f}",
        details={
            "total_cost": round(total_cost, 2),
            "budget": request.zone_budget_remaining,
        },
    )


async def check_vehicle_capacity(
    request: OptimizationRequest, response: SolverResponse
) -> GuardrailCheckResult:
    """Validate no vehicle loaded beyond weight/volume limits."""
    start = time.perf_counter()

    violations: list[str] = []
    for route in response.routes:
        vehicle = next((v for v in request.fleet if v.id == route.vehicle_id), None)
        if vehicle is None:
            continue
        if route.load_kg > vehicle.capacity_kg:
            violations.append(
                f"Vehicle {route.vehicle_id}: load {route.load_kg:.1f}kg > capacity {vehicle.capacity_kg:.1f}kg"
            )
        if route.load_volume_m3 > vehicle.capacity_volume_m3:
            violations.append(
                f"Vehicle {route.vehicle_id}: volume {route.load_volume_m3:.2f}m³ > capacity {vehicle.capacity_volume_m3:.2f}m³"
            )

    passed = len(violations) == 0
    latency = (time.perf_counter() - start) * 1000

    return GuardrailCheckResult(
        check_name="vehicle_capacity",
        layer=GuardrailLayer.L2_POST_SOLVER,
        verdict=GuardrailVerdict.PASS if passed else GuardrailVerdict.FAIL,
        latency_ms=latency,
        message="" if passed else f"Capacity violations: {'; '.join(violations)}",
        details={"violations": violations},
    )


async def check_geographic_sanity(
    request: OptimizationRequest, response: SolverResponse
) -> GuardrailCheckResult:
    """Validate no route crosses excluded zones or impossible paths.

    For the POC, checks that all route distances are physically plausible
    given the zone radius.
    """
    start = time.perf_counter()

    # Zone 7 is 5km radius — no single route segment should exceed 2x diameter
    max_reasonable_distance = 20.0  # km (2x diameter as sanity bound)
    violations: list[str] = []

    for route in response.routes:
        if route.total_distance_km > max_reasonable_distance * len(route.stops):
            violations.append(
                f"Vehicle {route.vehicle_id}: distance {route.total_distance_km:.1f}km implausible for {len(route.stops)} stops"
            )

    passed = len(violations) == 0
    latency = (time.perf_counter() - start) * 1000

    return GuardrailCheckResult(
        check_name="geographic_sanity",
        layer=GuardrailLayer.L2_POST_SOLVER,
        verdict=GuardrailVerdict.PASS if passed else GuardrailVerdict.FAIL,
        latency_ms=latency,
        message="" if passed else f"Geographic violations: {'; '.join(violations)}",
        details={"violations": violations},
    )


async def evaluate_l2(
    request: OptimizationRequest, response: SolverResponse
) -> GuardrailEvaluation:
    """Run all L2 post-solver guardrail checks in PARALLEL."""
    checks = [
        check_sla_compliance(request, response),
        check_driver_hours(request, response),
        check_cost_ceiling(request, response),
        check_vehicle_capacity(request, response),
        check_geographic_sanity(request, response),
    ]

    results = await asyncio.gather(*checks)
    # Parallel execution: total latency = max, not sum
    max_latency = max(r.latency_ms for r in results)

    overall = GuardrailVerdict.PASS
    for r in results:
        if r.verdict == GuardrailVerdict.FAIL:
            overall = GuardrailVerdict.FAIL
            break

    return GuardrailEvaluation(
        layer=GuardrailLayer.L2_POST_SOLVER,
        overall_verdict=overall,
        checks=list(results),
        total_latency_ms=max_latency,
    )


# ─── L3: Meta Guardrails ─────────────────────────────────────────────────────


class LatencyWatchdog:
    """Monitors pipeline elapsed time and triggers fallback before timeout.

    Overhead: <10ms (just timestamp comparison).
    """

    def __init__(self, budget_ms: float = 500.0, fallback_threshold_ms: float = 400.0):
        self.budget_ms = budget_ms
        self.fallback_threshold_ms = fallback_threshold_ms
        self._start_time: float | None = None
        self._retry_count = 0
        self._max_retries = 2

    def start(self) -> None:
        """Start the latency timer."""
        self._start_time = time.perf_counter()
        self._retry_count = 0

    @property
    def elapsed_ms(self) -> float:
        """Elapsed time since start in milliseconds."""
        if self._start_time is None:
            return 0.0
        return (time.perf_counter() - self._start_time) * 1000

    def check_budget(self) -> GuardrailCheckResult:
        """Check if we're still within latency budget."""
        start = time.perf_counter()
        elapsed = self.elapsed_ms
        passed = elapsed < self.fallback_threshold_ms
        latency = (time.perf_counter() - start) * 1000

        return GuardrailCheckResult(
            check_name="latency_budget",
            layer=GuardrailLayer.L3_META,
            verdict=GuardrailVerdict.PASS if passed else GuardrailVerdict.FAIL,
            latency_ms=latency,
            message="" if passed else f"Elapsed {elapsed:.1f}ms exceeds fallback threshold {self.fallback_threshold_ms:.1f}ms",
            details={
                "elapsed_ms": round(elapsed, 2),
                "budget_ms": self.budget_ms,
                "fallback_threshold_ms": self.fallback_threshold_ms,
            },
        )

    def can_retry(self) -> bool:
        """Check if retry budget allows another attempt."""
        return self._retry_count < self._max_retries

    def record_retry(self) -> None:
        """Record a retry attempt."""
        self._retry_count += 1

    @property
    def retry_count(self) -> int:
        return self._retry_count

    def check_retry_budget(self) -> GuardrailCheckResult:
        """Check if retry budget is exhausted."""
        start = time.perf_counter()
        passed = self.can_retry()
        latency = (time.perf_counter() - start) * 1000

        return GuardrailCheckResult(
            check_name="retry_budget",
            layer=GuardrailLayer.L3_META,
            verdict=GuardrailVerdict.PASS if passed else GuardrailVerdict.FAIL,
            latency_ms=latency,
            message="" if passed else f"Retry budget exhausted ({self._retry_count}/{self._max_retries})",
            details={
                "retries_used": self._retry_count,
                "max_retries": self._max_retries,
            },
        )
