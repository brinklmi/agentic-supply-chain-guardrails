"""Pipeline Engine - Orchestrates the agent-guardrail-solver loop.

Implements the 10-step pipeline flow from the architecture spec:
1. Receive demand spike signal
2. L1 pre-solver guardrails (<50ms)
3. Construct cuOpt request
4. Invoke solver (<200ms)
5. L2 post-solver guardrails (<100ms, parallel)
6. Return approved plan (or retry/fallback)
7-10. Retry, meta-guardrail, fallback, logging
"""

from __future__ import annotations

import time
from typing import Optional

from .guardrails import LatencyWatchdog, evaluate_l1, evaluate_l2
from .models import (
    GuardrailEvaluation,
    GuardrailLayer,
    GuardrailVerdict,
    OptimizationRequest,
    PipelineOutcome,
    PipelineTrace,
    Route,
    SolverResponse,
    SolverStatus,
)
from .simulator import CuOptSimulator


class FallbackCache:
    """Pre-computed fallback plans, always warm for instant return on timeout.

    In production, these would be refreshed every 5 minutes.
    For the POC, we generate a simple static fallback.
    """

    def __init__(self) -> None:
        self._cache: dict[str, SolverResponse] = {}

    def get_fallback(self, request: OptimizationRequest) -> SolverResponse:
        """Return a cached safe plan for the given zone."""
        if request.zone_id in self._cache:
            return self._cache[request.zone_id]

        # Generate a minimal safe fallback: serve first N tasks with available vehicles
        # This is intentionally conservative
        return SolverResponse(
            request_id=request.request_id,
            status=SolverStatus.FEASIBLE,
            routes=[
                Route(
                    vehicle_id=v.id,
                    stops=[],
                    total_distance_km=0.0,
                    total_time_minutes=0.0,
                    load_kg=0.0,
                    load_volume_m3=0.0,
                )
                for v in request.fleet[:3]  # Conservative: only use 3 vehicles
            ],
            total_distance_km=0.0,
            total_time_minutes=0.0,
            vehicles_used=min(3, len(request.fleet)),
            unserved_tasks=[t.id for t in request.tasks],
            solver_latency_ms=0.0,
        )

    def warm(self, zone_id: str, response: SolverResponse) -> None:
        """Cache a known-good response as fallback for a zone."""
        self._cache[zone_id] = response


class PipelineEngine:
    """Orchestrates the full agent-guardrail-solver pipeline.

    Parameters
    ----------
    simulator : CuOptSimulator
        The solver (simulated or real).
    latency_budget_ms : float
        Total pipeline latency budget.
    fallback_threshold_ms : float
        Elapsed time at which to trigger fallback.
    max_retries : int
        Maximum solver retries on L2 failure.
    """

    def __init__(
        self,
        simulator: Optional[CuOptSimulator] = None,
        latency_budget_ms: float = 500.0,
        fallback_threshold_ms: float = 400.0,
        max_retries: int = 2,
    ):
        self.simulator = simulator or CuOptSimulator()
        self.latency_budget_ms = latency_budget_ms
        self.fallback_threshold_ms = fallback_threshold_ms
        self.max_retries = max_retries
        self.fallback_cache = FallbackCache()
        self._watchdog: LatencyWatchdog | None = None

    async def execute(self, request: OptimizationRequest) -> PipelineTrace:
        """Execute the full pipeline for an optimization request.

        Returns a PipelineTrace with full latency breakdown and outcome.
        """
        # Initialize trace
        trace = PipelineTrace(request_id=request.request_id, outcome=PipelineOutcome.REJECTED)

        # Start L3 latency watchdog
        watchdog = LatencyWatchdog(
            budget_ms=self.latency_budget_ms,
            fallback_threshold_ms=self.fallback_threshold_ms,
        )
        watchdog._max_retries = self.max_retries
        self._watchdog = watchdog
        watchdog.start()

        # ── Step 2: L1 Pre-Solver Guardrails ──────────────────────────────
        l1_start = time.perf_counter()
        l1_eval = await evaluate_l1(request)
        trace.l1_latency_ms = (time.perf_counter() - l1_start) * 1000
        trace.guardrail_results.append(l1_eval)

        if not l1_eval.passed:
            trace.outcome = PipelineOutcome.REJECTED
            trace.total_latency_ms = watchdog.elapsed_ms
            return trace

        # ── Step 3-4: Invoke Solver ───────────────────────────────────────
        solver_response = await self._invoke_solver(request, watchdog, trace)

        if solver_response is None:
            # Watchdog triggered fallback
            trace.outcome = PipelineOutcome.FALLBACK
            trace.fallback_used = True
            trace.solver_response = self.fallback_cache.get_fallback(request)
            trace.total_latency_ms = watchdog.elapsed_ms
            return trace

        # ── Step 5-7: L2 Post-Solver + Retry Loop ─────────────────────────
        final_response = await self._post_solver_loop(request, solver_response, watchdog, trace)

        if final_response is None:
            # All retries exhausted or watchdog triggered
            if trace.fallback_used:
                trace.outcome = PipelineOutcome.FALLBACK
                trace.solver_response = self.fallback_cache.get_fallback(request)
            else:
                trace.outcome = PipelineOutcome.REJECTED
            trace.total_latency_ms = watchdog.elapsed_ms
            return trace

        # ── Success ───────────────────────────────────────────────────────
        trace.outcome = PipelineOutcome.APPROVED
        trace.solver_response = final_response
        trace.total_latency_ms = watchdog.elapsed_ms

        # Warm the fallback cache with this good response
        self.fallback_cache.warm(request.zone_id, final_response)

        return trace

    async def _invoke_solver(
        self,
        request: OptimizationRequest,
        watchdog: LatencyWatchdog,
        trace: PipelineTrace,
    ) -> Optional[SolverResponse]:
        """Invoke the solver with latency watchdog check."""
        # Check L3 before solver invocation
        budget_check = watchdog.check_budget()
        if budget_check.verdict == GuardrailVerdict.FAIL:
            trace.fallback_used = True
            return None

        solver_start = time.perf_counter()
        response = await self.simulator.solve(request)
        trace.solver_latency_ms = (time.perf_counter() - solver_start) * 1000

        # Check L3 after solver
        budget_check = watchdog.check_budget()
        if budget_check.verdict == GuardrailVerdict.FAIL:
            trace.fallback_used = True
            return None

        # Handle INFEASIBLE
        if response.status == SolverStatus.INFEASIBLE:
            return None

        return response

    async def _post_solver_loop(
        self,
        request: OptimizationRequest,
        response: SolverResponse,
        watchdog: LatencyWatchdog,
        trace: PipelineTrace,
    ) -> Optional[SolverResponse]:
        """Run L2 checks with retry logic on failure."""
        current_response = response

        while True:
            # ── L2 Evaluation (parallel) ──────────────────────────────────
            l2_start = time.perf_counter()
            l2_eval = await evaluate_l2(request, current_response)
            trace.l2_latency_ms = (time.perf_counter() - l2_start) * 1000
            trace.guardrail_results.append(l2_eval)

            if l2_eval.passed:
                return current_response

            # ── L2 Failed — Check retry budget ────────────────────────────
            if not watchdog.can_retry():
                return None

            # Check L3 latency before retry
            budget_check = watchdog.check_budget()
            if budget_check.verdict == GuardrailVerdict.FAIL:
                trace.fallback_used = True
                return None

            # ── Retry with tightened constraints ──────────────────────────
            watchdog.record_retry()
            trace.retries += 1

            # Tighten: reduce max route time by 10% per retry
            tightened_request = request.model_copy()
            tightened_request.max_route_time_minutes *= 0.9

            solver_start = time.perf_counter()
            current_response = await self.simulator.solve(tightened_request)
            trace.solver_latency_ms += (time.perf_counter() - solver_start) * 1000

            if current_response.status == SolverStatus.INFEASIBLE:
                return None

            # Check L3 after retry
            budget_check = watchdog.check_budget()
            if budget_check.verdict == GuardrailVerdict.FAIL:
                trace.fallback_used = True
                return None
