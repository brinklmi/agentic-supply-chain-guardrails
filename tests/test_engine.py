"""Tests for the pipeline engine."""

import pytest

from agentic_supply_chain_guardrails.engine import FallbackCache, PipelineEngine
from agentic_supply_chain_guardrails.models import (
    OptimizationRequest,
    PipelineOutcome,
    Task,
    Vehicle,
)
from agentic_supply_chain_guardrails.simulator import CuOptSimulator


def _make_valid_request(**overrides) -> OptimizationRequest:
    """Create a request that passes all L1 guardrails."""
    defaults = dict(
        request_id="engine_test",
        zone_id="zone_7",
        agent_id="agent_demo",
        fleet=[
            Vehicle(id=f"v_{i:02d}", driver_hours_remaining=6.0,
                    start_location=(0.0, 0.0), end_location=(0.0, 0.0))
            for i in range(4)
        ],
        tasks=[
            Task(id=f"t_{i:03d}", location=(float(i * 0.5), float(i * 0.3)))
            for i in range(8)
        ],
        max_route_time_minutes=45.0,
        cost_per_km=1.20,
        zone_budget_remaining=2400.0,
        demand_spike_factor=1.5,  # Within 3σ
        historical_demand_mean=40.0,
        historical_demand_std=15.0,
    )
    defaults.update(overrides)
    return OptimizationRequest(**defaults)


class TestPipelineEngineApproval:
    @pytest.mark.asyncio
    async def test_happy_path_approved(self):
        """Valid request + successful solver + all guardrails pass → APPROVED."""
        sim = CuOptSimulator(latency_ms=1.0, failure_probability=0.0, seed=42)
        engine = PipelineEngine(simulator=sim, latency_budget_ms=5000.0)

        req = _make_valid_request()
        trace = await engine.execute(req)

        assert trace.outcome == PipelineOutcome.APPROVED
        assert trace.total_latency_ms > 0
        assert trace.solver_response is not None
        assert trace.retries == 0
        assert trace.fallback_used is False


class TestPipelineEngineRejection:
    @pytest.mark.asyncio
    async def test_unauthorized_agent_rejected(self):
        """Unauthorized agent → L1 fails → REJECTED."""
        sim = CuOptSimulator(latency_ms=1.0, failure_probability=0.0, seed=42)
        engine = PipelineEngine(simulator=sim)

        req = _make_valid_request(agent_id="unauthorized_agent")
        trace = await engine.execute(req)

        assert trace.outcome == PipelineOutcome.REJECTED
        assert trace.solver_latency_ms == 0.0  # Solver never invoked

    @pytest.mark.asyncio
    async def test_empty_fleet_rejected(self):
        """Empty fleet → L1 completeness fails → REJECTED."""
        sim = CuOptSimulator(latency_ms=1.0, failure_probability=0.0, seed=42)
        engine = PipelineEngine(simulator=sim)

        req = _make_valid_request(fleet=[])
        trace = await engine.execute(req)

        assert trace.outcome == PipelineOutcome.REJECTED


class TestPipelineEngineFallback:
    @pytest.mark.asyncio
    async def test_solver_infeasible_no_retries(self):
        """Solver always returns INFEASIBLE → fallback or rejected."""
        sim = CuOptSimulator(latency_ms=1.0, failure_probability=1.0, seed=42)
        engine = PipelineEngine(simulator=sim, latency_budget_ms=5000.0)

        req = _make_valid_request()
        trace = await engine.execute(req)

        # Solver returns INFEASIBLE, pipeline can't proceed
        assert trace.outcome in (PipelineOutcome.FALLBACK, PipelineOutcome.REJECTED)


class TestPipelineEngineRetry:
    @pytest.mark.asyncio
    async def test_retry_on_l2_failure(self):
        """L2 failure triggers retry with tightened constraints."""
        # Use very tight SLA that will fail on first attempt
        sim = CuOptSimulator(latency_ms=1.0, failure_probability=0.0, seed=42)
        engine = PipelineEngine(
            simulator=sim,
            latency_budget_ms=5000.0,
            max_retries=2,
        )

        # Very tight max route time — likely to trigger L2 SLA failure
        req = _make_valid_request(max_route_time_minutes=5.0)
        trace = await engine.execute(req)

        # Should either retry or reject (depends on whether retry fixes it)
        assert trace.outcome in (PipelineOutcome.APPROVED, PipelineOutcome.REJECTED)


class TestFallbackCache:
    def test_get_fallback_returns_response(self):
        cache = FallbackCache()
        req = _make_valid_request()
        fallback = cache.get_fallback(req)

        assert fallback.request_id == req.request_id
        assert fallback.status.value == "FEASIBLE"

    def test_warm_and_retrieve(self):
        from agentic_supply_chain_guardrails.models import SolverResponse, SolverStatus

        cache = FallbackCache()
        resp = SolverResponse(
            request_id="cached",
            status=SolverStatus.OPTIMAL,
            total_distance_km=10.0,
        )
        cache.warm("zone_7", resp)

        req = _make_valid_request()
        fallback = cache.get_fallback(req)
        assert fallback.request_id == "cached"
        assert fallback.total_distance_km == 10.0
