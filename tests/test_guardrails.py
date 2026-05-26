"""Tests for the three-layer guardrail engine."""

import pytest
import asyncio

from agentic_supply_chain_guardrails.models import (
    GuardrailLayer,
    GuardrailVerdict,
    OptimizationRequest,
    Route,
    RouteStop,
    SolverResponse,
    SolverStatus,
    Task,
    Vehicle,
)
from agentic_supply_chain_guardrails.guardrails import (
    LatencyWatchdog,
    check_authority,
    check_budget,
    check_completeness,
    check_cost_ceiling,
    check_driver_hours,
    check_geographic_sanity,
    check_plausibility,
    check_sla_compliance,
    check_vehicle_capacity,
    evaluate_l1,
    evaluate_l2,
)


def _make_request(**overrides) -> OptimizationRequest:
    """Helper to create a valid request with optional overrides."""
    defaults = dict(
        request_id="test_01",
        zone_id="zone_7",
        agent_id="agent_demo",
        fleet=[Vehicle(id="v_01", driver_hours_remaining=6.0)],
        tasks=[Task(id="t_001", location=(1.0, 1.0))],
        max_route_time_minutes=45.0,
        cost_per_km=1.20,
        zone_budget_remaining=2400.0,
        demand_spike_factor=3.0,
        historical_demand_mean=40.0,
        historical_demand_std=15.0,
    )
    defaults.update(overrides)
    return OptimizationRequest(**defaults)


def _make_response(request: OptimizationRequest, **overrides) -> SolverResponse:
    """Helper to create a valid solver response."""
    defaults = dict(
        request_id=request.request_id,
        status=SolverStatus.OPTIMAL,
        routes=[
            Route(
                vehicle_id="v_01",
                stops=[
                    RouteStop(task_id="t_001", arrival_time=5.0, departure_time=10.0, location=(1.0, 1.0))
                ],
                total_distance_km=5.0,
                total_time_minutes=20.0,
                load_kg=10.0,
                load_volume_m3=0.1,
            )
        ],
        total_distance_km=5.0,
        total_time_minutes=20.0,
        vehicles_used=1,
        unserved_tasks=[],
        solver_latency_ms=80.0,
    )
    defaults.update(overrides)
    return SolverResponse(**defaults)


# ─── L1 Tests ─────────────────────────────────────────────────────────────────


class TestL1Authority:
    @pytest.mark.asyncio
    async def test_authorized_agent_passes(self):
        req = _make_request(agent_id="agent_demo")
        result = await check_authority(req)
        assert result.verdict == GuardrailVerdict.PASS

    @pytest.mark.asyncio
    async def test_unauthorized_agent_fails(self):
        req = _make_request(agent_id="rogue_agent")
        result = await check_authority(req)
        assert result.verdict == GuardrailVerdict.FAIL
        assert "rogue_agent" in result.message


class TestL1Budget:
    @pytest.mark.asyncio
    async def test_sufficient_budget_passes(self):
        req = _make_request(zone_budget_remaining=2400.0)
        result = await check_budget(req)
        assert result.verdict == GuardrailVerdict.PASS

    @pytest.mark.asyncio
    async def test_insufficient_budget_fails(self):
        req = _make_request(zone_budget_remaining=0.01)
        result = await check_budget(req)
        assert result.verdict == GuardrailVerdict.FAIL


class TestL1Plausibility:
    @pytest.mark.asyncio
    async def test_normal_spike_passes(self):
        # 3x spike: 120 demand, 3σ bound = 40 + 3*15 = 85. 120 > 85 → FAIL
        req = _make_request(demand_spike_factor=3.0, historical_demand_mean=40.0, historical_demand_std=15.0)
        result = await check_plausibility(req)
        # 3x40=120 > 40+45=85 → should fail
        assert result.verdict == GuardrailVerdict.FAIL

    @pytest.mark.asyncio
    async def test_moderate_spike_passes(self):
        # 2x spike: 80 demand, 3σ bound = 40 + 45 = 85. 80 < 85 → PASS
        req = _make_request(demand_spike_factor=2.0, historical_demand_mean=40.0, historical_demand_std=15.0)
        result = await check_plausibility(req)
        assert result.verdict == GuardrailVerdict.PASS


class TestL1Completeness:
    @pytest.mark.asyncio
    async def test_complete_request_passes(self):
        req = _make_request()
        result = await check_completeness(req)
        assert result.verdict == GuardrailVerdict.PASS

    @pytest.mark.asyncio
    async def test_empty_fleet_fails(self):
        req = _make_request(fleet=[])
        result = await check_completeness(req)
        assert result.verdict == GuardrailVerdict.FAIL
        assert "fleet is empty" in result.message

    @pytest.mark.asyncio
    async def test_empty_tasks_fails(self):
        req = _make_request(tasks=[])
        result = await check_completeness(req)
        assert result.verdict == GuardrailVerdict.FAIL


class TestL1Evaluation:
    @pytest.mark.asyncio
    async def test_all_pass(self):
        req = _make_request(
            agent_id="agent_demo",
            demand_spike_factor=1.5,  # Within 3σ
        )
        eval_result = await evaluate_l1(req)
        assert eval_result.passed is True
        assert eval_result.layer == GuardrailLayer.L1_PRE_SOLVER

    @pytest.mark.asyncio
    async def test_any_failure_fails_overall(self):
        req = _make_request(agent_id="unauthorized")
        eval_result = await evaluate_l1(req)
        assert eval_result.passed is False


# ─── L2 Tests ─────────────────────────────────────────────────────────────────


class TestL2SLA:
    @pytest.mark.asyncio
    async def test_within_sla_passes(self):
        req = _make_request(max_route_time_minutes=45.0)
        resp = _make_response(req)  # 20 min route
        result = await check_sla_compliance(req, resp)
        assert result.verdict == GuardrailVerdict.PASS

    @pytest.mark.asyncio
    async def test_exceeds_sla_fails(self):
        req = _make_request(max_route_time_minutes=15.0)
        resp = _make_response(req)  # 20 min route > 15 min limit
        result = await check_sla_compliance(req, resp)
        assert result.verdict == GuardrailVerdict.FAIL


class TestL2DriverHours:
    @pytest.mark.asyncio
    async def test_within_hours_passes(self):
        req = _make_request(
            fleet=[Vehicle(id="v_01", driver_hours_remaining=6.0)]
        )
        resp = _make_response(req)  # 20 min = 0.33h < 6h
        result = await check_driver_hours(req, resp)
        assert result.verdict == GuardrailVerdict.PASS

    @pytest.mark.asyncio
    async def test_exceeds_hours_fails(self):
        req = _make_request(
            fleet=[Vehicle(id="v_01", driver_hours_remaining=0.1)]  # Only 6 min remaining
        )
        # Route is 20 min but driver only has 6 min
        resp = _make_response(req)
        result = await check_driver_hours(req, resp)
        assert result.verdict == GuardrailVerdict.FAIL


class TestL2CostCeiling:
    @pytest.mark.asyncio
    async def test_within_budget_passes(self):
        req = _make_request(zone_budget_remaining=2400.0)
        resp = _make_response(req)  # 5km * $1.20 = $6
        result = await check_cost_ceiling(req, resp)
        assert result.verdict == GuardrailVerdict.PASS

    @pytest.mark.asyncio
    async def test_exceeds_budget_fails(self):
        req = _make_request(zone_budget_remaining=1.0)
        resp = _make_response(req)  # 5km * $1.20 = $6 > $1
        result = await check_cost_ceiling(req, resp)
        assert result.verdict == GuardrailVerdict.FAIL


class TestL2VehicleCapacity:
    @pytest.mark.asyncio
    async def test_within_capacity_passes(self):
        req = _make_request()
        resp = _make_response(req)  # 10kg < 1000kg
        result = await check_vehicle_capacity(req, resp)
        assert result.verdict == GuardrailVerdict.PASS

    @pytest.mark.asyncio
    async def test_overweight_fails(self):
        req = _make_request(
            fleet=[Vehicle(id="v_01", capacity_kg=5.0)]  # Only 5kg capacity
        )
        resp = _make_response(req)  # 10kg load > 5kg capacity
        result = await check_vehicle_capacity(req, resp)
        assert result.verdict == GuardrailVerdict.FAIL


class TestL2Evaluation:
    @pytest.mark.asyncio
    async def test_all_pass(self):
        req = _make_request()
        resp = _make_response(req)
        eval_result = await evaluate_l2(req, resp)
        assert eval_result.passed is True
        assert eval_result.layer == GuardrailLayer.L2_POST_SOLVER


# ─── L3 Tests ─────────────────────────────────────────────────────────────────


class TestLatencyWatchdog:
    def test_initial_state(self):
        wd = LatencyWatchdog(budget_ms=500.0, fallback_threshold_ms=400.0)
        assert wd.elapsed_ms == 0.0

    def test_check_budget_before_threshold(self):
        wd = LatencyWatchdog(budget_ms=500.0, fallback_threshold_ms=400.0)
        wd.start()
        result = wd.check_budget()
        assert result.verdict == GuardrailVerdict.PASS

    def test_retry_budget(self):
        wd = LatencyWatchdog()
        wd._max_retries = 2
        assert wd.can_retry() is True
        wd.record_retry()
        assert wd.can_retry() is True
        wd.record_retry()
        assert wd.can_retry() is False

    def test_check_retry_budget_exhausted(self):
        wd = LatencyWatchdog()
        wd._max_retries = 1
        wd.record_retry()
        result = wd.check_retry_budget()
        assert result.verdict == GuardrailVerdict.FAIL
