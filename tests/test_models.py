"""Tests for domain models."""

import pytest
from agentic_supply_chain_guardrails.models import (
    GuardrailCheckResult,
    GuardrailEvaluation,
    GuardrailLayer,
    GuardrailVerdict,
    OptimizationRequest,
    PipelineOutcome,
    PipelineTrace,
    Route,
    RouteStop,
    ScenarioConfig,
    SolverResponse,
    SolverStatus,
    Task,
    Vehicle,
)


class TestVehicle:
    def test_defaults(self):
        v = Vehicle(id="v_01")
        assert v.capacity_kg == 1000.0
        assert v.capacity_volume_m3 == 10.0
        assert v.driver_hours_remaining == 8.0

    def test_custom_values(self):
        v = Vehicle(id="v_02", capacity_kg=500.0, driver_hours_remaining=4.0)
        assert v.capacity_kg == 500.0
        assert v.driver_hours_remaining == 4.0


class TestTask:
    def test_defaults(self):
        t = Task(id="t_001", location=(1.0, 2.0))
        assert t.demand_kg == 10.0
        assert t.time_window_end == 45.0
        assert t.service_time_minutes == 5.0


class TestOptimizationRequest:
    def test_minimal_request(self):
        req = OptimizationRequest(
            request_id="test_01",
            zone_id="zone_7",
            agent_id="agent_demo",
            fleet=[Vehicle(id="v_01")],
            tasks=[Task(id="t_001", location=(1.0, 1.0))],
        )
        assert req.demand_spike_factor == 1.0
        assert req.zone_budget_remaining == 2400.0


class TestSolverResponse:
    def test_infeasible(self):
        resp = SolverResponse(
            request_id="test_01",
            status=SolverStatus.INFEASIBLE,
        )
        assert resp.routes == []
        assert resp.vehicles_used == 0


class TestGuardrailEvaluation:
    def test_passed_property(self):
        ev = GuardrailEvaluation(
            layer=GuardrailLayer.L1_PRE_SOLVER,
            overall_verdict=GuardrailVerdict.PASS,
        )
        assert ev.passed is True

    def test_failed_property(self):
        ev = GuardrailEvaluation(
            layer=GuardrailLayer.L1_PRE_SOLVER,
            overall_verdict=GuardrailVerdict.FAIL,
        )
        assert ev.passed is False


class TestPipelineTrace:
    def test_guardrail_percentage(self):
        trace = PipelineTrace(
            request_id="test_01",
            outcome=PipelineOutcome.APPROVED,
            total_latency_ms=200.0,
            l1_latency_ms=20.0,
            solver_latency_ms=100.0,
            l2_latency_ms=50.0,
            l3_overhead_ms=5.0,
        )
        # guardrail % = (20 + 50 + 5) / 200 * 100 = 37.5%
        assert trace.guardrail_percentage == 37.5

    def test_guardrail_percentage_zero_latency(self):
        trace = PipelineTrace(
            request_id="test_01",
            outcome=PipelineOutcome.REJECTED,
            total_latency_ms=0.0,
        )
        assert trace.guardrail_percentage == 0.0


class TestScenarioConfig:
    def test_defaults(self):
        cfg = ScenarioConfig()
        assert cfg.zone_id == "zone_7"
        assert cfg.spike_factor == 3.0
        assert cfg.available_vehicles == 12
        assert cfg.total_latency_budget_ms == 500.0
