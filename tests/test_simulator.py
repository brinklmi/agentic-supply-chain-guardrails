"""Tests for the cuOpt simulator."""

import pytest

from agentic_supply_chain_guardrails.models import (
    OptimizationRequest,
    SolverStatus,
    Task,
    Vehicle,
)
from agentic_supply_chain_guardrails.simulator import CuOptSimulator


def _make_request(num_vehicles: int = 3, num_tasks: int = 10) -> OptimizationRequest:
    fleet = [
        Vehicle(
            id=f"v_{i:02d}",
            start_location=(0.0, 0.0),
            end_location=(0.0, 0.0),
        )
        for i in range(num_vehicles)
    ]
    tasks = [
        Task(id=f"t_{i:03d}", location=(float(i % 5), float(i // 5)))
        for i in range(num_tasks)
    ]
    return OptimizationRequest(
        request_id="sim_test",
        zone_id="zone_7",
        agent_id="agent_demo",
        fleet=fleet,
        tasks=tasks,
    )


class TestCuOptSimulator:
    @pytest.mark.asyncio
    async def test_successful_solve(self):
        sim = CuOptSimulator(latency_ms=1.0, failure_probability=0.0, seed=42)
        req = _make_request()
        resp = await sim.solve(req)

        assert resp.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert resp.request_id == "sim_test"
        assert len(resp.routes) > 0
        assert resp.vehicles_used > 0
        assert resp.total_distance_km > 0

    @pytest.mark.asyncio
    async def test_guaranteed_failure(self):
        sim = CuOptSimulator(latency_ms=1.0, failure_probability=1.0, seed=42)
        req = _make_request()
        resp = await sim.solve(req)

        assert resp.status == SolverStatus.INFEASIBLE
        assert len(resp.routes) == 0
        assert len(resp.unserved_tasks) == 10

    @pytest.mark.asyncio
    async def test_routes_cover_all_tasks(self):
        sim = CuOptSimulator(latency_ms=1.0, failure_probability=0.0, seed=42)
        req = _make_request(num_vehicles=3, num_tasks=9)
        resp = await sim.solve(req)

        # All tasks should be served
        all_task_ids = set()
        for route in resp.routes:
            for stop in route.stops:
                all_task_ids.add(stop.task_id)
        assert len(all_task_ids) == 9

    @pytest.mark.asyncio
    async def test_empty_fleet_returns_no_routes(self):
        sim = CuOptSimulator(latency_ms=1.0, failure_probability=0.0, seed=42)
        req = _make_request(num_vehicles=0, num_tasks=5)
        resp = await sim.solve(req)
        assert len(resp.routes) == 0

    @pytest.mark.asyncio
    async def test_empty_tasks_returns_no_routes(self):
        sim = CuOptSimulator(latency_ms=1.0, failure_probability=0.0, seed=42)
        req = _make_request(num_vehicles=3, num_tasks=0)
        resp = await sim.solve(req)
        assert len(resp.routes) == 0

    @pytest.mark.asyncio
    async def test_deterministic_with_seed(self):
        req = _make_request()
        sim1 = CuOptSimulator(latency_ms=1.0, failure_probability=0.3, seed=123)
        sim2 = CuOptSimulator(latency_ms=1.0, failure_probability=0.3, seed=123)

        resp1 = await sim1.solve(req)
        resp2 = await sim2.solve(req)

        assert resp1.status == resp2.status
        assert resp1.total_distance_km == resp2.total_distance_km
