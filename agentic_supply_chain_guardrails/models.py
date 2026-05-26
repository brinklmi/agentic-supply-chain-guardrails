"""Domain models for the agentic supply chain guardrail pipeline.

Covers: optimization requests, solver responses, guardrail verdicts,
pipeline traces, and the retail scenario parameters.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ─── Enums ────────────────────────────────────────────────────────────────────


class SolverStatus(str, Enum):
    OPTIMAL = "OPTIMAL"
    FEASIBLE = "FEASIBLE"
    INFEASIBLE = "INFEASIBLE"


class GuardrailVerdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    SKIP = "SKIP"


class GuardrailLayer(str, Enum):
    L1_PRE_SOLVER = "L1_PRE_SOLVER"
    L2_POST_SOLVER = "L2_POST_SOLVER"
    L3_META = "L3_META"


class PipelineOutcome(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    FALLBACK = "FALLBACK"
    ESCALATED = "ESCALATED"


# ─── cuOpt Request / Response Models ─────────────────────────────────────────


class Vehicle(BaseModel):
    id: str
    capacity_kg: float = 1000.0
    capacity_volume_m3: float = 10.0
    start_location: tuple[float, float] = (0.0, 0.0)
    end_location: tuple[float, float] = (0.0, 0.0)
    time_window_start: float = 0.0  # minutes from epoch
    time_window_end: float = 480.0  # 8-hour shift default
    driver_hours_remaining: float = 8.0


class Task(BaseModel):
    id: str
    location: tuple[float, float]
    demand_kg: float = 10.0
    demand_volume_m3: float = 0.1
    time_window_start: float = 0.0
    time_window_end: float = 45.0  # max delivery window in minutes
    service_time_minutes: float = 5.0


class OptimizationRequest(BaseModel):
    """Request to the cuOpt solver."""

    request_id: str
    zone_id: str
    agent_id: str
    fleet: list[Vehicle]
    tasks: list[Task]
    max_route_time_minutes: float = 45.0
    cost_per_km: float = 1.20
    zone_budget_remaining: float = 2400.0
    demand_spike_factor: float = 1.0
    historical_demand_mean: float = 40.0
    historical_demand_std: float = 15.0
    timestamp: float = Field(default_factory=time.time)


class RouteStop(BaseModel):
    task_id: str
    arrival_time: float  # minutes
    departure_time: float
    location: tuple[float, float]


class Route(BaseModel):
    vehicle_id: str
    stops: list[RouteStop]
    total_distance_km: float
    total_time_minutes: float
    load_kg: float
    load_volume_m3: float


class SolverResponse(BaseModel):
    """Response from the cuOpt solver (or simulator)."""

    request_id: str
    status: SolverStatus
    routes: list[Route] = Field(default_factory=list)
    total_distance_km: float = 0.0
    total_time_minutes: float = 0.0
    vehicles_used: int = 0
    unserved_tasks: list[str] = Field(default_factory=list)
    solver_latency_ms: float = 0.0


# ─── Guardrail Models ─────────────────────────────────────────────────────────


class GuardrailCheckResult(BaseModel):
    """Result of a single guardrail check."""

    check_name: str
    layer: GuardrailLayer
    verdict: GuardrailVerdict
    latency_ms: float = 0.0
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class GuardrailEvaluation(BaseModel):
    """Aggregated result of all guardrail checks for a layer."""

    layer: GuardrailLayer
    overall_verdict: GuardrailVerdict
    checks: list[GuardrailCheckResult] = Field(default_factory=list)
    total_latency_ms: float = 0.0

    @property
    def passed(self) -> bool:
        return self.overall_verdict == GuardrailVerdict.PASS


# ─── Pipeline Trace ───────────────────────────────────────────────────────────


class PipelineTrace(BaseModel):
    """Full trace of a pipeline execution for benchmarking."""

    request_id: str
    outcome: PipelineOutcome
    total_latency_ms: float = 0.0
    l1_latency_ms: float = 0.0
    solver_latency_ms: float = 0.0
    l2_latency_ms: float = 0.0
    l3_overhead_ms: float = 0.0
    network_overhead_ms: float = 0.0
    retries: int = 0
    fallback_used: bool = False
    escalated: bool = False
    guardrail_results: list[GuardrailEvaluation] = Field(default_factory=list)
    solver_response: SolverResponse | None = None

    @property
    def guardrail_percentage(self) -> float:
        """Percentage of total latency spent in guardrails."""
        if self.total_latency_ms == 0:
            return 0.0
        guardrail_time = self.l1_latency_ms + self.l2_latency_ms + self.l3_overhead_ms
        return (guardrail_time / self.total_latency_ms) * 100


# ─── Scenario Configuration ──────────────────────────────────────────────────


class ScenarioConfig(BaseModel):
    """Configuration for the retail demand spike scenario."""

    zone_id: str = "zone_7"
    zone_radius_km: float = 5.0
    normal_demand_per_hour: int = 40
    spike_demand_per_hour: int = 120
    spike_factor: float = 3.0
    available_vehicles: int = 12
    max_delivery_time_minutes: float = 45.0
    driver_hours_range: tuple[float, float] = (2.0, 6.0)
    zone_budget_remaining: float = 2400.0
    cost_per_km: float = 1.20
    solver_latency_ms: float = 80.0
    solver_failure_probability: float = 0.05
    max_retries: int = 2
    total_latency_budget_ms: float = 500.0
    fallback_threshold_ms: float = 400.0
