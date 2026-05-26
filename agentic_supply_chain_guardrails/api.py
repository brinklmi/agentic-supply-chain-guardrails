"""FastAPI application for the guardrail pipeline.

Exposes the pipeline as an HTTP endpoint for integration testing
and demo purposes.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .engine import PipelineEngine
from .models import OptimizationRequest, PipelineOutcome, PipelineTrace, ScenarioConfig
from .scenario import ScenarioGenerator
from .simulator import CuOptSimulator

app = FastAPI(
    title="Agentic Supply Chain Guardrails",
    description="Low-latency guardrail architecture for agentic supply chain optimization",
    version="0.1.0",
)

# Default engine instance
_config = ScenarioConfig()
_simulator = CuOptSimulator(
    latency_ms=_config.solver_latency_ms,
    failure_probability=_config.solver_failure_probability,
)
_engine = PipelineEngine(
    simulator=_simulator,
    latency_budget_ms=_config.total_latency_budget_ms,
    fallback_threshold_ms=_config.fallback_threshold_ms,
    max_retries=_config.max_retries,
)
_generator = ScenarioGenerator(config=_config)


class PipelineResponse(BaseModel):
    """API response wrapping the pipeline trace."""

    outcome: PipelineOutcome
    total_latency_ms: float
    guardrail_percentage: float
    retries: int
    fallback_used: bool


@app.post("/optimize", response_model=PipelineResponse)
async def optimize(request: OptimizationRequest) -> PipelineResponse:
    """Execute the full guardrail pipeline for an optimization request."""
    trace = await _engine.execute(request)
    return PipelineResponse(
        outcome=trace.outcome,
        total_latency_ms=round(trace.total_latency_ms, 2),
        guardrail_percentage=round(trace.guardrail_percentage, 1),
        retries=trace.retries,
        fallback_used=trace.fallback_used,
    )


@app.post("/optimize/demo", response_model=PipelineResponse)
async def optimize_demo(spike: bool = True) -> PipelineResponse:
    """Run the demo scenario (generates a request automatically)."""
    request = _generator.generate_request(spike=spike)
    trace = await _engine.execute(request)
    return PipelineResponse(
        outcome=trace.outcome,
        total_latency_ms=round(trace.total_latency_ms, 2),
        guardrail_percentage=round(trace.guardrail_percentage, 1),
        retries=trace.retries,
        fallback_used=trace.fallback_used,
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "version": "0.1.0"}
