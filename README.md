# Agentic Supply Chain Guardrails

**Low-latency guardrail architecture for agentic supply chain optimization using NeMo Guardrails + cuOpt.**

## The Problem

When an LLM agent dynamically invokes GPU-accelerated solvers (cuOpt) for supply chain optimization, the solver returns in <100ms. If guardrail evaluation adds >200ms per check, the safety layer becomes the bottleneck — doubling or tripling end-to-end latency. This is unacceptable for real-time logistics where rerouting decisions must complete in <500ms total.

## Architecture

Three-layer guardrail architecture solving the agent-solver boundary latency problem:

```
┌─────────────────────────────────────────────────────────────┐
│                    Pipeline (< 500ms total)                   │
├──────────────┬──────────────┬──────────────┬────────────────┤
│  L1 Pre-     │   cuOpt      │  L2 Post-    │  L3 Meta       │
│  Solver      │   Solver     │  Solver      │  (watchdog)    │
│  < 50ms      │   < 200ms    │  < 100ms     │  < 10ms        │
│              │              │  (parallel)  │                │
│  • Authority │  • VRP       │  • SLA       │  • Latency     │
│  • Budget    │  • Routing   │  • Hours     │  • Retries     │
│  • Plausib.  │  • Schedule  │  • Cost      │  • Cascading   │
│  • Complete  │              │  • Capacity  │  • Rate limit  │
│              │              │  • Geography │                │
└──────────────┴──────────────┴──────────────┴────────────────┘
```

### Key Design Decisions

- **No LLM in hot path**: Pre/post solver guardrails use pure rule evaluation
- **Parallel post-solver checks**: `asyncio.gather` — total time = max(checks), not sum
- **Cached policies**: Authority and budget lookups in-memory with TTL
- **Pre-computed fallbacks**: Always-warm cache for instant return on timeout

## Installation

```bash
pip install -e '.[dev]'
```

## Usage

### Run Benchmark

```bash
guardrail-bench --requests 100 --seed 42
```

Options:
- `-n, --requests`: Number of pipeline executions (default: 100)
- `--seed`: Random seed for reproducibility (default: 42)
- `--solver-latency`: Simulated solver latency in ms (default: 80)
- `--failure-prob`: Solver failure probability 0-1 (default: 0.05)
- `--json-output`: Path to write JSON report
- `--latency-budget`: Total pipeline budget in ms (default: 500)
- `--vehicles`: Number of available vehicles (default: 12)
- `--spike-demand`: Spike demand per hour (default: 120)

### Run API Server

```bash
uvicorn agentic_supply_chain_guardrails.api:app --reload
```

Endpoints:
- `POST /optimize` — Full pipeline with custom request
- `POST /optimize/demo?spike=true` — Auto-generated demo scenario
- `GET /health` — Health check

### Run Tests

```bash
pytest tests/ -q
```

## Scenario: Last-Mile Delivery Rerouting

Zone 7 (downtown, 5km radius) experiences a 3x demand spike due to a flash sale:
- Normal: 40 deliveries/hour → Spike: 120 deliveries/hour
- 12 available vehicles, 45-min max delivery window
- Zone budget: $2,400 at $1.20/km
- Driver hours: 2-6 hours remaining per driver

The agent must reroute vehicles while respecting all constraints within 500ms.

## Project Structure

```
agentic_supply_chain_guardrails/
├── __init__.py          # Package init
├── models.py            # Domain models (Pydantic)
├── simulator.py         # cuOpt solver simulator
├── guardrails.py        # Three-layer guardrail engine
├── engine.py            # Pipeline orchestrator
├── scenario.py          # Retail scenario generator
├── benchmark.py         # Benchmark harness + reporting
├── api.py               # FastAPI application
└── cli.py               # CLI entry point
tests/
├── test_models.py       # Model unit tests
├── test_simulator.py    # Simulator tests
├── test_guardrails.py   # Guardrail logic tests
└── test_engine.py       # Integration tests
```

## References

- [NVIDIA cuOpt Open-Source (March 2025)](https://blogs.nvidia.com/blog/cuopt-open-source/)
- [NVIDIA NeMo Guardrails NIMs for Agentic AI (May 2025)](https://www.cio.com/article/3803583/)
- [NVIDIA cuOpt Agent Skills for Supply Chain](https://developer.nvidia.com/blog/optimize-supply-chain-decision-systems-using-nvidia-cuopt-agent-skills)
- [NVIDIA Retail Agentic Commerce Blueprint](https://build.nvidia.com/nvidia/retail-agentic-commerce)
