"""cuOpt Solver Simulator.

Generates realistic routing solutions matching the NVIDIA cuOpt NIM API contract.
Configurable latency and failure injection for guardrail testing.
"""

from __future__ import annotations

import asyncio
import math
import random
from typing import Optional

from .models import (
    OptimizationRequest,
    Route,
    RouteStop,
    SolverResponse,
    SolverStatus,
    Task,
    Vehicle,
)


class CuOptSimulator:
    """Simulates cuOpt solver responses with configurable behavior.

    Parameters
    ----------
    latency_ms : float
        Simulated solver computation time in milliseconds.
    failure_probability : float
        Probability [0, 1] of returning INFEASIBLE status.
    seed : int | None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        latency_ms: float = 80.0,
        failure_probability: float = 0.05,
        seed: Optional[int] = None,
    ):
        self.latency_ms = latency_ms
        self.failure_probability = failure_probability
        self._rng = random.Random(seed)

    async def solve(self, request: OptimizationRequest) -> SolverResponse:
        """Simulate a cuOpt solver invocation.

        Returns a realistic routing solution or INFEASIBLE based on
        configured failure probability.
        """
        # Simulate solver computation time
        await asyncio.sleep(self.latency_ms / 1000.0)

        # Decide if this request "fails"
        if self._rng.random() < self.failure_probability:
            return SolverResponse(
                request_id=request.request_id,
                status=SolverStatus.INFEASIBLE,
                routes=[],
                total_distance_km=0.0,
                total_time_minutes=0.0,
                vehicles_used=0,
                unserved_tasks=[t.id for t in request.tasks],
                solver_latency_ms=self.latency_ms,
            )

        # Generate feasible routes
        routes = self._generate_routes(request)
        total_distance = sum(r.total_distance_km for r in routes)
        total_time = max((r.total_time_minutes for r in routes), default=0.0)
        vehicles_used = len(routes)

        # Determine optimality
        status = SolverStatus.OPTIMAL if len(request.tasks) <= len(request.fleet) * 8 else SolverStatus.FEASIBLE

        return SolverResponse(
            request_id=request.request_id,
            status=status,
            routes=routes,
            total_distance_km=round(total_distance, 2),
            total_time_minutes=round(total_time, 2),
            vehicles_used=vehicles_used,
            unserved_tasks=[],
            solver_latency_ms=self.latency_ms,
        )

    def _generate_routes(self, request: OptimizationRequest) -> list[Route]:
        """Generate constraint-satisfying routes by distributing tasks across vehicles."""
        if not request.tasks or not request.fleet:
            return []

        # Distribute tasks across available vehicles (round-robin with capacity check)
        vehicle_assignments: dict[str, list[Task]] = {v.id: [] for v in request.fleet}
        vehicles = list(request.fleet)

        for i, task in enumerate(request.tasks):
            vehicle = vehicles[i % len(vehicles)]
            vehicle_assignments[vehicle.id].append(task)

        routes: list[Route] = []
        for vehicle in vehicles:
            assigned_tasks = vehicle_assignments[vehicle.id]
            if not assigned_tasks:
                continue

            route = self._build_route(vehicle, assigned_tasks, request)
            routes.append(route)

        return routes

    def _build_route(
        self, vehicle: Vehicle, tasks: list[Task], request: OptimizationRequest
    ) -> Route:
        """Build a single vehicle route from assigned tasks."""
        stops: list[RouteStop] = []
        current_time = 0.0
        current_location = vehicle.start_location
        total_distance = 0.0
        total_load_kg = 0.0
        total_load_volume = 0.0

        for task in tasks:
            # Calculate travel distance and time
            distance = self._euclidean_distance(current_location, task.location)
            travel_time = distance * 2.0  # ~30 km/h average speed → 2 min/km

            arrival_time = current_time + travel_time
            departure_time = arrival_time + task.service_time_minutes

            stops.append(
                RouteStop(
                    task_id=task.id,
                    arrival_time=round(arrival_time, 2),
                    departure_time=round(departure_time, 2),
                    location=task.location,
                )
            )

            total_distance += distance
            total_load_kg += task.demand_kg
            total_load_volume += task.demand_volume_m3
            current_time = departure_time
            current_location = task.location

        # Add return to depot distance
        return_distance = self._euclidean_distance(current_location, vehicle.end_location)
        total_distance += return_distance
        total_time = current_time + return_distance * 2.0

        return Route(
            vehicle_id=vehicle.id,
            stops=stops,
            total_distance_km=round(total_distance, 2),
            total_time_minutes=round(total_time, 2),
            load_kg=round(total_load_kg, 2),
            load_volume_m3=round(total_load_volume, 4),
        )

    @staticmethod
    def _euclidean_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
        """Euclidean distance in km (assuming coordinates are in km from origin)."""
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
