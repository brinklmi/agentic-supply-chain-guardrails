"""Retail Scenario Generator.

Generates realistic optimization requests matching the Last-Mile Delivery
Rerouting During Demand Spike scenario from the scroll spec.
"""

from __future__ import annotations

import random
import uuid
from typing import Optional

from .models import OptimizationRequest, ScenarioConfig, Task, Vehicle


class ScenarioGenerator:
    """Generates parameterized optimization requests for the retail scenario.

    Parameters
    ----------
    config : ScenarioConfig
        Scenario parameters (zone, demand, vehicles, budget, etc.)
    seed : int | None
        Random seed for reproducibility.
    """

    def __init__(self, config: Optional[ScenarioConfig] = None, seed: Optional[int] = None):
        self.config = config or ScenarioConfig()
        self._rng = random.Random(seed)

    def generate_request(self, spike: bool = True) -> OptimizationRequest:
        """Generate a single optimization request.

        Parameters
        ----------
        spike : bool
            If True, generate a demand spike scenario (3x normal).
            If False, generate normal demand.
        """
        demand = self.config.spike_demand_per_hour if spike else self.config.normal_demand_per_hour
        spike_factor = self.config.spike_factor if spike else 1.0

        fleet = self._generate_fleet()
        tasks = self._generate_tasks(demand)

        return OptimizationRequest(
            request_id=str(uuid.uuid4())[:8],
            zone_id=self.config.zone_id,
            agent_id="agent_retail_zone7",
            fleet=fleet,
            tasks=tasks,
            max_route_time_minutes=self.config.max_delivery_time_minutes,
            cost_per_km=self.config.cost_per_km,
            zone_budget_remaining=self.config.zone_budget_remaining,
            demand_spike_factor=spike_factor,
            historical_demand_mean=float(self.config.normal_demand_per_hour),
            historical_demand_std=float(self.config.normal_demand_per_hour) * 0.375,
        )

    def _generate_fleet(self) -> list[Vehicle]:
        """Generate the vehicle fleet for the zone."""
        vehicles: list[Vehicle] = []
        for i in range(self.config.available_vehicles):
            hours_remaining = self._rng.uniform(*self.config.driver_hours_range)
            # Vehicles start from depot (center of zone)
            start = (
                self._rng.uniform(-0.5, 0.5),
                self._rng.uniform(-0.5, 0.5),
            )
            vehicles.append(
                Vehicle(
                    id=f"v_{i:02d}",
                    capacity_kg=1000.0,
                    capacity_volume_m3=10.0,
                    start_location=start,
                    end_location=start,  # Return to depot
                    time_window_start=0.0,
                    time_window_end=hours_remaining * 60.0,
                    driver_hours_remaining=hours_remaining,
                )
            )
        return vehicles

    def _generate_tasks(self, num_tasks: int) -> list[Task]:
        """Generate delivery tasks distributed within the zone radius."""
        tasks: list[Task] = []
        radius = self.config.zone_radius_km

        for i in range(num_tasks):
            # Random location within zone radius
            angle = self._rng.uniform(0, 6.283185)  # 2π
            dist = self._rng.uniform(0, radius) ** 0.5 * radius ** 0.5  # Uniform in circle
            x = dist * 0.5 * self._rng.uniform(0.3, 1.0)  # Scale down for realistic km
            y = dist * 0.5 * self._rng.uniform(0.3, 1.0)

            tasks.append(
                Task(
                    id=f"t_{i:03d}",
                    location=(round(x, 3), round(y, 3)),
                    demand_kg=self._rng.uniform(2.0, 25.0),
                    demand_volume_m3=self._rng.uniform(0.01, 0.3),
                    time_window_start=0.0,
                    time_window_end=self.config.max_delivery_time_minutes,
                    service_time_minutes=self._rng.uniform(2.0, 8.0),
                )
            )
        return tasks

    def generate_batch(self, n: int, spike_ratio: float = 0.7) -> list[OptimizationRequest]:
        """Generate a batch of requests with configurable spike ratio.

        Parameters
        ----------
        n : int
            Number of requests to generate.
        spike_ratio : float
            Fraction of requests that are demand spikes (0.0 to 1.0).
        """
        requests: list[OptimizationRequest] = []
        for _ in range(n):
            is_spike = self._rng.random() < spike_ratio
            requests.append(self.generate_request(spike=is_spike))
        return requests
