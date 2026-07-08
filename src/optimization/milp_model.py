"""
Baseline MILP model for ISCROS Sprint 4 (US10/US11).

US10 — Build Baseline MILP Model
    US10_T1: Define Variables
    US10_T2: Define Objective
    US10_T3: Build Model
    US10_T4: Run Optimization

US11 — Define Constraints
    US11_T1: Capacity Constraints
    US11_T2: Demand Constraints
    US11_T3: Validate Feasibility
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

try:
    import pulp
except ImportError as exc:
    raise ImportError(
        "PuLP is required for the MILP model. Install it with: pip install pulp"
    ) from exc


@dataclass
class ModelData:
    orders: pd.DataFrame
    freight_rates: pd.DataFrame
    wh_capacities: pd.DataFrame
    wh_costs: pd.DataFrame
    products_per_plant: pd.DataFrame
    plant_ports: pd.DataFrame


class BaselineMILPModel:
    """Cost-only baseline MILP model for Brunel logistics optimization."""

    def __init__(
        self,
        data_dir: str | Path = "data/processed",
        sample_limit: Optional[int] = None,
        solver_time_limit: int = 300,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.sample_limit = sample_limit
        self.solver_time_limit = solver_time_limit
        self.data: Optional[ModelData] = None
        self.candidates: Optional[pd.DataFrame] = None
        self.model: Optional[pulp.LpProblem] = None
        self.x: Dict[Tuple[int, int], pulp.LpVariable] = {}
        self.solution: Optional[pd.DataFrame] = None

    # ============================================================
    # DATA PREPARATION SUPPORT
    # ============================================================

    @staticmethod
    def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = (
            df.columns.str.strip()
            .str.lower()
            .str.replace(" ", "_", regex=False)
            .str.replace("/", "_", regex=False)
        )
        return df

    def load_data(self) -> ModelData:
        """Load cleaned Brunel logistics files."""
        files = {
            "orders": "cleaned_brunel_OrderList.csv",
            "freight_rates": "cleaned_brunel_FreightRates.csv",
            "wh_capacities": "cleaned_brunel_WhCapacities.csv",
            "wh_costs": "cleaned_brunel_WhCosts.csv",
            "products_per_plant": "cleaned_brunel_ProductsPerPlant.csv",
            "plant_ports": "cleaned_brunel_PlantPorts.csv",
        }

        loaded = {}

        for key, filename in files.items():
            path = self.data_dir / filename

            if not path.exists():
                raise FileNotFoundError(f"Missing required file: {path}")

            loaded[key] = self._standardize_columns(pd.read_csv(path))

        orders = loaded["orders"].reset_index(drop=True).reset_index(names="order_idx")

        if self.sample_limit is not None:
            orders = orders.head(self.sample_limit).copy()

        self.data = ModelData(
            orders=orders,
            freight_rates=loaded["freight_rates"],
            wh_capacities=loaded["wh_capacities"],
            wh_costs=loaded["wh_costs"],
            products_per_plant=loaded["products_per_plant"],
            plant_ports=loaded["plant_ports"],
        )

        return self.data
    

    # ============================================================
    # BUILD MODEL INPUTS / CANDIDATE ROUTES
    # ============================================================

    def build_candidate_routes(self) -> pd.DataFrame:
        """
        Generate feasible candidate logistics routes.

        Candidate routes are created only when:
        - the product can be handled by the candidate plant;
        - the plant is linked to an origin port;
        - a valid freight lane exists;
        - the destination port, service level, and weight band match.
        """
        if self.data is None:
            self.load_data()

        assert self.data is not None

        orders = self.data.orders.copy()

        products = self.data.products_per_plant.rename(
            columns={
                "plant_code": "candidate_plant",
                "product_id": "product_id",
            }
        )

        plant_ports = self.data.plant_ports.rename(
            columns={
                "plant_code": "candidate_plant",
                "port": "candidate_origin_port",
            }
        )

        wh_costs = self.data.wh_costs.rename(
            columns={
                "wh": "candidate_plant",
                "cost_unit": "warehouse_cost_per_unit",
            }
        )

        freight = self.data.freight_rates.rename(
            columns={
                "orig_port_cd": "candidate_origin_port",
                "dest_port_cd": "destination_port",
                "svc_cd": "service_level",
                "minimum_cost": "minimum_cost",
                "tpt_day_cnt": "transit_days",
                "carrier": "carrier",
                "mode_dsc": "mode_dsc",
                "carrier_type": "carrier_type",
            }
        )

        # Explicitly select required columns from freight to ensure they're preserved
        freight_cols = [
            "candidate_origin_port",
            "destination_port",
            "service_level",
            "minm_wgh_qty",
            "max_wgh_qty",
            "minimum_cost",
            "rate",
            "transit_days",
            "carrier",
            "mode_dsc",
            "carrier_type",
        ]
        
        missing_cols = [col for col in freight_cols if col not in freight.columns]
        if missing_cols:
            raise ValueError(
                f"Freight rates data is missing required columns: {missing_cols}. "
                f"Available columns: {list(freight.columns)}"
            )
        
        freight = freight[freight_cols].copy()

        # ============================================================
        # FILTER UNSUPPORTED SERVICE LEVELS
        # ============================================================

        supported_service_levels = set(
            freight["service_level"].dropna().unique()
    )

        orders = orders[
            orders["service_level"].isin(supported_service_levels)
        ].copy()

        if orders.empty:
            raise ValueError(
                "No orders have service levels supported by the freight-rate table."
            )

        required_order_cols = [
            "order_idx",
            "order_id",
            "product_id",
            "destination_port",
            "service_level",
            "weight",
            "unit_quantity",
        ]
        

        missing = [col for col in required_order_cols if col not in orders.columns]

        if missing:
            raise ValueError(f"Order data is missing required columns: {missing}")

        candidates = orders.merge(products, on="product_id", how="inner")
        candidates = candidates.merge(plant_ports, on="candidate_plant", how="inner")
        candidates = candidates.merge(wh_costs, on="candidate_plant", how="left")

        candidates = candidates.merge(
            freight,
            on=[
                "candidate_origin_port",
                "destination_port",
                "service_level",
            ],
            how="inner",
        )

        candidates = candidates[
            (candidates["weight"] >= candidates["minm_wgh_qty"])
            & (candidates["weight"] <= candidates["max_wgh_qty"])
        ].copy()

        if candidates.empty:
            raise ValueError(
                "No feasible candidate routes were generated. Check product, port, "
                "service-level, destination-port, and weight-band matching rules."
            )

        candidates = candidates.reset_index(drop=True).reset_index(names="candidate_idx")

        candidates["warehouse_cost"] = (
            candidates["unit_quantity"]
            * candidates["warehouse_cost_per_unit"].fillna(0)
        )

        candidates["freight_cost"] = candidates.apply(
            lambda row: max(
                float(row["minimum_cost"]),
                float(row["rate"]) * float(row["weight"]),
            ),
            axis=1,
        )

        candidates["total_cost"] = (
            candidates["warehouse_cost"] + candidates["freight_cost"]
        )

        self.candidates = candidates

        return candidates
    
    # ============================================================
    # US10_T1: DEFINE VARIABLES
    # ============================================================

    def define_variables(self, model: pulp.LpProblem) -> None:
        """
        Define binary assignment variables.

        x[o, k] = 1 if order o is assigned to candidate logistics option k.
        x[o, k] = 0 otherwise.
        """
        assert self.candidates is not None

        self.x = {
            (int(row.order_idx), int(row.candidate_idx)): pulp.LpVariable(
                f"x_order_{int(row.order_idx)}_candidate_{int(row.candidate_idx)}",
                lowBound=0,
                upBound=1,
                cat="Binary",
            )
            for row in self.candidates.itertuples(index=False)
        }

    # ============================================================
    # US10_T2: DEFINE OBJECTIVE
    # ============================================================

    def define_objective(self, model: pulp.LpProblem) -> None:
        """
        Define the baseline cost-minimization objective.

        Minimize:
            Total Logistics Cost = Warehouse Handling Cost + Freight Cost
        """
        assert self.candidates is not None

        model += pulp.lpSum(
            float(row.total_cost)
            * self.x[(int(row.order_idx), int(row.candidate_idx))]
            for row in self.candidates.itertuples(index=False)
        ), "Minimize_Total_Logistics_Cost"

    # ============================================================
    # US11_T2: DEMAND CONSTRAINTS
    # ============================================================

    def add_demand_constraints(self, model: pulp.LpProblem) -> None:
        """
        Ensure each order is assigned exactly once.

        This represents the demand fulfillment requirement.
        """
        assert self.candidates is not None

        for order_idx, group in self.candidates.groupby("order_idx"):
            model += (
                pulp.lpSum(
                    self.x[(int(order_idx), int(candidate_idx))]
                    for candidate_idx in group["candidate_idx"]
                )
                == 1,
                f"Assign_Order_{int(order_idx)}_Once",
            )

    # ============================================================
    # US11_T1: VEHICLE CAPACITY CONSTRAINTS
    # ============================================================

    def add_capacity_constraints(self, model: pulp.LpProblem) -> None:
        """
        Add shipment-level vehicle capacity constraints.

        Constraint:
            If a candidate route is selected, the shipment weight must not exceed
            the maximum vehicle/freight weight capacity for that route.

        Note:
            max_wgh_qty is interpreted as the maximum allowed shipment weight
            for the selected freight option, not as total fleet capacity.
        """
        assert self.candidates is not None

        for row in self.candidates.itertuples(index=False):
            model += (
                float(row.weight)
                * self.x[(int(row.order_idx), int(row.candidate_idx))]
                <= float(row.max_wgh_qty),
                f"VehicleCapacity_Order_{int(row.order_idx)}_Candidate_{int(row.candidate_idx)}",
            )

    # ============================================================
    # US10_T3: BUILD MODEL
    # ============================================================

    def build_model(self) -> pulp.LpProblem:
        """
        Build the complete baseline MILP model.

        This combines:
        - decision variables;
        - objective function;
        - demand constraints;
        - capacity constraints.
        """
        if self.candidates is None:
            self.build_candidate_routes()

        assert self.candidates is not None

        model = pulp.LpProblem(
            "ISCROS_Baseline_Cost_Minimization",
            pulp.LpMinimize,
        )

        self.define_variables(model)
        self.define_objective(model)
        self.add_demand_constraints(model)
        self.add_capacity_constraints(model)

        self.model = model

        return model
    
    # ============================================================
    # US10_T4: RUN OPTIMIZATION
    # ============================================================

    def solve(self) -> dict:
        """
        Solve the baseline MILP model using CBC solver.
        """
        if self.model is None:
            self.build_model()

        assert self.model is not None
        assert self.candidates is not None

        solver = pulp.PULP_CBC_CMD(
            msg=True,
            timeLimit=self.solver_time_limit,
        )

        self.model.solve(solver)

        status = pulp.LpStatus[self.model.status]
        objective_value = pulp.value(self.model.objective)

        selected = []

        if status in {"Optimal", "Feasible"}:
            for (order_idx, candidate_idx), var in self.x.items():
                if var.value() is not None and var.value() > 0.5:
                    selected.append(candidate_idx)

        self.solution = self.candidates[
            self.candidates["candidate_idx"].isin(selected)
        ].copy()

        return {
            "status": status,
            "objective_value": objective_value,
            "orders_assigned": int(self.solution["order_idx"].nunique())
            if self.solution is not None
            else 0,
            "candidate_routes": int(len(self.candidates)),
            "selected_routes": int(len(self.solution))
            if self.solution is not None
            else 0,
        }

    # ============================================================
    # US11_T3: VALIDATE FEASIBILITY
    # ============================================================

    def validate_feasibility(self) -> dict:
        """
        Validate whether all feasible optimization orders were assigned.

        Note:
            Some raw orders may be excluded before optimization if they do not
            have feasible service-level, product-plant, port, or weight-band matches.
        """
        if self.solution is None:
            raise ValueError("No solution available. Run solve() before validation.")

        if self.candidates is None:
            raise ValueError("No candidate routes available.")

        feasible_orders = self.candidates["order_idx"].nunique()
        assigned_orders = self.solution["order_idx"].nunique()
        original_orders = self.data.orders["order_idx"].nunique() if self.data else 0
        excluded_orders = original_orders - feasible_orders

        demand_satisfied = assigned_orders == feasible_orders

        return {
            "original_orders_loaded": int(original_orders),
            "feasible_orders_in_model": int(feasible_orders),
            "excluded_orders_no_feasible_route": int(excluded_orders),
            "assigned_orders": int(assigned_orders),
            "demand_satisfied_for_feasible_orders": bool(demand_satisfied),
            "solution_feasible": bool(demand_satisfied),
        }

    # ============================================================
    # EXPORT OUTPUT
    # ============================================================

    def export_solution(
        self,
        output_path: str | Path = "outputs/optimization_results/baseline_solution.csv",
    ) -> Path:
        """Export selected baseline optimization assignments."""
        if self.solution is None:
            raise ValueError("No solution available. Run solve() before exporting.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        keep_cols = [
            "order_id",
            "order_date",
            "customer",
            "product_id",
            "unit_quantity",
            "weight",
            "candidate_plant",
            "candidate_origin_port",
            "destination_port",
            "carrier",
            "service_level",
            "mode_dsc",
            "transit_days",
            "warehouse_cost",
            "freight_cost",
            "total_cost",
        ]

        available_cols = [col for col in keep_cols if col in self.solution.columns]

        self.solution[available_cols].to_csv(output_path, index=False)

        return output_path