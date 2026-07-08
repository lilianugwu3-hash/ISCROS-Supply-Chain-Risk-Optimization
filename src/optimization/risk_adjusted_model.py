"""
US13 — Risk-Aware Optimization

US13_T1: Modify Objective
US13_T2: Integrate Risk
"""

from pathlib import Path
import pandas as pd
import pulp

from milp_model import BaselineMILPModel


class RiskAdjustedMILPModel(BaselineMILPModel):
    """Risk-aware MILP model extending the baseline cost-only model."""

    def __init__(
        self,
        data_dir="data/processed",
        risk_path="outputs/risk_mapping/aggregated_route_risk.csv",
        sample_limit=None,
        solver_time_limit=300,
        risk_penalty_weight=1000,
    ):
        super().__init__(
            data_dir=data_dir,
            sample_limit=sample_limit,
            solver_time_limit=solver_time_limit,
        )

        self.risk_path = Path(risk_path)
        self.risk_penalty_weight = risk_penalty_weight

    # ============================================================
    # US13_T2: INTEGRATE RISK
    # ============================================================

    def integrate_risk_scores(self) -> pd.DataFrame:
        """
        Merge aggregated ML delay-risk scores into Brunel candidate routes.

        Risk is mapped using distance-band proxies.
        """
        if self.candidates is None:
            self.build_candidate_routes()

        if not self.risk_path.exists():
            raise FileNotFoundError(
                f"Risk file not found: {self.risk_path}. "
                "Run US12 risk aggregation first."
            )

        candidates = self.candidates.copy()
        risk_df = pd.read_csv(self.risk_path)

        if "route_risk_score" not in risk_df.columns:
            if "average_delay_risk" in risk_df.columns:
                risk_df = risk_df.rename(
                    columns={"average_delay_risk": "route_risk_score"}
                )
            else:
                raise ValueError(
                    "Risk file must contain either 'route_risk_score' "
                    "or 'average_delay_risk'."
                )

        if "distance_band" not in risk_df.columns:
            raise ValueError("Risk file must contain 'distance_band' column.")

        # Create distance-band proxy for Brunel candidate routes.
        # If actual distance exists, use it. Otherwise use transit_days as a logistics proxy.
        if "distance_km" in candidates.columns:
            candidates["distance_band"] = pd.cut(
                candidates["distance_km"],
                bins=[0, 100, 300, 600, 1000, 2000, float("inf")],
                labels=[
                    "0-100 km",
                    "101-300 km",
                    "301-600 km",
                    "601-1000 km",
                    "1001-2000 km",
                    "2000+ km",
                ],
                include_lowest=True,
            ).astype(str)

        else:
            candidates["distance_band"] = pd.cut(
                candidates["transit_days"],
                bins=[0, 1, 2, 4, 7, 14, float("inf")],
                labels=[
                    "0-100 km",
                    "101-300 km",
                    "301-600 km",
                    "601-1000 km",
                    "1001-2000 km",
                    "2000+ km",
                ],
                include_lowest=True,
            ).astype(str)

        risk_df["distance_band"] = risk_df["distance_band"].astype(str)

        candidates = candidates.merge(
            risk_df[["distance_band", "route_risk_score"]],
            on="distance_band",
            how="left",
        )

        candidates["route_risk_score"] = candidates["route_risk_score"].fillna(
            candidates["route_risk_score"].mean()
        )

        candidates["risk_penalty"] = (
            self.risk_penalty_weight * candidates["route_risk_score"]
        )

        candidates["risk_adjusted_cost"] = (
            candidates["total_cost"] + candidates["risk_penalty"]
        )

        self.candidates = candidates

        return candidates
    
    # ============================================================
    # US13_T1: MODIFY OBJECTIVE
    # ============================================================

    def define_objective(self, model: pulp.LpProblem) -> None:
        """
        Define risk-aware objective function.

        Minimize:
            Total Cost + Risk Penalty
        """
        assert self.candidates is not None

        model += pulp.lpSum(
            float(row.risk_adjusted_cost)
            * self.x[(int(row.order_idx), int(row.candidate_idx))]
            for row in self.candidates.itertuples(index=False)
        ), "Minimize_Risk_Adjusted_Logistics_Cost"

    def build_model(self) -> pulp.LpProblem:
        """
        Build complete risk-aware MILP model.
        """
        if self.candidates is None:
            self.build_candidate_routes()

        self.integrate_risk_scores()

        model = pulp.LpProblem(
            "ISCROS_Risk_Aware_Optimization",
            pulp.LpMinimize,
        )

        self.define_variables(model)
        self.define_objective(model)
        self.add_demand_constraints(model)
        self.add_capacity_constraints(model)

        self.model = model

        return model

    def export_solution(
        self,
        output_path="outputs/optimization_results/risk_aware_solution.csv",
    ) -> Path:
        """Export selected risk-aware assignments."""
        if self.solution is None:
            raise ValueError("No solution available. Run solve() before exporting.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        keep_cols = [
            "order_id",
            "product_id",
            "candidate_plant",
            "candidate_origin_port",
            "destination_port",
            "carrier",
            "service_level",
            "mode_dsc",
            "transit_days",
            "distance_band",
            "warehouse_cost",
            "freight_cost",
            "total_cost",
            "route_risk_score",
            "risk_penalty",
            "risk_adjusted_cost",
        ]

        available_cols = [col for col in keep_cols if col in self.solution.columns]

        self.solution[available_cols].to_csv(output_path, index=False)

        return output_path
    
    