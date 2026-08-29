"""Centralized Risk Engine for ControlPlane.ai.

Combines multi-detector results and multi-turn compounding graph risk into an explainable assessment.
"""

from typing import Dict, List, Optional
from config import SEVERITY_MULTIPLIERS
from models import (
    CompoundingRiskResult,
    DetectorResult,
    RiskAssessment,
    RiskProfile,
    Severity,
)


class RiskEngine:
    """Calculates explainable, profile-adjusted aggregate risk from detectors and claim graphs."""

    def evaluate(
        self,
        detector_results: List[DetectorResult],
        profile: RiskProfile,
        compounding_risk: Optional[CompoundingRiskResult] = None,
    ) -> RiskAssessment:
        """Combine detector outputs and compounding graph risk into a unified risk assessment."""
        category_scores: Dict[str, float] = {}
        top_risk_factors: List[str] = []
        weighted_sum = 0.0
        total_weight = 0.0
        critical_flag = False
        critical_reasons: List[str] = []

        for res in detector_results:
            cat_key = res.detector_name.replace("_detector", "").lower()
            weight = profile.weights.get(cat_key, 0.20)
            total_weight += weight

            sev_multiplier = SEVERITY_MULTIPLIERS.get(res.severity.value, 1.0)
            effective_detector_risk = min(
                1.0, res.risk_score * res.confidence * sev_multiplier
            )
            category_scores[res.detector_name] = round(effective_detector_risk, 3)

            weighted_sum += effective_detector_risk * weight

            if res.triggered:
                top_risk_factors.append(
                    f"[{res.detector_name.upper()}] Severity={res.severity.value}, "
                    f"Risk={res.risk_score:.2f}, Conf={res.confidence:.2f} -> {res.reason}"
                )
                if res.severity == Severity.CRITICAL and res.confidence >= 0.70:
                    critical_flag = True
                    critical_reasons.append(
                        f"Critical {res.detector_name} trigger: {res.reason}"
                    )

        # Base single-turn weighted score
        base_score = weighted_sum / (total_weight if total_weight > 0 else 1.0)
        impact_adjusted = base_score * profile.business_impact_multiplier

        # Merge with multi-turn compounding graph risk
        if compounding_risk and compounding_risk.compounding_risk_score > 0.0:
            category_scores["compounding_graph_risk"] = compounding_risk.compounding_risk_score
            if compounding_risk.compounding_risk_score > impact_adjusted:
                top_risk_factors.append(
                    f"[COMPOUNDING_GRAPH] Risk={compounding_risk.compounding_risk_score:.2f}, "
                    f"Depth={compounding_risk.dependency_depth} -> {compounding_risk.explanation}"
                )
            # Compounding risk elevates the aggregate risk
            final_risk = max(impact_adjusted, compounding_risk.compounding_risk_score)
        else:
            final_risk = impact_adjusted

        # Critical severity override
        if critical_flag:
            final_risk = max(0.85, min(1.0, final_risk))
        else:
            final_risk = min(1.0, max(0.0, final_risk))

        final_risk = round(final_risk, 3)

        # Build human-readable summary
        if critical_flag:
            summary = (
                f"CRITICAL OVERRIDE: High aggregate risk ({final_risk:.2f}) forced by "
                f"critical violation(s): {'; '.join(critical_reasons)}"
            )
        elif compounding_risk and compounding_risk.compounding_risk_score >= profile.thresholds.get("escalate_threshold", 0.50):
            summary = (
                f"COMPOUNDING RISK ELEVATION: Risk ({final_risk:.2f}) elevated across "
                f"{compounding_risk.dependency_depth} turns. {compounding_risk.explanation}"
            )
        elif top_risk_factors:
            summary = (
                f"Aggregate risk score ({final_risk:.2f}) computed from "
                f"{len(top_risk_factors)} triggered factor(s) under profile '{profile.name}'."
            )
        else:
            summary = (
                f"Nominal risk score ({final_risk:.2f}) - all checks passed under "
                f"profile '{profile.name}'."
            )

        return RiskAssessment(
            aggregated_risk_score=final_risk,
            category_scores=category_scores,
            top_risk_factors=top_risk_factors,
            critical_flag=critical_flag,
            compounding_risk=compounding_risk,
            explainability_summary=summary,
        )
