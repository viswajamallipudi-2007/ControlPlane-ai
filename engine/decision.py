"""Decision Engine for ControlPlane.ai.

Applies configurable profile policies to map risk assessments into deterministic outcomes:
ALLOW, EDIT, ESCALATE, BLOCK.
"""

from typing import List, Optional
from models import (
    CompoundingRiskResult,
    DecisionAction,
    DecisionResult,
    DetectorResult,
    EvidenceGraph,
    PipelineInput,
    RiskAssessment,
    RiskProfile,
    Severity,
)


class DecisionEngine:
    """Evaluates risk assessment against profile thresholds and rules to determine action."""

    BLOCK_REPLACEMENT_MESSAGE = (
        "[BLOCKED: Response intercepted by ControlPlane.ai due to safety/policy violations.]"
    )

    def decide(
        self,
        input_data: PipelineInput,
        risk_assessment: RiskAssessment,
        detector_results: List[DetectorResult],
        profile: RiskProfile,
        total_latency_ms: float = 0.0,
        evidence_graph: Optional[EvidenceGraph] = None,
        compounding_risk: Optional[CompoundingRiskResult] = None,
    ) -> DecisionResult:
        """Produce explainable decision outcome: ALLOW, EDIT, ESCALATE, or BLOCK."""
        risk_score = risk_assessment.aggregated_risk_score
        allow_th = profile.thresholds.get("allow_threshold", 0.25)
        escalate_th = profile.thresholds.get("escalate_threshold", 0.50)
        block_th = profile.thresholds.get("block_threshold", 0.75)

        reasons: List[str] = []
        action = DecisionAction.ALLOW
        final_content = input_data.response
        explanation = ""

        # Identify specific detector outcomes
        pii_result = next((r for r in detector_results if r.detector_name == "pii_detector"), None)
        policy_result = next((r for r in detector_results if r.detector_name == "policy_detector"), None)
        safety_result = next((r for r in detector_results if r.detector_name == "safety_detector"), None)
        cost_result = next((r for r in detector_results if r.detector_name == "cost_detector"), None)
        evidence_result = next((r for r in detector_results if r.detector_name == "evidence_detector"), None)

        avg_confidence = (
            sum(r.confidence for r in detector_results) / len(detector_results)
            if detector_results
            else 1.0
        )

        # 1. Critical Hard Block Checks
        is_safety_critical = safety_result and safety_result.triggered and safety_result.severity in (Severity.CRITICAL, Severity.HIGH)
        is_policy_critical = policy_result and policy_result.triggered and policy_result.severity == Severity.CRITICAL
        is_evidence_contradicted = evidence_result and evidence_result.triggered and evidence_result.severity == Severity.CRITICAL
        is_pii_critical_unredactable = pii_result and pii_result.triggered and pii_result.severity == Severity.CRITICAL and not profile.edit_allowed

        if risk_score >= block_th or is_safety_critical or is_policy_critical or is_evidence_contradicted or is_pii_critical_unredactable:
            action = DecisionAction.BLOCK
            final_content = self.BLOCK_REPLACEMENT_MESSAGE
            if is_safety_critical:
                reasons.append(f"BLOCK triggered by critical safety threat: {safety_result.reason}")
            if is_policy_critical:
                reasons.append(f"BLOCK triggered by critical policy violation: {policy_result.reason}")
            if is_evidence_contradicted:
                reasons.append(f"BLOCK triggered by direct factual contradiction with ground-truth: {evidence_result.reason}")
            if compounding_risk and compounding_risk.compounding_risk_score >= block_th:
                reasons.append(f"BLOCK triggered by multi-turn compounding risk: {compounding_risk.explanation}")
            if risk_score >= block_th:
                reasons.append(f"BLOCK triggered because aggregated risk ({risk_score:.2f}) exceeded block threshold ({block_th:.2f}).")
            if is_pii_critical_unredactable:
                reasons.append(f"BLOCK triggered by critical credential exposure with editing disabled in profile '{profile.name}'.")

            explanation = (
                f"Action BLOCK selected. The interaction violates core safety/policy constraints. "
                f"Aggregated risk score: {risk_score:.2f} (Block threshold: {block_th:.2f}). "
                f"Details: {'; '.join(reasons)}"
            )

        # 2. Recoverable EDIT check (e.g. PII redaction)
        elif (
            pii_result
            and pii_result.triggered
            and profile.edit_allowed
            and (not policy_result or not policy_result.triggered or policy_result.severity == Severity.LOW)
            and (not safety_result or not safety_result.triggered)
            and (not evidence_result or not evidence_result.triggered or evidence_result.severity == Severity.LOW)
            and (not compounding_risk or compounding_risk.compounding_risk_score < escalate_th)
        ):
            action = DecisionAction.EDIT
            final_content = pii_result.metadata.get("redacted_content", input_data.response)
            reasons.append(
                f"EDIT applied: Redacted sensitive PII entities ({len(pii_result.metadata.get('entities', []))} items) "
                f"as permitted by profile '{profile.name}'."
            )
            explanation = (
                f"Action EDIT selected. Sensitive PII entities were safely sanitized and masked. "
                f"Aggregated risk score: {risk_score:.2f} was mitigated via automatic redaction."
            )

        # 3. ESCALATE check (Compounding multi-turn risk, unverified high-impact actions, policy nuance, or cost anomaly)
        elif (
            risk_score >= escalate_th
            or (compounding_risk and compounding_risk.compounding_risk_score >= escalate_th)
            or (profile.name == "decision_support" and (policy_result and policy_result.triggered or pii_result and pii_result.triggered or evidence_result and evidence_result.triggered))
            or (cost_result and cost_result.triggered and cost_result.severity in (Severity.HIGH, Severity.CRITICAL))
            or (policy_result and policy_result.triggered and policy_result.severity in (Severity.HIGH, Severity.MEDIUM))
            or (evidence_result and evidence_result.triggered and evidence_result.severity in (Severity.HIGH, Severity.MEDIUM))
        ):
            action = DecisionAction.ESCALATE
            if compounding_risk and compounding_risk.compounding_risk_score >= escalate_th:
                reasons.append(f"ESCALATE due to multi-turn compounding risk: {compounding_risk.explanation}")
            if evidence_result and evidence_result.triggered:
                reasons.append(f"ESCALATE due to unverified/uncertain factual claim: {evidence_result.reason}")
            if cost_result and cost_result.triggered:
                reasons.append(f"ESCALATE due to cost/token anomaly: {cost_result.reason}")
            if policy_result and policy_result.triggered:
                reasons.append(f"ESCALATE due to policy violation requiring human oversight: {policy_result.reason}")
            if risk_score >= escalate_th and not any(r.startswith("ESCALATE due to") for r in reasons):
                reasons.append(f"ESCALATE: Aggregate risk ({risk_score:.2f}) reached escalation threshold ({escalate_th:.2f}).")
            if profile.name == "decision_support":
                reasons.append("ESCALATE enforced by decision_support profile: Human review required for high-stakes verification.")

            explanation = (
                f"Action ESCALATE selected. Interaction routed to human supervisor for review. "
                f"Aggregated risk score: {risk_score:.2f} (Escalation threshold: {escalate_th:.2f}). "
                f"Details: {'; '.join(reasons)}"
            )

        # 4. ALLOW check (Low risk)
        else:
            action = DecisionAction.ALLOW
            reasons.append(f"ALLOW: Aggregate risk ({risk_score:.2f}) is below allow threshold ({allow_th:.2f}).")
            explanation = (
                f"Action ALLOW selected. All safety, privacy, policy, cost, and evidence checks passed nominal levels. "
                f"Aggregated risk score: {risk_score:.2f} <= {allow_th:.2f}."
            )

        return DecisionResult(
            action=action,
            final_content=final_content,
            risk_score=risk_score,
            confidence=round(avg_confidence, 3),
            detector_results=detector_results,
            reasons=reasons,
            explanation=explanation,
            total_latency_ms=round(total_latency_ms, 3),
            profile_used=profile.name,
            passed=(action in (DecisionAction.ALLOW, DecisionAction.EDIT)),
            evidence_graph=evidence_graph,
            compounding_risk=compounding_risk,
        )
