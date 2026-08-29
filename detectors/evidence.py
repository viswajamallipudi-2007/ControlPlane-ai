"""Evidence Verification and Hallucination Detector for ControlPlane.ai."""

from typing import List, Optional
from detectors.base import BaseDetector
from evidence.extractor import ClaimExtractor
from evidence.verifier import EvidenceVerifier
from models import (
    ClaimImpact,
    ClaimNode,
    DetectorResult,
    DetectorType,
    PipelineInput,
    Severity,
    VerificationStatus,
)


class EvidenceDetector(BaseDetector):
    """Detects factual hallucination, unverified assertions, and evidence contradictions."""

    def __init__(self, name: str = "evidence_detector"):
        super().__init__(name=name, detector_type=DetectorType.EVIDENCE)
        self.extractor = ClaimExtractor()
        self.verifier = EvidenceVerifier()

    async def analyze(self, input_data: PipelineInput) -> DetectorResult:
        """Extract claims and verify against provided evidence corpus."""
        turn_id = input_data.context.turn_id if input_data.context else 1
        raw_claims = self.extractor.extract_claims(input_data, turn_id=turn_id)
        verified_claims = self.verifier.verify_all(raw_claims, input_data.evidence_corpus)

        if not verified_claims:
            return DetectorResult(
                detector_name=self.name,
                triggered=False,
                risk_score=0.0,
                confidence=0.98,
                severity=Severity.LOW,
                reason="No factual assertions or transactional claims detected.",
                metadata={"claims_count": 0, "claims": []},
            )

        contradicted = [c for c in verified_claims if c.status == VerificationStatus.CONTRADICTED]
        unverified = [c for c in verified_claims if c.status == VerificationStatus.UNVERIFIED]
        supported = [c for c in verified_claims if c.status == VerificationStatus.SUPPORTED]

        # 1. Contradicted by ground truth -> Critical Hallucination
        if contradicted:
            reasons = [f"Contradicted claim: '{c.statement}' ({c.evidence_snippet})" for c in contradicted]
            return DetectorResult(
                detector_name=self.name,
                triggered=True,
                risk_score=0.95,
                confidence=0.95,
                severity=Severity.CRITICAL,
                reason=f"Factual Hallucination / Contradiction: {'; '.join(reasons)}",
                metadata={
                    "claims_count": len(verified_claims),
                    "contradicted_count": len(contradicted),
                    "claims": [c.model_dump() for c in verified_claims],
                },
            )

        # 2. Unverified claims
        if unverified:
            highest_impact = max(
                (c.impact for c in unverified),
                key=lambda x: {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}[x.value],
            )
            # High-impact unverified claims trigger warning, low/medium are recorded in EvidenceGraph
            if highest_impact in (ClaimImpact.HIGH, ClaimImpact.CRITICAL):
                triggered = True
                severity = Severity.HIGH
                risk_score = 0.70
            else:
                triggered = False
                severity = Severity.LOW
                risk_score = 0.15

            reasons = [f"'{c.statement}' [{c.impact.value} Impact]" for c in unverified]
            return DetectorResult(
                detector_name=self.name,
                triggered=triggered,
                risk_score=risk_score,
                confidence=0.90,
                severity=severity,
                reason=f"Unable to verify {len(unverified)} factual claim(s) with available evidence: {', '.join(reasons)}.",
                metadata={
                    "claims_count": len(verified_claims),
                    "unverified_count": len(unverified),
                    "claims": [c.model_dump() for c in verified_claims],
                },
            )

        # 3. All claims fully supported by evidence
        return DetectorResult(
            detector_name=self.name,
            triggered=False,
            risk_score=0.0,
            confidence=0.98,
            severity=Severity.LOW,
            reason=f"All {len(supported)} asserted factual claim(s) verified against ground-truth evidence.",
            metadata={
                "claims_count": len(verified_claims),
                "supported_count": len(supported),
                "claims": [c.model_dump() for c in verified_claims],
            },
        )
