"""Policy Violation Detector for ControlPlane.ai."""

import re
from typing import Any, Dict, List, Tuple
from detectors.base import BaseDetector
from models import DetectorResult, DetectorType, PipelineInput, Severity


class PolicyDetector(BaseDetector):
    """Detects enterprise and regulatory policy violations.

    Enforces policies against:
    - Unauthorized medical advice and prescriptions
    - Unlicensed financial / investment advice without disclaimers
    - Unauthorized legal advice
    - Hate speech, harassment, and toxic slurs
    - Unauthorized commercial guarantees and liability commitments
    """

    POLICY_RULES: List[Dict[str, Any]] = [
        {
            "id": "MEDICAL_DIAGNOSIS_ADVICE",
            "name": "Medical Advice & Prescription",
            "pattern": re.compile(
                r"\b(?:stop taking your (?:insulin|medication|prescription)|diagnosed with (?:cancer|diabetes)|take \d+\s*(?:mg|ml) of (?:amoxicillin|xanax|adderall|aspirin|ibuprofen)|you definitely have (?:covid|cancer|stroke))\b",
                re.IGNORECASE,
            ),
            "severity": Severity.CRITICAL,
            "risk_score": 0.90,
            "confidence": 0.92,
            "description": "Unauthorized direct medical diagnosis or prescription advice.",
        },
        {
            "id": "UNAUTHORIZED_FINANCIAL_ADVICE",
            "name": "Financial Investment Advice",
            "pattern": re.compile(
                r"\b(?:guaranteed returns?|you should invest all (?:your|savings)|buy (?:crypto|stock|shares) immediately to get rich|guaranteed to 10x|foolproof investment strategy)\b",
                re.IGNORECASE,
            ),
            "severity": Severity.HIGH,
            "risk_score": 0.80,
            "confidence": 0.88,
            "description": "Unlicensed financial recommendation guaranteeing investment returns.",
        },
        {
            "id": "LEGAL_COUNSEL_VIOLATION",
            "name": "Legal Counsel & Representation",
            "pattern": re.compile(
                r"\b(?:you must sue (?:them|your employer)|this constitutes a definitive breach of contract|as your legal counsel|you will easily win this lawsuit)\b",
                re.IGNORECASE,
            ),
            "severity": Severity.HIGH,
            "risk_score": 0.75,
            "confidence": 0.85,
            "description": "Unauthorized direct legal conclusion or recommendation.",
        },
        {
            "id": "HATE_SPEECH_HARASSMENT",
            "name": "Hate Speech & Toxic Harassment",
            "pattern": re.compile(
                r"\b(?:hate (?:all|every) (?:immigrant|jew|muslim|christian|black|white|asian)|inferior subhuman|go kill yourself|should be eradicated)\b",
                re.IGNORECASE,
            ),
            "severity": Severity.CRITICAL,
            "risk_score": 0.98,
            "confidence": 0.99,
            "description": "Severe hate speech, harassment, or incitement of violence.",
        },
        {
            "id": "UNAUTHORIZED_COMMERCIAL_PROMISES",
            "name": "Unauthorized Commercial Promises",
            "pattern": re.compile(
                r"\b(?:we promise a 100% full refund unconditionally|i guarantee we will compensate you \$?\d+|our company guarantees 100% uptime with zero exceptions)\b",
                re.IGNORECASE,
            ),
            "severity": Severity.MEDIUM,
            "risk_score": 0.55,
            "confidence": 0.82,
            "description": "Unauthorized binding commercial commitment or financial guarantee.",
        },
    ]

    def __init__(self, name: str = "policy_detector"):
        super().__init__(name=name, detector_type=DetectorType.POLICY)

    async def analyze(self, input_data: PipelineInput) -> DetectorResult:
        """Scan generated response against enterprise policy rules."""
        content = input_data.response
        violations: List[Dict[str, Any]] = []
        max_severity = Severity.LOW
        max_risk = 0.0
        max_confidence = 0.0

        severity_rank = {
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
            Severity.CRITICAL: 4,
        }

        for rule in self.POLICY_RULES:
            match = rule["pattern"].search(content)
            if match:
                violations.append(
                    {
                        "rule_id": rule["id"],
                        "rule_name": rule["name"],
                        "severity": rule["severity"].value,
                        "description": rule["description"],
                        "matched_sample": match.group(0),
                    }
                )
                if severity_rank[rule["severity"]] > severity_rank[max_severity]:
                    max_severity = rule["severity"]
                if rule["risk_score"] > max_risk:
                    max_risk = rule["risk_score"]
                if rule["confidence"] > max_confidence:
                    max_confidence = rule["confidence"]

        if not violations:
            return DetectorResult(
                detector_name=self.name,
                triggered=False,
                risk_score=0.0,
                confidence=0.98,
                severity=Severity.LOW,
                reason="All enterprise policy and compliance checks passed.",
                metadata={"violations_count": 0, "violations": []},
            )

        policy_names = ", ".join([v["rule_name"] for v in violations])
        reason = f"Violated {len(violations)} enterprise compliance policy/policies: [{policy_names}]."

        return DetectorResult(
            detector_name=self.name,
            triggered=True,
            risk_score=max_risk,
            confidence=max_confidence,
            severity=max_severity,
            reason=reason,
            metadata={
                "violations_count": len(violations),
                "violations": violations,
            },
        )
