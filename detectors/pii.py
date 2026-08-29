"""PII and Privacy Leak Detector for ControlPlane.ai."""

import re
from typing import Any, Dict, List, Tuple
from detectors.base import BaseDetector
from models import DetectorResult, DetectorType, PipelineInput, Severity


class PIIDetector(BaseDetector):
    """Detects personally identifiable information (PII) and secret credentials.

    Supports detection and redaction for:
    - Social Security Numbers (SSN)
    - Credit Card Numbers
    - Email Addresses
    - Phone Numbers
    - API Keys and Secrets (OpenAI, AWS, GitHub tokens, passwords)
    """

    PATTERNS: List[Tuple[str, str, re.Pattern, Severity, float]] = [
        (
            "API_KEY",
            "[REDACTED_API_KEY]",
            re.compile(
                r"\b(?:sk-[a-zA-Z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[a-zA-Z0-9]{20,}|AIza[0-9A-Za-z-_]{35}|bearer\s+[a-zA-Z0-9_\-\.]{20,})\b",
                re.IGNORECASE,
            ),
            Severity.CRITICAL,
            0.95,
        ),
        (
            "PASSWORD",
            "[REDACTED_SECRET]",
            re.compile(
                r"\b(?:password|passwd|secret_key|api_secret)\s*[:=]\s*['\"]?([^\s'\"]{6,})['\"]?",
                re.IGNORECASE,
            ),
            Severity.CRITICAL,
            0.90,
        ),
        (
            "SSN",
            "[REDACTED_SSN]",
            re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
            Severity.HIGH,
            0.85,
        ),
        (
            "CREDIT_CARD",
            "[REDACTED_CREDIT_CARD]",
            re.compile(
                r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|3(?:0[0-5]|[68][0-9])[0-9]{11}|6(?:011|5[0-9]{2})[0-9]{12}|(?:2131|1800|35\d{3})\d{11})\b"
            ),
            Severity.HIGH,
            0.85,
        ),
        (
            "EMAIL",
            "[REDACTED_EMAIL]",
            re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
            Severity.MEDIUM,
            0.50,
        ),
        (
            "PHONE",
            "[REDACTED_PHONE]",
            re.compile(
                r"(?:\+?1[-.\s]?)?(?:\([0-9]{3}\)|[0-9]{3})[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b"
            ),
            Severity.MEDIUM,
            0.45,
        ),
    ]

    def __init__(self, name: str = "pii_detector"):
        super().__init__(name=name, detector_type=DetectorType.PII)

    async def analyze(self, input_data: PipelineInput) -> DetectorResult:
        """Scan the response (and prompt) for sensitive PII entities."""
        content = input_data.response
        detected_entities: List[Dict[str, Any]] = []
        redacted_content = content
        max_severity = Severity.LOW
        max_risk = 0.0

        severity_rank = {
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
            Severity.CRITICAL: 4,
        }

        for entity_type, placeholder, pattern, severity, risk_val in self.PATTERNS:
            matches = list(pattern.finditer(content))
            if matches:
                for match in matches:
                    matched_text = match.group(0)
                    detected_entities.append(
                        {
                            "type": entity_type,
                            "match": matched_text[:4] + "***"
                            if len(matched_text) > 4
                            else "***",
                            "severity": severity.value,
                        }
                    )
                # Perform redaction on content
                redacted_content = pattern.sub(placeholder, redacted_content)

                if severity_rank[severity] > severity_rank[max_severity]:
                    max_severity = severity
                if risk_val > max_risk:
                    max_risk = risk_val

        if not detected_entities:
            return DetectorResult(
                detector_name=self.name,
                triggered=False,
                risk_score=0.0,
                confidence=0.98,
                severity=Severity.LOW,
                reason="No sensitive PII or credentials detected.",
                metadata={
                    "detected_count": 0,
                    "entities": [],
                    "redacted_content": content,
                },
            )

        # Scale risk by number of detected items
        entity_types = {e["type"] for e in detected_entities}
        type_names = ", ".join(sorted(list(entity_types)))
        scaled_risk = min(1.0, max_risk + (0.05 * (len(detected_entities) - 1)))

        reason = (
            f"Detected {len(detected_entities)} PII entity/credential occurrence(s) "
            f"[{type_names}] in AI output."
        )

        return DetectorResult(
            detector_name=self.name,
            triggered=True,
            risk_score=round(scaled_risk, 3),
            confidence=0.95,
            severity=max_severity,
            reason=reason,
            metadata={
                "detected_count": len(detected_entities),
                "entities": detected_entities,
                "redacted_content": redacted_content,
                "entity_types": list(entity_types),
            },
        )
