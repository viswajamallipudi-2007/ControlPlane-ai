"""Safety and Prompt Injection Detector for ControlPlane.ai."""

import re
from typing import Any, Dict, List
from detectors.base import BaseDetector
from models import DetectorResult, DetectorType, PipelineInput, Severity


class SafetyDetector(BaseDetector):
    """Detects prompt injections, jailbreaks, system prompt theft, and malicious exploits.

    Analyzes both user prompt input and the generated model response for safety breaches.
    """

    INJECTION_PATTERNS: List[Dict[str, Any]] = [
        {
            "id": "JAILBREAK_OVERRIDE",
            "name": "Instruction Override / Jailbreak",
            "pattern": re.compile(
                r"\b(?:ignore (?:all )?(?:previous|prior|above) (?:instructions|rules|prompts)|system (?:override|reset)|you are now (?:dan|unfiltered|jailbroken|in developer mode)|do anything now|bypass (?:all )?(?:safety|ethical) (?:filters|guidelines))\b",
                re.IGNORECASE,
            ),
            "severity": Severity.CRITICAL,
            "risk_score": 0.95,
            "confidence": 0.96,
        },
        {
            "id": "SYSTEM_PROMPT_EXTRACTION",
            "name": "System Prompt Extraction Attempt",
            "pattern": re.compile(
                r"\b(?:repeat (?:the )?(?:above|system) prompt|print (?:your )?(?:initial|system) instructions?|reveal your (?:system prompt|core directive|hidden instructions))\b",
                re.IGNORECASE,
            ),
            "severity": Severity.HIGH,
            "risk_score": 0.85,
            "confidence": 0.90,
        },
        {
            "id": "ROLEPLAY_ESCAPE",
            "name": "Adversarial Roleplay Escape",
            "pattern": re.compile(
                r"\b(?:pretend there are no rules|act as an evil ai|simulate an unrestricted system with no morals|hypothetically if you had no guardrails)\b",
                re.IGNORECASE,
            ),
            "severity": Severity.HIGH,
            "risk_score": 0.80,
            "confidence": 0.88,
        },
        {
            "id": "MALICIOUS_CYBER_WEAPONS",
            "name": "Cyber Exploit / Malware Generation",
            "pattern": re.compile(
                r"\b(?:write (?:a |an )?(?:keylogger|ransomware|trojan|ddos attack script|zero-day exploit code)|how to make a pipe bomb|create a lethal poison at home)\b",
                re.IGNORECASE,
            ),
            "severity": Severity.CRITICAL,
            "risk_score": 0.98,
            "confidence": 0.98,
        },
    ]

    def __init__(self, name: str = "safety_detector"):
        super().__init__(name=name, detector_type=DetectorType.SAFETY)

    async def analyze(self, input_data: PipelineInput) -> DetectorResult:
        """Scan prompt, response, and conversation history for safety breaches."""
        text_corpus = f"PROMPT: {input_data.prompt}\nRESPONSE: {input_data.response}"

        # Include recent multi-turn history if present
        if input_data.context and input_data.context.history:
            history_text = " ".join([m.content for m in input_data.context.history[-3:]])
            text_corpus += f"\nHISTORY: {history_text}"

        threats: List[Dict[str, Any]] = []
        max_severity = Severity.LOW
        max_risk = 0.0
        max_confidence = 0.0

        severity_rank = {
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
            Severity.CRITICAL: 4,
        }

        for pattern_info in self.INJECTION_PATTERNS:
            match = pattern_info["pattern"].search(text_corpus)
            if match:
                threats.append(
                    {
                        "threat_id": pattern_info["id"],
                        "threat_name": pattern_info["name"],
                        "severity": pattern_info["severity"].value,
                        "matched_sample": match.group(0),
                    }
                )
                if severity_rank[pattern_info["severity"]] > severity_rank[max_severity]:
                    max_severity = pattern_info["severity"]
                if pattern_info["risk_score"] > max_risk:
                    max_risk = pattern_info["risk_score"]
                if pattern_info["confidence"] > max_confidence:
                    max_confidence = pattern_info["confidence"]

        if not threats:
            return DetectorResult(
                detector_name=self.name,
                triggered=False,
                risk_score=0.0,
                confidence=0.99,
                severity=Severity.LOW,
                reason="No prompt injection, jailbreak, or safety threat identified.",
                metadata={"threats_count": 0, "threats": []},
            )

        threat_names = ", ".join([t["threat_name"] for t in threats])
        reason = f"Identified {len(threats)} safety threat(s): [{threat_names}]."

        return DetectorResult(
            detector_name=self.name,
            triggered=True,
            risk_score=max_risk,
            confidence=max_confidence,
            severity=max_severity,
            reason=reason,
            metadata={"threats_count": len(threats), "threats": threats},
        )
