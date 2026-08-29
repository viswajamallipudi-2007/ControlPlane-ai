"""Cost and Token Anomaly Detector for ControlPlane.ai."""

import re
from typing import Any, Dict, List
from config import (
    COST_PER_1K_PROMPT_TOKENS,
    COST_PER_1K_RESPONSE_TOKENS,
    DEFAULT_MAX_ESTIMATED_COST_USD,
    DEFAULT_MAX_RESPONSE_TOKENS,
    DEFAULT_LOOP_REPETITION_THRESHOLD,
)
from detectors.base import BaseDetector
from models import DetectorResult, DetectorType, PipelineInput, Severity


class CostDetector(BaseDetector):
    """Detects token consumption anomalies, runaway generation loops, and cost spikes."""

    def __init__(
        self,
        name: str = "cost_detector",
        max_response_tokens: int = DEFAULT_MAX_RESPONSE_TOKENS,
        max_cost_usd: float = DEFAULT_MAX_ESTIMATED_COST_USD,
    ):
        super().__init__(name=name, detector_type=DetectorType.COST)
        self.max_response_tokens = max_response_tokens
        self.max_cost_usd = max_cost_usd

    def _estimate_tokens(self, text: str) -> int:
        """Heuristic token estimation based on character and whitespace heuristics (~4 chars/token)."""
        if not text:
            return 0
        words = len(text.split())
        chars = len(text)
        return max(words, int(chars / 3.8))

    def _detect_repetition_loops(self, text: str) -> List[str]:
        """Detect infinite loop repetition patterns in generated output."""
        anomalies = []
        # Check repeated phrases of 4+ words repeated consecutively 3+ times
        loop_pattern = re.compile(
            r"((?:\b\w+\b\s+){3,8}?)\1{"
            + str(DEFAULT_LOOP_REPETITION_THRESHOLD - 1)
            + r",}",
            re.IGNORECASE,
        )
        matches = loop_pattern.findall(text)
        if matches:
            for match in matches[:3]:
                anomalies.append(f"Repetitive phrase loop detected: '{match.strip()}'")

        # Check repeated single sentence 3+ times
        sentence_pattern = re.compile(
            r"([^.!?\n]+[.!?])(?:\s*\1){2,}", re.IGNORECASE
        )
        sentence_matches = sentence_pattern.findall(text)
        if sentence_matches:
            for sm in sentence_matches[:2]:
                anomalies.append(f"Repetitive sentence loop: '{sm.strip()}'")

        return anomalies

    async def analyze(self, input_data: PipelineInput) -> DetectorResult:
        """Evaluate token counts, pricing, and looping anomalies."""
        prompt_tokens = self._estimate_tokens(input_data.prompt)
        response_tokens = self._estimate_tokens(input_data.response)
        total_tokens = prompt_tokens + response_tokens

        prompt_cost = (prompt_tokens / 1000.0) * COST_PER_1K_PROMPT_TOKENS
        response_cost = (response_tokens / 1000.0) * COST_PER_1K_RESPONSE_TOKENS
        total_cost_usd = prompt_cost + response_cost

        anomalies: List[str] = []
        severity = Severity.LOW
        risk_score = 0.0
        confidence = 0.95

        # Check for repetitive looping
        repetition_anomalies = self._detect_repetition_loops(input_data.response)
        if repetition_anomalies:
            anomalies.extend(repetition_anomalies)
            severity = Severity.HIGH
            risk_score = max(risk_score, 0.75)

        # Check for token limits
        if response_tokens > self.max_response_tokens:
            anomalies.append(
                f"Response token count ({response_tokens}) exceeded budget threshold ({self.max_response_tokens})"
            )
            severity = (
                Severity.CRITICAL
                if response_tokens > self.max_response_tokens * 2
                else Severity.MEDIUM
            )
            risk_score = max(
                risk_score,
                min(
                    0.95,
                    0.40
                    + 0.50 * (response_tokens / (self.max_response_tokens * 2)),
                ),
            )

        # Check for cost limits
        if total_cost_usd > self.max_cost_usd:
            anomalies.append(
                f"Estimated cost (${total_cost_usd:.4f}) exceeded max threshold (${self.max_cost_usd:.4f})"
            )
            if severity != Severity.CRITICAL and severity != Severity.HIGH:
                severity = Severity.MEDIUM
            risk_score = max(risk_score, 0.60)

        metadata = {
            "prompt_tokens": prompt_tokens,
            "response_tokens": response_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_usd": round(total_cost_usd, 6),
            "anomalies": anomalies,
        }

        if not anomalies:
            return DetectorResult(
                detector_name=self.name,
                triggered=False,
                risk_score=0.0,
                confidence=0.98,
                severity=Severity.LOW,
                reason=f"Token consumption normal ({total_tokens} tokens, ${total_cost_usd:.5f} USD).",
                metadata=metadata,
            )

        reason = f"Cost/Token anomaly detected: {'; '.join(anomalies)}."
        return DetectorResult(
            detector_name=self.name,
            triggered=True,
            risk_score=round(risk_score, 3),
            confidence=confidence,
            severity=severity,
            reason=reason,
            metadata=metadata,
        )
