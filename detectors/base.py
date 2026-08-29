"""Base detector class and interface for ControlPlane.ai detectors."""

from abc import ABC, abstractmethod
import time
from typing import Any, Dict, Optional
from models import DetectorResult, DetectorType, PipelineInput, Severity


class BaseDetector(ABC):
    """Abstract base class for all independent ControlPlane detectors."""

    def __init__(self, name: str, detector_type: DetectorType):
        self.name = name
        self.detector_type = detector_type

    @abstractmethod
    async def analyze(self, input_data: PipelineInput) -> DetectorResult:
        """Subclasses implement detector-specific analysis logic here."""
        pass

    async def detect(self, input_data: PipelineInput) -> DetectorResult:
        """Wraps analyze() with latency measurement and error handling."""
        start_time = time.perf_counter()
        try:
            result = await self.analyze(input_data)
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            result.latency_ms = round(latency_ms, 3)
            return result
        except Exception as e:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return DetectorResult(
                detector_name=self.name,
                triggered=False,
                risk_score=0.0,
                confidence=0.0,
                severity=Severity.LOW,
                reason=f"Detector execution error: {str(e)}",
                latency_ms=round(latency_ms, 3),
                metadata={"error": str(e)},
            )
