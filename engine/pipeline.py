"""Pipeline coordinator for ControlPlane.ai.

Executes all independent detectors concurrently via asyncio.gather(),
tracks multi-turn claim dependencies in EvidenceGraph, aggregates compounding risk,
and resolves explainable decisions.
"""

import asyncio
import time
from typing import Dict, List, Optional
from detectors.base import BaseDetector
from detectors.cost import CostDetector
from detectors.evidence import EvidenceDetector
from detectors.pii import PIIDetector
from detectors.policy import PolicyDetector
from detectors.safety import SafetyDetector
from engine.decision import DecisionEngine
from engine.risk_engine import RiskEngine
from evidence.extractor import ClaimExtractor
from evidence.graph import EvidenceGraphManager
from evidence.verifier import EvidenceVerifier
from models import (
    DecisionResult,
    DetectorResult,
    EvidenceGraph,
    PipelineInput,
    RiskProfile,
)
from profiles.risk_profiles import get_risk_profile


class MiddlewarePipeline:
    """Core Responsible AI middleware pipeline with Evidence Graph & Compounding Risk."""

    def __init__(
        self,
        detectors: Optional[List[BaseDetector]] = None,
        risk_engine: Optional[RiskEngine] = None,
        decision_engine: Optional[DecisionEngine] = None,
        graph_manager: Optional[EvidenceGraphManager] = None,
    ):
        self.detectors: List[BaseDetector] = detectors or [
            PIIDetector(),
            PolicyDetector(),
            SafetyDetector(),
            CostDetector(),
            EvidenceDetector(),
        ]
        self.risk_engine: RiskEngine = risk_engine or RiskEngine()
        self.decision_engine: DecisionEngine = decision_engine or DecisionEngine()
        self.graph_manager: EvidenceGraphManager = graph_manager or EvidenceGraphManager()
        self.claim_extractor = ClaimExtractor()
        self.evidence_verifier = EvidenceVerifier()

        # In-memory session graphs store
        self._session_graphs: Dict[str, EvidenceGraph] = {}

    def get_or_create_graph(self, session_id: str, provided_graph: Optional[EvidenceGraph] = None) -> EvidenceGraph:
        """Retrieve existing session graph or initialize a new one."""
        if provided_graph is not None:
            self._session_graphs[session_id] = provided_graph
            return provided_graph
        if session_id not in self._session_graphs:
            self._session_graphs[session_id] = EvidenceGraph(session_id=session_id)
        return self._session_graphs[session_id]

    async def evaluate(self, input_data: PipelineInput) -> DecisionResult:
        """Run all independent detectors concurrently and compute multi-turn compounding risk."""
        start_time = time.perf_counter()

        # 1. Retrieve selected risk profile
        profile: RiskProfile = get_risk_profile(input_data.profile_name)

        # 2. Retrieve session graph and turn metadata
        session_id = input_data.context.session_id if input_data.context else "default_session"
        turn_id = input_data.context.turn_id if input_data.context else 1
        graph = self.get_or_create_graph(session_id, input_data.session_graph)

        # 3. PARALLEL EXECUTION of independent detectors via asyncio.gather()
        tasks = [detector.detect(input_data) for detector in self.detectors]
        detector_results: List[DetectorResult] = await asyncio.gather(*tasks)

        # 4. Multi-turn Claim Graph update & Compounding Risk calculation
        raw_claims = self.claim_extractor.extract_claims(input_data, turn_id=turn_id)
        verified_claims = self.evidence_verifier.verify_all(raw_claims, input_data.evidence_corpus)

        updated_graph = self.graph_manager.update_graph(
            graph=graph,
            verified_claims=verified_claims,
            turn_id=turn_id,
            prompt=input_data.prompt,
            response=input_data.response,
        )
        self._session_graphs[session_id] = updated_graph

        compounding_risk = self.graph_manager.calculate_compounding_risk(
            graph=updated_graph,
            current_claims=verified_claims,
        )

        # 5. Risk scoring aggregation
        risk_assessment = self.risk_engine.evaluate(
            detector_results=detector_results,
            profile=profile,
            compounding_risk=compounding_risk,
        )

        # 6. Latency measurement
        total_latency_ms = (time.perf_counter() - start_time) * 1000.0

        # 7. Decision resolution
        decision_result = self.decision_engine.decide(
            input_data=input_data,
            risk_assessment=risk_assessment,
            detector_results=detector_results,
            profile=profile,
            total_latency_ms=total_latency_ms,
            evidence_graph=updated_graph,
            compounding_risk=compounding_risk,
        )

        return decision_result
