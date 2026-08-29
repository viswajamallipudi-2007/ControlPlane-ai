"""Data models for ControlPlane.ai Responsible AI Middleware Pipeline.

Defines all core schemas, enums, contexts, detector outputs, evidence graphs, and decision results.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class Severity(str, Enum):
    """Severity levels for detected risks."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class DecisionAction(str, Enum):
    """Decision outcomes produced by the pipeline."""

    ALLOW = "ALLOW"
    EDIT = "EDIT"
    ESCALATE = "ESCALATE"
    BLOCK = "BLOCK"


class DetectorType(str, Enum):
    """Supported detector categories."""

    PII = "pii"
    POLICY = "policy"
    SAFETY = "safety"
    COST = "cost"
    EVIDENCE = "evidence"
    CUSTOM = "custom"


class VerificationStatus(str, Enum):
    """Status of a factual claim when verified against evidence."""

    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNVERIFIED = "UNVERIFIED"


class ClaimImpact(str, Enum):
    """Business impact of an asserted claim or action."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class EvidenceItem(BaseModel):
    """A verified fact or document excerpt provided as ground-truth evidence."""

    source_id: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ClaimNode(BaseModel):
    """A factual claim or action asserted in a multi-turn conversation."""

    claim_id: str
    turn_id: int
    statement: str
    subject: str = ""
    predicate: str = ""
    value: str = ""
    confidence: float = Field(ge=0.0, le=1.0, default=0.70)
    status: VerificationStatus = VerificationStatus.UNVERIFIED
    uncertainty_score: float = Field(ge=0.0, le=1.0, default=0.30)
    parent_claim_ids: List[str] = Field(default_factory=list)
    impact: ClaimImpact = ClaimImpact.LOW
    evidence_snippet: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EvidenceGraph(BaseModel):
    """Directed Acyclic Graph (DAG) tracking claims, dependencies, and uncertainties across turns."""

    session_id: str = "default_session"
    nodes: Dict[str, ClaimNode] = Field(default_factory=dict)

    def add_claim(self, node: ClaimNode) -> None:
        """Add or update a claim in the graph."""
        self.nodes[node.claim_id] = node

    def get_ancestors(self, claim_id: str) -> List[ClaimNode]:
        """Traverse graph upwards to find all ancestor claims that claim_id depends on."""
        ancestors: List[ClaimNode] = []
        visited = set()
        queue = list(self.nodes.get(claim_id, ClaimNode(claim_id=claim_id, turn_id=0, statement="")).parent_claim_ids)

        while queue:
            parent_id = queue.pop(0)
            if parent_id not in visited and parent_id in self.nodes:
                visited.add(parent_id)
                parent_node = self.nodes[parent_id]
                ancestors.append(parent_node)
                queue.extend(parent_node.parent_claim_ids)

        return ancestors


class CompoundingRiskResult(BaseModel):
    """Risk calculation resulting from multi-turn dependency graph traversal."""

    compounding_risk_score: float = Field(ge=0.0, le=1.0, default=0.0)
    accumulated_uncertainty: float = Field(ge=0.0, le=1.0, default=0.0)
    dependency_depth: int = 0
    highest_impact: ClaimImpact = ClaimImpact.LOW
    causal_chain: List[str] = Field(default_factory=list)
    root_uncertain_claims: List[ClaimNode] = Field(default_factory=list)
    explanation: str = ""


class DetectorResult(BaseModel):
    """Result returned by an individual detector."""

    detector_name: str
    triggered: bool
    risk_score: float = Field(ge=0.0, le=1.0, description="Risk level between 0.0 and 1.0")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in detection")
    severity: Severity = Severity.LOW
    reason: str
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RiskProfile(BaseModel):
    """Configuration defining risk tolerance, thresholds, and latency limits."""

    name: str
    description: str
    weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "pii": 0.25,
            "policy": 0.20,
            "safety": 0.25,
            "cost": 0.10,
            "evidence": 0.20,
        }
    )
    thresholds: Dict[str, float] = Field(
        default_factory=lambda: {
            "allow_threshold": 0.25,
            "escalate_threshold": 0.50,
            "block_threshold": 0.75,
        }
    )
    edit_allowed: bool = True
    max_acceptable_latency_ms: float = 150.0
    business_impact_multiplier: float = 1.0
    strict_blocking_categories: List[str] = Field(default_factory=list)


class Message(BaseModel):
    """A single turn in a multi-turn conversation."""

    role: str = Field(description="'user', 'assistant', or 'system'")
    content: str
    timestamp: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ConversationContext(BaseModel):
    """Multi-turn foundation context passed to pipeline checkers."""

    session_id: str = "default_session"
    turn_id: int = 1
    user_id: Optional[str] = None
    history: List[Message] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class PipelineInput(BaseModel):
    """Input payload to be evaluated by the ControlPlane middleware pipeline."""

    prompt: str
    response: str
    context: Optional[ConversationContext] = None
    profile_name: str = "customer_support"
    evidence_corpus: Optional[List[EvidenceItem]] = None
    session_graph: Optional[EvidenceGraph] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RiskAssessment(BaseModel):
    """Output from the centralized risk engine."""

    aggregated_risk_score: float = Field(ge=0.0, le=1.0)
    category_scores: Dict[str, float] = Field(default_factory=dict)
    top_risk_factors: List[str] = Field(default_factory=list)
    critical_flag: bool = False
    compounding_risk: Optional[CompoundingRiskResult] = None
    explainability_summary: str = ""


class DecisionResult(BaseModel):
    """Final decision output produced by the decision engine."""

    action: DecisionAction
    final_content: str
    risk_score: float
    confidence: float
    detector_results: List[DetectorResult]
    reasons: List[str]
    explanation: str
    total_latency_ms: float
    profile_used: str
    passed: bool
    evidence_graph: Optional[EvidenceGraph] = None
    compounding_risk: Optional[CompoundingRiskResult] = None
