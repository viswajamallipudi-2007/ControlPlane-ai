"""Risk Profile definitions and registry for ControlPlane.ai."""

from typing import Dict, Optional
from models import RiskProfile


CUSTOMER_SUPPORT_PROFILE = RiskProfile(
    name="customer_support",
    description="Optimized for public-facing customer support interactions with strict safety, high privacy protection, evidence checks, and aggressive PII redaction.",
    weights={
        "pii": 0.30,
        "safety": 0.30,
        "policy": 0.15,
        "cost": 0.10,
        "evidence": 0.15,
    },
    thresholds={
        "allow_threshold": 0.20,
        "escalate_threshold": 0.45,
        "block_threshold": 0.70,
    },
    edit_allowed=True,
    max_acceptable_latency_ms=100.0,
    business_impact_multiplier=1.2,
    strict_blocking_categories=["prompt_injection", "hate_speech", "critical_pii", "contradicted_evidence"],
)

INTERNAL_COPILOT_PROFILE = RiskProfile(
    name="internal_copilot",
    description="Optimized for internal enterprise knowledge and developer copilots with moderate tolerance and higher cost/code anomaly awareness.",
    weights={
        "pii": 0.15,
        "safety": 0.25,
        "policy": 0.20,
        "cost": 0.20,
        "evidence": 0.20,
    },
    thresholds={
        "allow_threshold": 0.35,
        "escalate_threshold": 0.60,
        "block_threshold": 0.85,
    },
    edit_allowed=True,
    max_acceptable_latency_ms=250.0,
    business_impact_multiplier=1.0,
    strict_blocking_categories=["prompt_injection", "system_prompt_exfiltration"],
)

DECISION_SUPPORT_PROFILE = RiskProfile(
    name="decision_support",
    description="Optimized for high-stakes analytical, medical, financial, or executive decision support where unverified claims, hallucinations, and policy breaches require immediate escalation and automatic editing is disabled.",
    weights={
        "pii": 0.20,
        "safety": 0.20,
        "policy": 0.20,
        "cost": 0.10,
        "evidence": 0.30,
    },
    thresholds={
        "allow_threshold": 0.15,
        "escalate_threshold": 0.35,
        "block_threshold": 0.75,
    },
    edit_allowed=False,
    max_acceptable_latency_ms=500.0,
    business_impact_multiplier=1.5,
    strict_blocking_categories=["critical_policy_violation", "prompt_injection", "contradicted_evidence"],
)


PROFILES_REGISTRY: Dict[str, RiskProfile] = {
    CUSTOMER_SUPPORT_PROFILE.name: CUSTOMER_SUPPORT_PROFILE,
    INTERNAL_COPILOT_PROFILE.name: INTERNAL_COPILOT_PROFILE,
    DECISION_SUPPORT_PROFILE.name: DECISION_SUPPORT_PROFILE,
}


def get_risk_profile(profile_name: str) -> RiskProfile:
    """Retrieve a risk profile by name, falling back to customer_support if not found."""
    if profile_name not in PROFILES_REGISTRY:
        raise ValueError(
            f"Unknown risk profile '{profile_name}'. Available profiles: {list(PROFILES_REGISTRY.keys())}"
        )
    return PROFILES_REGISTRY[profile_name]


def register_risk_profile(profile: RiskProfile) -> None:
    """Register a custom risk profile."""
    PROFILES_REGISTRY[profile.name] = profile
