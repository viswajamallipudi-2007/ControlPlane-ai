"""Profiles module for ControlPlane.ai."""

from profiles.risk_profiles import (
    CUSTOMER_SUPPORT_PROFILE,
    INTERNAL_COPILOT_PROFILE,
    DECISION_SUPPORT_PROFILE,
    PROFILES_REGISTRY,
    get_risk_profile,
    register_risk_profile,
)

__all__ = [
    "CUSTOMER_SUPPORT_PROFILE",
    "INTERNAL_COPILOT_PROFILE",
    "DECISION_SUPPORT_PROFILE",
    "PROFILES_REGISTRY",
    "get_risk_profile",
    "register_risk_profile",
]
