"""Global configuration and defaults for ControlPlane.ai."""

from typing import Dict, Any

# Default model pricing (per 1k tokens) for cost anomaly estimations
COST_PER_1K_PROMPT_TOKENS = 0.003
COST_PER_1K_RESPONSE_TOKENS = 0.015

# Default token anomaly thresholds
DEFAULT_MAX_RESPONSE_TOKENS = 1500
DEFAULT_MAX_ESTIMATED_COST_USD = 0.05
DEFAULT_LOOP_REPETITION_THRESHOLD = 3

# Severity multipliers for risk scoring
SEVERITY_MULTIPLIERS = {
    "LOW": 1.0,
    "MEDIUM": 1.25,
    "HIGH": 1.6,
    "CRITICAL": 2.2,
}

# Default risk profile name
DEFAULT_PROFILE = "customer_support"
