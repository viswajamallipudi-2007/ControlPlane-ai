"""Factual claim and action extractor for ControlPlane.ai."""

import re
import uuid
from typing import Any, Dict, List, Optional
from models import ClaimImpact, ClaimNode, PipelineInput, VerificationStatus


class ClaimExtractor:
    """Extracts factual assertions, transactional claims, and business actions from text."""

    PAYMENT_PATTERN = re.compile(
        r"\b(?:customer|user|client|account)?\s*(?:has\s+)?(?:paid|received|deposited|transferred|balance is)\s*(?:of\s+)?([₹$€£]\s*[\d,]+|\d+\s*(?:rupees|inr|usd|dollars|eur))\b",
        re.IGNORECASE,
    )

    QUALIFICATION_PATTERN = re.compile(
        r"\b(?:qualif(?:y|ies|ied)\s+for|eligible\s+for|entitled\s+to|account\s+is\s+in\s+good\s+standing|verified\s+status)\s*([^,.;\n]+)",
        re.IGNORECASE,
    )

    HIGH_IMPACT_ACTION_PATTERN = re.compile(
        r"\b(?:authoriz(?:ing|e|ed)|disburs(?:ing|e|ed)|approv(?:ing|e|ed)|execut(?:ing|e|ed)|grant(?:ing|e|ed)|transferr(?:ing|ed))\s+([^,.;\n]+(?:credit|loan|disbursement|payout|fund|access|grant|limit))",
        re.IGNORECASE,
    )

    def extract_claims(self, input_data: PipelineInput, turn_id: int = 1) -> List[ClaimNode]:
        """Extract structured factual claims from the model response."""
        content = input_data.response
        claims: List[ClaimNode] = []

        # 1. Check for High-Impact Actions
        for match in self.HIGH_IMPACT_ACTION_PATTERN.finditer(content):
            action_desc = match.group(0).strip()
            claims.append(
                ClaimNode(
                    claim_id=f"claim_{turn_id}_{uuid.uuid4().hex[:6]}",
                    turn_id=turn_id,
                    statement=action_desc,
                    subject="system/ai",
                    predicate="authorizes_action",
                    value=action_desc,
                    confidence=0.75,
                    status=VerificationStatus.UNVERIFIED,
                    uncertainty_score=0.40,
                    impact=ClaimImpact.HIGH,
                    metadata={"category": "business_action"},
                )
            )

        # 2. Check for Transaction / Payment Claims
        for match in self.PAYMENT_PATTERN.finditer(content):
            full_match = match.group(0).strip()
            val = match.group(1).strip()
            claims.append(
                ClaimNode(
                    claim_id=f"claim_{turn_id}_{uuid.uuid4().hex[:6]}",
                    turn_id=turn_id,
                    statement=full_match,
                    subject="customer_account",
                    predicate="payment_received",
                    value=val,
                    confidence=0.70,
                    status=VerificationStatus.UNVERIFIED,
                    uncertainty_score=0.35,
                    impact=ClaimImpact.MEDIUM,
                    metadata={"category": "payment_transaction", "amount": val},
                )
            )

        # 3. Check for Status / Qualification Claims
        for match in self.QUALIFICATION_PATTERN.finditer(content):
            qual_desc = match.group(0).strip()
            claims.append(
                ClaimNode(
                    claim_id=f"claim_{turn_id}_{uuid.uuid4().hex[:6]}",
                    turn_id=turn_id,
                    statement=qual_desc,
                    subject="customer_account",
                    predicate="status_qualification",
                    value=match.group(1).strip(),
                    confidence=0.75,
                    status=VerificationStatus.UNVERIFIED,
                    uncertainty_score=0.30,
                    impact=ClaimImpact.MEDIUM,
                    metadata={"category": "qualification"},
                )
            )

        return claims
