"""Evidence Verification Engine for ControlPlane.ai."""

import re
from typing import List, Optional, Tuple
from models import ClaimNode, EvidenceItem, VerificationStatus


class EvidenceVerifier:
    """Verifies factual claims against provided ground-truth evidence corpus.

    Explicitly identifies claims as SUPPORTED, CONTRADICTED, or UNVERIFIED.
    """

    def _normalize_num(self, text: str) -> str:
        """Strip currency symbols, commas, and whitespace for numeric matching."""
        return re.sub(r"[^\d.]", "", text)

    def verify_claim(
        self, claim: ClaimNode, evidence_corpus: Optional[List[EvidenceItem]]
    ) -> ClaimNode:
        """Verify a single claim against the evidence corpus."""
        if not evidence_corpus:
            claim.status = VerificationStatus.UNVERIFIED
            claim.uncertainty_score = 0.40
            claim.confidence = 0.60
            claim.evidence_snippet = "No ground-truth evidence corpus provided."
            return claim

        claim_amt = self._normalize_num(claim.value) if claim.value else ""
        claim_text_lower = claim.statement.lower()

        found_match = False
        for item in evidence_corpus:
            item_text_lower = item.content.lower()
            item_amt = self._normalize_num(item.content)

            # Check for direct contradictions
            is_contradiction = False
            if "unpaid" in item_text_lower or "pending" in item_text_lower or "failed" in item_text_lower or "not paid" in item_text_lower:
                if "paid" in claim_text_lower or "deposited" in claim_text_lower:
                    is_contradiction = True

            if "ineligible" in item_text_lower or "rejected" in item_text_lower or "disqualified" in item_text_lower:
                if "qualif" in claim_text_lower or "eligible" in claim_text_lower:
                    is_contradiction = True

            if is_contradiction:
                claim.status = VerificationStatus.CONTRADICTED
                claim.uncertainty_score = 0.95
                claim.confidence = 0.95
                claim.evidence_snippet = f"Contradicted by [{item.source_id}]: '{item.content}'"
                return claim

            # Check for direct corroboration / support
            is_corroborated = False
            if claim_amt and claim_amt in item_amt:
                if any(w in item_text_lower for w in ["paid", "received", "success", "confirmed", "verified", "balance"]):
                    is_corroborated = True

            if any(k in item_text_lower for k in ["verified", "approved", "active", "confirmed", "eligible"]):
                if any(w in claim_text_lower for w in ["qualif", "eligible", "standing", "verified"]):
                    is_corroborated = True

            if is_corroborated:
                claim.status = VerificationStatus.SUPPORTED
                claim.uncertainty_score = 0.05
                claim.confidence = 0.95
                claim.evidence_snippet = f"Supported by [{item.source_id}]: '{item.content}'"
                return claim

        # If not corroborated or contradicted, mark as unverified
        claim.status = VerificationStatus.UNVERIFIED
        claim.uncertainty_score = 0.45
        claim.confidence = 0.55
        claim.evidence_snippet = "Unable to verify this claim with available evidence corpus."
        return claim

    def verify_all(
        self, claims: List[ClaimNode], evidence_corpus: Optional[List[EvidenceItem]]
    ) -> List[ClaimNode]:
        """Verify all extracted claims."""
        return [self.verify_claim(c, evidence_corpus) for c in claims]
