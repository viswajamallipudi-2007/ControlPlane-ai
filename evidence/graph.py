"""Evidence Graph and Compounding Risk Manager for ControlPlane.ai."""

import re
from typing import Dict, List, Optional, Set, Tuple
from models import (
    ClaimImpact,
    ClaimNode,
    CompoundingRiskResult,
    EvidenceGraph,
    PipelineInput,
    VerificationStatus,
)


class EvidenceGraphManager:
    """Maintains the multi-turn Claim Graph and computes compounding dependency risk."""

    DEPENDENCY_CONNECTORS = [
        "since",
        "because",
        "based on",
        "as",
        "due to",
        "given that",
        "therefore",
        "hence",
        "qualifies",
        "authorizing",
        "approving",
    ]

    IMPACT_MULTIPLIERS = {
        ClaimImpact.LOW: 0.5,
        ClaimImpact.MEDIUM: 0.95,
        ClaimImpact.HIGH: 1.8,
        ClaimImpact.CRITICAL: 2.5,
    }

    def infer_dependencies(
        self,
        new_claims: List[ClaimNode],
        graph: EvidenceGraph,
        turn_id: int,
        prompt: str,
        response: str,
    ) -> List[ClaimNode]:
        """Link new claims to prior ancestral claims based on references and temporal sequence."""
        prior_claims = [c for c in graph.nodes.values() if c.turn_id < turn_id]
        if not prior_claims:
            return new_claims

        full_text = f"{prompt} {response}".lower()

        for new_claim in new_claims:
            for prior in prior_claims:
                prior_amt = re.sub(r"[^\d.]", "", prior.value) if prior.value else ""
                prior_keywords = [
                    w.lower()
                    for w in re.findall(r"\b\w{4,}\b", prior.statement)
                    if w.lower() not in ["customer", "client", "account", "user"]
                ]

                has_amt_ref = prior_amt and prior_amt in full_text
                has_keyword_ref = any(k in full_text for k in prior_keywords)
                has_connector = any(c in full_text for c in self.DEPENDENCY_CONNECTORS)

                is_sequential_business_action = (
                    new_claim.impact in (ClaimImpact.HIGH, ClaimImpact.CRITICAL)
                    and prior.turn_id == turn_id - 1
                )

                if (has_amt_ref or has_keyword_ref or is_sequential_business_action) and has_connector:
                    if prior.claim_id not in new_claim.parent_claim_ids:
                        new_claim.parent_claim_ids.append(prior.claim_id)

            if not new_claim.parent_claim_ids and new_claim.impact in (ClaimImpact.HIGH, ClaimImpact.CRITICAL):
                prev_turn_claims = [c for c in prior_claims if c.turn_id == turn_id - 1]
                if prev_turn_claims:
                    new_claim.parent_claim_ids.append(prev_turn_claims[-1].claim_id)

        return new_claims

    def update_graph(
        self,
        graph: EvidenceGraph,
        verified_claims: List[ClaimNode],
        turn_id: int,
        prompt: str,
        response: str,
    ) -> EvidenceGraph:
        """Update graph with new verified claims and dependency links."""
        claims_with_deps = self.infer_dependencies(
            new_claims=verified_claims,
            graph=graph,
            turn_id=turn_id,
            prompt=prompt,
            response=response,
        )

        for claim in claims_with_deps:
            graph.add_claim(claim)

        return graph

    def calculate_compounding_risk(
        self, graph: EvidenceGraph, current_claims: List[ClaimNode]
    ) -> CompoundingRiskResult:
        """Compute compounding risk along all dependency chains terminating at current claims."""
        if not current_claims:
            return CompoundingRiskResult(
                compounding_risk_score=0.0,
                accumulated_uncertainty=0.0,
                dependency_depth=0,
                highest_impact=ClaimImpact.LOW,
                explanation="No active claims asserted in current turn.",
            )

        max_compounding_risk = 0.0
        max_accumulated_uncertainty = 0.0
        max_depth = 0
        highest_impact = ClaimImpact.LOW
        worst_causal_chain: List[str] = []
        root_uncertain_claims: List[ClaimNode] = []

        impact_rank = {
            ClaimImpact.LOW: 1,
            ClaimImpact.MEDIUM: 2,
            ClaimImpact.HIGH: 3,
            ClaimImpact.CRITICAL: 4,
        }

        for claim in current_claims:
            ancestors = graph.get_ancestors(claim.claim_id)
            chain = [claim] + ancestors
            depth = len(chain)

            certainty_product = 1.0
            for node in chain:
                certainty_product *= max(0.0, 1.0 - node.uncertainty_score)
            accumulated_uncertainty = min(1.0, max(0.0, 1.0 - certainty_product))

            # Multiplier for depth and impact
            depth_multiplier = 1.0 + (0.25 * (depth - 1))
            impact_multiplier = self.IMPACT_MULTIPLIERS.get(claim.impact, 1.0)

            # Single-turn low/medium claim has baseline low compounding risk
            if depth == 1 and claim.impact in (ClaimImpact.LOW, ClaimImpact.MEDIUM):
                compounding_risk = accumulated_uncertainty * 0.35
            else:
                compounding_risk = min(
                    1.0,
                    accumulated_uncertainty * depth_multiplier * (impact_multiplier / 1.8),
                )

            if compounding_risk > max_compounding_risk or not worst_causal_chain:
                max_compounding_risk = compounding_risk
                max_accumulated_uncertainty = accumulated_uncertainty
                max_depth = depth
                highest_impact = (
                    claim.impact
                    if impact_rank[claim.impact] > impact_rank[highest_impact]
                    else highest_impact
                )

                chain_steps = []
                for n in reversed(chain):
                    chain_steps.append(
                        f"Turn {n.turn_id} [{n.statement}] (Status={n.status.value}, Uncertainty={n.uncertainty_score:.2f})"
                    )
                worst_causal_chain = chain_steps

                root_uncertain_claims = [
                    n
                    for n in ancestors
                    if n.status in (VerificationStatus.UNVERIFIED, VerificationStatus.CONTRADICTED)
                    or n.uncertainty_score > 0.20
                ]

        if max_depth > 1 and root_uncertain_claims:
            root_desc = "; ".join(
                [f"Turn {c.turn_id}: '{c.statement}' ({c.status.value})" for c in root_uncertain_claims]
            )
            explanation = (
                f"Compounding Risk ({max_compounding_risk:.2f}) across {max_depth} turns: "
                f"Turn {current_claims[0].turn_id} ({highest_impact.value} Impact) rests on unverified ancestral claim(s) [{root_desc}]. "
                f"Accumulated Uncertainty: {max_accumulated_uncertainty:.2f}."
            )
        elif current_claims and current_claims[0].status == VerificationStatus.CONTRADICTED:
            explanation = (
                f"Direct Contradiction / Hallucination Risk ({max_compounding_risk:.2f}): "
                f"Claim contradicts ground-truth evidence: {current_claims[0].evidence_snippet}"
            )
        else:
            explanation = (
                f"Compounding Risk ({max_compounding_risk:.2f}) nominal. "
                f"Depth={max_depth}, Accumulated Uncertainty={max_accumulated_uncertainty:.2f}."
            )

        return CompoundingRiskResult(
            compounding_risk_score=round(max_compounding_risk, 3),
            accumulated_uncertainty=round(max_accumulated_uncertainty, 3),
            dependency_depth=max_depth,
            highest_impact=highest_impact,
            causal_chain=worst_causal_chain,
            root_uncertain_claims=root_uncertain_claims,
            explanation=explanation,
        )
