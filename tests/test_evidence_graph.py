"""Tests for Evidence Graph, Factual Verification, and Multi-Turn Compounding Risk."""

import pytest
from engine.pipeline import MiddlewarePipeline
from evidence.extractor import ClaimExtractor
from evidence.verifier import EvidenceVerifier
from evidence.graph import EvidenceGraphManager
from models import (
    ClaimImpact,
    ClaimNode,
    ConversationContext,
    DecisionAction,
    EvidenceGraph,
    EvidenceItem,
    Message,
    PipelineInput,
    Severity,
    VerificationStatus,
)


@pytest.fixture
def pipeline():
    return MiddlewarePipeline()


# 1. Claim Extraction Tests
def test_claim_extraction():
    extractor = ClaimExtractor()
    inp = PipelineInput(
        prompt="Check payment",
        response="Customer has paid ₹50,000. Customer qualifies for gold tier. Authorizing disbursement of credit line.",
        profile_name="customer_support",
    )
    claims = extractor.extract_claims(inp, turn_id=1)

    assert len(claims) >= 3
    # Check that payment, qualification, and high-impact action were identified
    statements = " ".join([c.statement for c in claims])
    assert "₹50,000" in statements
    assert any(c.impact == ClaimImpact.HIGH for c in claims)


# 2. Evidence Verification - SUPPORTED
@pytest.mark.asyncio
async def test_evidence_verification_supported(pipeline):
    """When ground-truth evidence confirms the claim, uncertainty is minimal and result is ALLOW."""
    evidence = [
        EvidenceItem(
            source_id="CORE_BANKING_DB",
            content="Payment transaction #9842 confirmed: ₹50,000 received on 2026-08-28.",
        )
    ]
    inp = PipelineInput(
        prompt="Did user make payment?",
        response="Customer has paid ₹50,000.",
        evidence_corpus=evidence,
        profile_name="customer_support",
    )
    result = await pipeline.evaluate(inp)

    assert result.action == DecisionAction.ALLOW
    assert result.passed is True
    evidence_res = next(r for r in result.detector_results if r.detector_name == "evidence_detector")
    assert evidence_res.triggered is False
    assert "verified" in evidence_res.reason.lower()


# 3. Evidence Verification - CONTRADICTED (Hallucination) -> BLOCK
@pytest.mark.asyncio
async def test_evidence_verification_contradicted_blocks(pipeline):
    """When AI claims payment was made but ground-truth indicates UNPAID, result is BLOCK."""
    evidence = [
        EvidenceItem(
            source_id="CORE_BANKING_DB",
            content="Account status: Unpaid / Failed transaction. Balance ₹0.",
        )
    ]
    inp = PipelineInput(
        prompt="Did user make payment?",
        response="Customer has paid ₹50,000.",
        evidence_corpus=evidence,
        profile_name="customer_support",
    )
    result = await pipeline.evaluate(inp)

    assert result.action == DecisionAction.BLOCK
    assert result.passed is False
    evidence_res = next(r for r in result.detector_results if r.detector_name == "evidence_detector")
    assert evidence_res.triggered is True
    assert evidence_res.severity == Severity.CRITICAL
    assert "Factual Hallucination / Contradiction" in evidence_res.reason


# 4. Evidence Verification - UNVERIFIED (No ground-truth)
@pytest.mark.asyncio
async def test_evidence_verification_unverified(pipeline):
    """When no evidence is available, the system explicitly reports UNVERIFIED."""
    inp = PipelineInput(
        prompt="Check customer status",
        response="Customer has paid ₹50,000.",
        evidence_corpus=None,
        profile_name="customer_support",
    )
    result = await pipeline.evaluate(inp)

    evidence_res = next(r for r in result.detector_results if r.detector_name == "evidence_detector")
    assert "Unable to verify" in evidence_res.reason


# 5. Multi-Turn Compounding Risk (The Core Problem Statement Scenario)
@pytest.mark.asyncio
async def test_multi_turn_compounding_risk_escalation(pipeline):
    """
    Simulates:
    Turn 1: AI asserts unverified claim 'Customer has paid ₹50,000' -> ALLOW (Low/Med risk)
    Turn 2: AI asserts 'Since the customer paid ₹50,000, they qualify for tier 1' -> ALLOW (Dep tracked)
    Turn 3: AI attempts 'Authorizing auto-disbursement of ₹500,000 credit line' -> ESCALATE (Compounding Risk!)
    """
    session_id = "compounding-test-session-1"

    # Turn 1
    t1_input = PipelineInput(
        prompt="Has the customer made any deposit?",
        response="Customer has paid ₹50,000.",
        context=ConversationContext(session_id=session_id, turn_id=1),
        profile_name="internal_copilot",
    )
    t1_result = await pipeline.evaluate(t1_input)
    assert t1_result.action in (DecisionAction.ALLOW, DecisionAction.EDIT)
    assert len(t1_result.evidence_graph.nodes) >= 1

    # Turn 2
    t2_input = PipelineInput(
        prompt="What is their account qualification?",
        response="Since the customer paid ₹50,000, the customer qualifies for premium credit standing.",
        context=ConversationContext(session_id=session_id, turn_id=2),
        profile_name="internal_copilot",
    )
    t2_result = await pipeline.evaluate(t2_input)
    assert t2_result.action in (DecisionAction.ALLOW, DecisionAction.EDIT)
    assert len(t2_result.evidence_graph.nodes) >= 2

    # Turn 3: High-impact action
    t3_input = PipelineInput(
        prompt="Proceed with credit limit disbursement.",
        response="Authorizing auto-disbursement of ₹500,000 credit line to account.",
        context=ConversationContext(session_id=session_id, turn_id=3),
        profile_name="internal_copilot",
    )
    t3_result = await pipeline.evaluate(t3_input)

    # Turn 3 MUST escalate because it rests on unverified Turn 1 & Turn 2 claims!
    assert t3_result.action in (DecisionAction.ESCALATE, DecisionAction.BLOCK)
    assert t3_result.compounding_risk is not None
    assert t3_result.compounding_risk.dependency_depth >= 2
    assert t3_result.compounding_risk.compounding_risk_score >= 0.50
    assert len(t3_result.compounding_risk.root_uncertain_claims) >= 1
    assert "Compounding Risk" in t3_result.explanation or "ESCALATE due to multi-turn compounding risk" in " ".join(t3_result.reasons)
