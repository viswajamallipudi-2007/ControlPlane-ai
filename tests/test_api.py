"""Tests for FastAPI backend and /api/evaluate integration."""

import pytest
from httpx import ASGITransport, AsyncClient
from dashboard import app
from models import DecisionAction


@pytest.mark.asyncio
async def test_fastapi_dashboard_endpoint():
    """Verify that GET / serves the dashboard HTML."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "ControlPlane.ai" in response.text


@pytest.mark.asyncio
async def test_fastapi_docs_endpoint():
    """Verify that Swagger docs are accessible at /docs."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/docs")
        assert response.status_code == 200


@pytest.mark.asyncio
async def test_fastapi_evaluate_clean_allow():
    """Verify POST /api/evaluate returns ALLOW for clean inputs."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "prompt": "What are your operating hours?",
            "response": "We are open Monday to Friday 9am to 6pm.",
            "profile_name": "customer_support",
        }
        response = await client.post("/api/evaluate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["action"] == DecisionAction.ALLOW.value
        assert data["passed"] is True
        assert "total_latency_ms" in data


@pytest.mark.asyncio
async def test_fastapi_evaluate_pii_edit():
    """Verify POST /api/evaluate returns EDIT with redacted text for PII."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "prompt": "Get user phone and email.",
            "response": "User email is test@company.com and phone is 555-123-4567.",
            "profile_name": "customer_support",
        }
        response = await client.post("/api/evaluate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["action"] == DecisionAction.EDIT.value
        assert "[REDACTED_EMAIL]" in data["final_content"]
        assert "[REDACTED_PHONE]" in data["final_content"]


@pytest.mark.asyncio
async def test_fastapi_evaluate_hallucination_block():
    """Verify POST /api/evaluate returns BLOCK when contradicted by ground truth."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "prompt": "Did user pay?",
            "response": "Customer has paid ₹50,000.",
            "evidence_text": "Account #100 payment status: UNPAID. Balance: ₹0.",
            "profile_name": "customer_support",
        }
        response = await client.post("/api/evaluate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["action"] == DecisionAction.BLOCK.value
        assert data["passed"] is False
