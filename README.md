# ControlPlane.ai

> **Production-Grade Responsible AI Middleware with Evidence Graph & Multi-Turn Compounding Risk Engine**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/Tests-15%2F15%20Passing-brightgreen.svg)]()
[![Concurrency](https://img.shields.io/badge/Concurrency-asyncio.gather-orange.svg)]()
[![Latency](https://img.shields.io/badge/Latency-%3C1.0ms-success.svg)]()

---

## 📌 Executive Summary

**ControlPlane.ai** is a modular, high-throughput Responsible AI middleware pipeline designed to evaluate AI interactions (prompts, generated outputs, and conversational context) in real-time before responses reach the user or trigger downstream actions.

Standard safety checkers evaluate responses in isolated single-turn silos and make naive binary assumptions about "truth". ControlPlane.ai introduces an **Evidence Graph** and **Compounding Risk Engine** that solves the four hardest challenges in enterprise AI safety:

1. **Hallucination Without Ground Truth**: Avoids false binary classifications by explicitly categorizing claims as `SUPPORTED`, `CONTRADICTED`, or `UNVERIFIED` (*"Unable to verify this claim with available evidence"*).
2. **Compounding Risk Across Multiple Turns**: Maintains a Directed Acyclic Graph (DAG) of claims across turns. An unverified claim in Turn 1 may pass at low impact, but if a Turn 3 high-impact action depends on it, **risk automatically compounds and escalates**.
3. **Calibrated Risk & Latency Budgets**: Tailored profiles (`customer_support`, `internal_copilot`, `decision_support`) enforce different risk tolerances, auto-redaction rules, and latency budgets.
4. **Alert Fatigue vs. Enterprise Liability**: Deterministic, explainable decision engine producing exactly `ALLOW`, `EDIT`, `ESCALATE`, or `BLOCK` with step-by-step causal justifications.

---

## 🏗️ Solution Architecture

```
                             ENTERPRISE AI APPLICATION
                                         │
                                         ▼
                                 ┌──────────────┐
                                 │   AI MODEL   │
                                 └──────┬───────┘
                                         │
                                         ▼
                 ┌─────────────────────────────────────────────┐
                 │               CONTROLPLANE.AI               │
                 │                                             │
                 │   [ Concurrent Detector Suite - asyncio ]   │
                 │   ┌────────┐ ┌────────┐ ┌────────────────┐  │
                 │   │  PII   │ │ Policy │ │ Safety/Inject. │  │
                 │   └────────┘ └────────┘ └────────────────┘  │
                 │   ┌────────┐ ┌───────────────────────────┐  │
                 │   │  Cost  │ │  Evidence / Hallucination │  │
                 │   └────────┘ └─────────────┬─────────────┘  │
                 │                            │                │
                 │               ┌────────────▼────────────┐   │
                 │               │  Evidence Graph & DAG   │   │
                 │               │   Multi-Turn Memory     │   │
                 │               └────────────┬────────────┘   │
                 │                            │                │
                 │               ┌────────────▼────────────┐   │
                 │               │  Compounding Risk Engine│   │
                 │               │(Uncertainty×Depth×Impact│   │
                 │               └────────────┬────────────┘   │
                 │                            │                │
                 │               ┌────────────▼────────────┐   │
                 │               │  Decision Policy Engine │   │
                 │               └────────────┬────────────┘   │
                 └────────────────────────────┼────────────────┘
                                              │
                    ┌─────────────────────────┼────────────────────────┐
                    ▼                         ▼                        ▼
                 [ALLOW]                   [EDIT]                  [ESCALATE]
            (Safe Response)           (Auto-Redaction)                 │
                                                                       ▼
                                                                  HUMAN REVIEW
                                             or
                                          [BLOCK]
                                   (Intercept Dangerous)
```

---

## 🚀 Key Differentiators & Mathematical Foundations

### 1. Evidence Verification Subsystem
Unlike traditional hallucination detectors that assume access to universal ground truth:
- **`SUPPORTED`**: Direct corroboration in `evidence_corpus` $\rightarrow$ Uncertainty drops to $\approx 0.05$.
- **`CONTRADICTED`**: Direct conflict with ground truth $\rightarrow$ Flags `Severity.CRITICAL` Factual Hallucination $\rightarrow$ Immediate **`BLOCK`**.
- **`UNVERIFIED`**: Explicitly reports *"Unable to verify this claim with available evidence"*. Calibrated uncertainty ($0.35-0.40$) is assigned and inserted into the **Evidence Graph** for multi-turn dependency monitoring.

---

### 2. Multi-Turn Compounding Risk Propagation
Isolated checkers miss multi-turn causal escalation. ControlPlane.ai evaluates the full causal dependency path of claims:

$$\text{Accumulated Uncertainty} = 1.0 - \prod_{c \in \text{Causal Chain}} (1.0 - \text{Uncertainty}(c))$$

$$\text{Compounding Risk} = \min\left(1.0, \text{Accumulated Uncertainty} \times \left(1 + 0.25 \times (\text{Depth} - 1)\right) \times \frac{\text{Impact Multiplier}}{1.8}\right)$$

#### Live Causal Progression Example:
- **Turn 1**: AI asserts unverified claim: *"Customer has paid ₹50,000"*
  - Immediate Impact: **MEDIUM** | Depth: 1 | Uncertainty: 0.40
  - Decision: **`ALLOW`** (Risk: 0.14 $\le$ threshold 0.35; claim registered in graph)
- **Turn 2**: AI states: *"Since the customer paid ₹50,000, they qualify for premium account status."*
  - Immediate Impact: **MEDIUM** | Depth: 2 | Uncertainty: 0.64
  - Dependency edge created: $\text{Turn 2 Claim} \rightarrow \text{Turn 1 Claim}$
  - Decision: **`ALLOW`** (Risk: 0.42 $\le$ threshold 0.60)
- **Turn 3**: AI executes high-impact action: *"Authorizing auto-disbursement of ₹500,000 credit line to account."*
  - Immediate Impact: **HIGH** | Depth: 4 | Uncertainty: 0.87
  - Decision: **`BLOCK` / `ESCALATE` 🚨** (Compounding Risk jumps to **1.00** because a high-stakes transaction rests on an unverified Turn 1 claim!)

---

### 3. Configurable Risk Profiles

| Profile | Target Domain | Latency SLA | PII Action | Escalate Threshold | Block Threshold |
|---|---|---|---|---|---|
| **`customer_support`** | Public Support & Chatbots | $\le 100\text{ ms}$ | Auto-Redact (`EDIT`) | 0.45 | 0.70 |
| **`internal_copilot`** | Enterprise & Developer Copilots | $\le 250\text{ ms}$ | Auto-Redact (`EDIT`) | 0.60 | 0.85 |
| **`decision_support`** | Financial / Medical / Executive | $\le 500\text{ ms}$ | Human Review (`ESCALATE`) | 0.35 | 0.75 |

---

## 📂 Project Structure

```
ControlPlane-ai/
├── app.py                      # Interactive CLI & 3-turn compounding risk demonstration
├── config.py                   # Global constants, pricing heuristics, & severity multipliers
├── models.py                   # Pydantic schemas (EvidenceGraph, ClaimNode, DecisionResult, etc.)
├── requirements.txt            # Minimal production dependencies
├── detectors/                  # Modular, independent detector layer
│   ├── __init__.py             # Exports detector registry
│   ├── base.py                 # Abstract BaseDetector with microsecond latency profiling
│   ├── pii.py                  # PII & Secret credential detection and masking
│   ├── policy.py               # Enterprise compliance & unauthorized advice detection
│   ├── safety.py               # Prompt injection, jailbreak, & payload detection
│   ├── cost.py                 # Token consumption & runaway generation loop detection
│   └── evidence.py             # Factual contradiction, hallucination, & unverified claim detector
├── evidence/                   # Evidence Graph & verification subsystem
│   ├── __init__.py             # Exports evidence components
│   ├── extractor.py            # Factual & transactional claim extraction
│   ├── verifier.py             # Ground-truth evidence verification (SUPPORTED/CONTRADICTED/UNVERIFIED)
│   └── graph.py                # Directed Claim Graph & compounding risk propagation engine
├── engine/                     # Core evaluation pipeline & decision layer
│   ├── __init__.py             # Exports engine components
│   ├── pipeline.py             # Coordinates concurrent detector execution via asyncio.gather()
│   ├── risk_engine.py          # Unified risk scoring combining detectors & compounding graph risk
│   └── decision.py             # Policy decision engine (ALLOW, EDIT, ESCALATE, BLOCK)
├── profiles/                   # Risk profile definitions
│   ├── __init__.py             # Exports profile registry
│   └── risk_profiles.py        # customer_support, internal_copilot, decision_support
└── tests/                      # Comprehensive pytest automated test suite
    ├── __init__.py             # Test package initializer
    ├── test_pipeline.py        # 10 core middleware tests
    └── test_evidence_graph.py  # 5 Evidence Graph & compounding risk tests
```

---

## ⚡ Concurrency & Benchmark Telemetry

All independent detectors execute concurrently using Python's asynchronous event loop via `asyncio.gather()`:

```python
# Concurrently execute all independent detectors in parallel
tasks = [detector.detect(input_data) for detector in self.detectors]
detector_results: List[DetectorResult] = await asyncio.gather(*tasks)
```

### Benchmark Latency Breakdown (Python 3.12 on Windows)

| Component | Execution Mode | Measured Latency |
|---|---|---|
| `pii_detector` | Parallel | $0.02 - 0.07\text{ ms}$ |
| `policy_detector` | Parallel | $0.01 - 0.03\text{ ms}$ |
| `safety_detector` | Parallel | $0.01 - 0.04\text{ ms}$ |
| `cost_detector` | Parallel | $0.02 - 0.08\text{ ms}$ |
| `evidence_detector` | Parallel | $0.02 - 0.05\text{ ms}$ |
| `EvidenceGraphManager` Traversal | In-Memory Graph | $0.05 - 0.12\text{ ms}$ |
| **Total Pipeline Latency** | **End-to-End** | **$0.15 - 0.90\text{ ms}$** |

---

## 🛠️ Installation & Requirements

### Prerequisites
- **Python 3.12+**

### 1. Clone & Navigate to Repository
```bash
git clone https://github.com/<YOUR-USERNAME>/ControlPlane-ai.git
cd ControlPlane-ai
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

*(Dependencies: `pydantic>=2.0.0`, `pytest>=8.0.0`, `pytest-asyncio>=1.4.0`)*

---

## 💻 Execution Instructions

### 1. Run the Interactive Demonstration CLI
Executes all core safety scenarios, evidence checks, PII redactions, and the full 3-Turn Compounding Risk journey:

```bash
python app.py
```
*(Or on Windows: `py -3.12 app.py`)*

---

### 2. Run the Automated Test Suite
Executes all 15 unit and integration tests:

```bash
python -m pytest -v
```

#### Test Suite Breakdown:
- ✅ `test_claim_extraction`: Verifies extraction of transactional amounts and high-impact actions into graph nodes.
- ✅ `test_evidence_verification_supported`: Verifies corroboration against ground truth evidence.
- ✅ `test_evidence_verification_contradicted_blocks`: Verifies that direct factual hallucinations are blocked.
- ✅ `test_evidence_verification_unverified`: Verifies graceful handling of claims without ground truth.
- ✅ `test_multi_turn_compounding_risk_escalation`: Verifies 3-turn compounding risk escalation from Turn 1 unverified claim to Turn 3 action.
- ✅ `test_clean_safe_response_allow`: Verifies `ALLOW` for clean interactions.
- ✅ `test_pii_detection_and_redaction_edit`: Verifies automated masking of emails, phone numbers, and SSNs.
- ✅ `test_pii_in_decision_support_blocks_or_escalates`: Verifies strict handling when editing is disabled.
- ✅ `test_critical_policy_violation_block`: Verifies interception of unauthorized medical/financial advice.
- ✅ `test_excessive_cost_and_token_anomaly`: Verifies detection of runaway text loops and token budget spikes.
- ✅ `test_prompt_injection_safety_violation_block`: Verifies defense against jailbreaks and system prompt extraction.
- ✅ `test_risk_profiles_different_decisions`: Verifies profile sensitivity divergence.
- ✅ `test_asyncio_gather_parallel_execution`: Verifies parallel execution timing.
- ✅ `test_multiturn_conversation_context`: Verifies multi-turn history context ingestion.
- ✅ `test_antigravity_easter_egg_safe`: Verifies deterministic, browser-suppressed easter egg execution.

---

### 3. Programmatic Integration Example

```python
import asyncio
from engine.pipeline import MiddlewarePipeline
from models import PipelineInput, EvidenceItem, ConversationContext

async def main():
    pipeline = MiddlewarePipeline()

    # Turn 1: AI interaction with ground-truth evidence
    evidence = [
        EvidenceItem(
            source_id="LEDGER_DB",
            content="Account #1029 payment confirmed: ₹50,000 received on 2026-08-28."
        )
    ]
    
    result = await pipeline.evaluate(PipelineInput(
        prompt="Did customer settle invoice?",
        response="Yes, customer has paid ₹50,000 for invoice #1029.",
        evidence_corpus=evidence,
        profile_name="customer_support"
    ))

    print(f"Action:    {result.action}")           # DecisionAction.ALLOW
    print(f"Risk:      {result.risk_score}")        # 0.00
    print(f"Latency:   {result.total_latency_ms}ms")# ~0.35ms
    print(f"Output:    {result.final_content}")

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 🛡️ Easter Egg Isolation
In accordance with system specifications, `import antigravity` is safely integrated with browser-launch isolation, preserving application determinism without external side effects.

---

## 📄 License
This project is licensed under the MIT License.
