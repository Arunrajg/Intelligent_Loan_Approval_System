# Intelligent Loan Approval System — Demo Preparation Guide

**Evaluation Date:** 2026-05-03
**Evaluator:** Technical Panel (One-on-One Session)

---

## Table of Contents

1. [System Startup](#1-system-startup)
2. [Architecture Overview](#2-architecture-overview)
3. [Evaluation Criterion 1 — Agentic AI Architecture](#3-evaluation-criterion-1--agentic-ai-architecture)
4. [Evaluation Criterion 2 — LangGraph Orchestration](#4-evaluation-criterion-2--langgraph-orchestration)
5. [Evaluation Criterion 3 — Agent Responsibilities & MCP Usage](#5-evaluation-criterion-3--agent-responsibilities--mcp-usage)
6. [Evaluation Criterion 4 — Live Code Modifications](#6-evaluation-criterion-4--live-code-modifications)
7. [Evaluation Criterion 5 — Explainable AI Outputs](#7-evaluation-criterion-5--explainable-ai-outputs)
8. [Demo Test Scenarios](#8-demo-test-scenarios)
9. [Likely Evaluator Questions & Answers](#9-likely-evaluator-questions--answers)

---

## 1. System Startup

### Prerequisites

- Python environment with all dependencies installed
- `ANTHROPIC_API_KEY` set in `.env`

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Start All Components

```bash
python main.py all
```

This single command starts everything in sequence:

| Order | Component | Port | Wait |
|-------|-----------|------|------|
| 1–4 | MCP Servers (x4) | 8001–8004 | 1.5s between each |
| 5 | FastAPI REST API | 8000 | 6s stabilisation |
| 6 | Streamlit Web UI | 8501 | 3s after API |

### Access Points

| Interface | URL |
|-----------|-----|
| Streamlit UI | http://localhost:8501 |
| FastAPI REST | http://localhost:8000 |
| API Health Check | http://localhost:8000/api/v1/loan/health |

### Start Individual Components (if needed)

```bash
python main.py mcp     # MCP servers only
python main.py api     # FastAPI only
python main.py ui      # Streamlit only
python main.py test    # Run test (MCP servers must already be running)
```

---

## 2. Architecture Overview

### High-Level Pipeline

```
Streamlit UI (port 8501)
        │  HTTP POST /api/v1/loan/apply
        ▼
FastAPI REST API (port 8000)
        │
        ▼
LangGraph StateGraph
  ┌─────┴───────────────────────────────────────────────────────┐
  │                                                             │
  │  [START]                                                    │
  │     │                                                       │
  │     ▼                                                       │
  │  Agent 1: ApplicantProfileAgent ──► MCP Server (port 8001) │
  │     │                                                       │
  │     ▼                                                       │
  │  Agent 2: FinancialRiskAgent ─────► MCP Server (port 8002) │
  │     │                                                       │
  │     ▼                                                       │
  │  Agent 3: LoanDecisionAgent ──────► MCP Server (port 8003) │
  │     │                                                       │
  │     ▼                                                       │
  │  Agent 4: ComplianceActionAgent ──► MCP Server (port 8004) │
  │     │                                                       │
  │  [END]                                                      │
  └─────────────────────────────────────────────────────────────┘
        │
        ▼
LoanApplicationResponse (JSON)
```

### Component Inventory

| File | Role |
|------|------|
| `main.py` | Entry point — starts all services |
| `orchestration/loan_graph.py` | LangGraph StateGraph definition |
| `agents/base_agent.py` | Agentic loop + MCP client |
| `agents/applicant_profile_agent.py` | Agent 1 |
| `agents/financial_risk_agent.py` | Agent 2 |
| `agents/loan_decision_agent.py` | Agent 3 |
| `agents/compliance_action_agent.py` | Agent 4 |
| `mcp_servers/applicant_db_server.py` | MCP tools for profile analysis |
| `mcp_servers/risk_rules_server.py` | MCP tools for risk assessment |
| `mcp_servers/decision_synthesis_server.py` | MCP tools for decision logic |
| `mcp_servers/notification_server.py` | MCP tools for compliance |
| `models/schemas.py` | Pydantic data models |
| `api/loan_service.py` | FastAPI endpoints |
| `ui/app.py` | Streamlit interface |

---

## 3. Evaluation Criterion 1 — Agentic AI Architecture

### Key File: `agents/base_agent.py`

All four agents inherit from `BaseAgent`, which implements the core agentic loop.

### The Agentic Loop Pattern

```
┌──────────────────────────────────────┐
│  1. Claude receives system prompt    │
│     + user message                   │
│              │                       │
│              ▼                       │
│  2. Claude decides which tool to     │
│     call (or ends turn)              │
│              │                       │
│              ▼                       │
│  3. Tool call is executed via MCP    │
│              │                       │
│              ▼                       │
│  4. Result fed back into messages    │
│              │                       │
│              ▼                       │
│  5. Repeat until stop_reason ==      │
│     "end_turn" (max 10 iterations)   │
└──────────────────────────────────────┘
```

### Talking Points

- Claude **infers** which tools to call from tool descriptions — agents do not hardcode a sequence
- The loop terminates naturally when Claude has enough information to produce a final answer
- `max_iterations = 10` prevents runaway agents — a real production safety concern
- Agents use `asyncio` with a `ThreadPoolExecutor` fallback for sync contexts

### Live Modification — Show Safety Guardrail

In `agents/base_agent.py`, locate `max_iterations = 10`. Change it to `5` and explain:

> "This is the circuit breaker. In a production system, an LLM in an infinite tool-call loop is a real failure mode. We cap it at 10 iterations — enough for complex multi-tool tasks, but bounded."

---

## 4. Evaluation Criterion 2 — LangGraph Orchestration

### Key File: `orchestration/loan_graph.py`

### Graph Topology

```
[START] → applicant_profile → financial_risk → loan_decision → compliance_action → [END]
```

### State Definition

```python
class LoanState(TypedDict):
    application: dict                              # Input
    profile_analysis: Optional[dict]               # Agent 1 output
    risk_analysis: Optional[dict]                  # Agent 2 output
    loan_decision: Optional[dict]                  # Agent 3 output
    compliance_action: Optional[dict]              # Agent 4 output
    error: Optional[str]                           # Error propagation
    step_log: Annotated[List[str], operator.add]   # Append-only audit log
```

### Key Design Decisions to Explain

**Typed State** — every field is typed; nodes receive and return well-defined data, not raw dicts passed ad-hoc.

**Error Propagation** — if any node sets `state["error"]`, all downstream nodes detect it and skip execution, letting the graph reach END cleanly with a structured error response.

**`Annotated[List[str], operator.add]`** — LangGraph uses this to merge lists from parallel branches. Here it also creates an immutable append-only audit trail: nodes can only add entries, never overwrite previous ones.

**Graph Compilation** — `_build_graph()` calls `.compile()` once at startup. The compiled graph is then reused for every application. This is a LangGraph best practice for performance.

### Live Modification — Show State Transparency

Inside any node function in `loan_graph.py`, add:

```python
print(f"[DEBUG] State keys at this node: {list(state.keys())}")
```

Run a test application and show the live state flowing through each node in the terminal.

---

## 5. Evaluation Criterion 3 — Agent Responsibilities & MCP Usage

### Agent–MCP Mapping

| Agent | File | MCP Server | Port | Tools |
|-------|------|-----------|------|-------|
| Applicant Profile | `agents/applicant_profile_agent.py` | `mcp_servers/applicant_db_server.py` | 8001 | 4 |
| Financial Risk | `agents/financial_risk_agent.py` | `mcp_servers/risk_rules_server.py` | 8002 | 4 |
| Loan Decision | `agents/loan_decision_agent.py` | `mcp_servers/decision_synthesis_server.py` | 8003 | 3 |
| Compliance Action | `agents/compliance_action_agent.py` | `mcp_servers/notification_server.py` | 8004 | 4 |

### Agent 1 — Applicant Profile Agent

**MCP Tools Called:**
1. `get_income_stability_score` — score 0–100 from income bracket, employment type, age, tenure
2. `assess_employment_risk` — Low / Medium / High with contributing factors
3. `summarize_credit_history` — credit grade, liability-to-income status
4. `check_application_completeness` — critical flags (age < 18, missing income) and warnings

**Output:** `ApplicantProfileOutput` — income_stability_score, employment_risk, credit_history_summary, flags

### Agent 2 — Financial Risk Agent

**MCP Tools Called:**
1. `calculate_debt_to_income_ratio` — monthly obligation vs. gross income (7% amortised loan rate)
2. `evaluate_credit_score_risk` — risk index adjusted for loan-to-income ratio
3. `assess_loan_amount_risk` — loan vs. recommended maximum based on credit score
4. `detect_financial_anomalies` — rule-based anomaly detection (7 anomaly types, severity: High/Medium/Low)

**Output:** `FinancialRiskOutput` — DTI ratio, risk levels, anomaly list

### Agent 3 — Loan Decision Agent

**MCP Tools Called:**
1. `calculate_composite_risk_score` — weighted combination:
   - Credit risk: **30%**
   - DTI risk: **25%**
   - Loan amount risk: **20%**
   - Income stability risk: **15%**
   - Employment risk: **10%**
   - Anomaly penalties: +3 per anomaly, +8 per high-severity
2. `determine_loan_classification` — applies hard-reject rules, then soft-concern rules
3. `generate_decision_explanation` — regulatory-compliant narrative

**Decision Logic:**

| Outcome | Trigger Conditions |
|---------|-------------------|
| **Rejected** | Incomplete application, DTI > 55%, credit score < 450, ≥ 2 high-severity anomalies, composite risk > 78 |
| **Requires Manual Review** | DTI 43–55%, credit score 450–580, 1 high-severity anomaly, income stability < 35, composite risk 55–78 |
| **Approved** | No hard-reject or soft-concern conditions met |

**Output:** `LoanDecisionOutput` — classification, risk_score, confidence_level, key_factors, explanation

### Agent 4 — Compliance & Action Agent

**MCP Tools Called:**
1. `create_case` — unique case ID with prefix (APPR / RJCT / REVW)
2. `send_decision_notification` — dispatches to channels based on classification:
   - All: email
   - Approved: loan_processing_system
   - Rejected: adverse_action_system
   - Manual Review: internal_analyst_queue
3. `log_compliance_action` — immutable audit log entry
4. `get_action_summary` — final compliance summary

**Output:** `ComplianceActionOutput` — case_id, notification_sent, channels, action summary

### Why MCP (Not Direct Function Calls)?

> "MCP decouples tools from agents. Each MCP server is an independent service. A new tool server can be added — or an existing one swapped for a real database-backed implementation — without changing a single line of agent code. Agents discover tools dynamically at runtime."

---

## 6. Evaluation Criterion 4 — Live Code Modifications

All three modifications are safe to make during the demo. MCP servers and agents restart independently.

### Modification 1 — Adjust Risk Threshold

**File:** `mcp_servers/decision_synthesis_server.py`

Find the hard-reject condition:
```python
if composite_risk_score > 78:
```

Change to:
```python
if composite_risk_score > 70:
```

**What to say:** "This tightens the approval gate. Any application scoring above 70 is now automatically rejected. Notice this change is entirely in the MCP tool — the agents, orchestrator, and API are untouched."

---

### Modification 2 — Add a New Anomaly Detection Rule

**File:** `mcp_servers/risk_rules_server.py`

Inside `detect_financial_anomalies`, after the existing anomaly checks, add:

```python
# Retirement-age applicant with very long tenure
if age >= 65 and tenure_months > 240:
    anomalies.append({
        "type": "retirement_age_long_tenure",
        "severity": "High",
        "detail": f"Applicant aged {age} requesting {tenure_months}-month tenure extends well past typical retirement"
    })
```

**What to say:** "Adding a new business rule requires one function edit in the MCP server. The agent upstream automatically receives this new anomaly in its tool result and factors it into the decision — zero agent code changes."

---

### Modification 3 — Enrich the Audit Trail

**File:** `orchestration/loan_graph.py`

Inside `_financial_risk_node`, after the risk analysis is done, add to `step_log`:

```python
return {
    "risk_analysis": risk_output.model_dump(),
    "step_log": [
        f"Financial Risk: DTI={risk_output.debt_to_income_ratio:.1f}%, "
        f"CreditRisk={risk_output.credit_score_risk_level}, "
        f"Anomalies={len(risk_output.anomaly_detection)}"
    ]
}
```

**What to say:** "The `step_log` uses LangGraph's append-only reducer. Every node can only add entries — never overwrite — creating a tamper-evident audit trail. This is the kind of compliance requirement real financial systems need."

---

## 7. Evaluation Criterion 5 — Explainable AI Outputs

### Every Decision Is Fully Traceable

```
Application Input
     │
     ▼ Agent 1 tools
income_stability_score = 82        ← from get_income_stability_score()
employment_risk = "Low"            ← from assess_employment_risk()
     │
     ▼ Agent 2 tools
dti_ratio = 28.5%                  ← from calculate_debt_to_income_ratio()
credit_risk = "Low"                ← from evaluate_credit_score_risk()
anomalies = []                     ← from detect_financial_anomalies()
     │
     ▼ Agent 3 tools
composite_risk_score = 31          ← from calculate_composite_risk_score()
  (credit 30% + dti 25% + loan 20% + stability 15% + employment 10%)
classification = "Approved"        ← from determine_loan_classification()
explanation = "..."                ← from generate_decision_explanation()
     │
     ▼ Agent 4 tools
case_id = "APPR-A1B2C3D4"          ← from create_case()
notification_sent = true           ← from send_decision_notification()
```

### What the UI Shows

- Decision banner (green / red / yellow)
- Income stability score and employment risk from Agent 1
- DTI ratio, credit risk level, anomaly list from Agent 2
- Composite risk score, confidence %, key decision factors from Agent 3
- Case ID, notification channels, compliance status from Agent 4
- Full raw JSON for technical reviewers

### Regulatory Compliance Note

The explanation generated by `generate_decision_explanation` is structured for regulatory use — it includes an opening statement, metrics summary, next steps, and a regulatory note. Every rejected application gets an adverse action notice routed to the `adverse_action_system` notification channel.

---

## 8. Demo Test Scenarios

Run these through the Streamlit UI at http://localhost:8501.

### Scenario A — Clean Approval

| Field | Value |
|-------|-------|
| Age | 35 |
| Income | $90,000 |
| Employment | salaried |
| Credit Score | 720 |
| Loan Amount | $40,000 |
| Tenure | 60 months |
| Existing Liabilities | $10,000 |
| Location | Chicago, IL |

**Expected:** `Approved` — strong credit, healthy DTI, no anomalies.

---

### Scenario B — Hard Rejection

| Field | Value |
|-------|-------|
| Age | 22 |
| Income | $18,000 |
| Employment | unemployed |
| Credit Score | 410 |
| Loan Amount | $150,000 |
| Tenure | 120 months |
| Existing Liabilities | $50,000 |
| Location | Miami, FL |

**Expected:** `Rejected` — credit score below 450 (hard reject), extreme loan-to-income ratio, employment-income conflict anomaly.

---

### Scenario C — Manual Review (Borderline)

| Field | Value |
|-------|-------|
| Age | 45 |
| Income | $55,000 |
| Employment | self_employed |
| Credit Score | 560 |
| Loan Amount | $80,000 |
| Tenure | 84 months |
| Existing Liabilities | $20,000 |
| Location | Dallas, TX |

**Expected:** `Requires Manual Review` — credit score in borderline range (450–580), DTI likely in soft-concern band, self-employed employment risk.

---

## 9. Likely Evaluator Questions & Answers

**Q: Why LangGraph over plain Python sequential calls?**

> LangGraph gives us typed state, built-in error propagation, and a visual graph structure that maps directly to the business process. Plain Python would work for a linear pipeline, but LangGraph makes the orchestration maintainable — new agents, conditional branches, and parallel nodes can be added without rewriting control flow.

---

**Q: Why MCP instead of calling tool functions directly?**

> MCP decouples tools from the agents that use them. Each MCP server is an independent service that can be replaced, scaled, or backed by a real database without touching agent code. Agents discover tools dynamically at runtime — they don't import or hardcode function references. This mirrors real enterprise architecture where different teams own different services.

---

**Q: How does the system explain its decisions? Is it a black box?**

> It is not. Every factor has a numeric score derived from a deterministic tool call. The composite risk score shows its weights explicitly — 30% credit, 25% DTI, and so on. Agent 3 calls `generate_decision_explanation` which produces a regulatory-compliant narrative from those scores. The `step_log` in the graph state records every agent's output in order, so the full reasoning chain is auditable.

---

**Q: What prevents an agent from looping forever?**

> `max_iterations = 10` in `BaseAgent._run_async()`. The loop also exits immediately when Claude returns `stop_reason == "end_turn"`, which happens naturally once it has enough tool results to produce a final answer. The 10-iteration cap is a hard safety net for edge cases.

---

**Q: Is this production-ready?**

> The architecture is production-ready. The MCP servers are stateless and independently deployable. FastAPI has CORS, Pydantic validation, and health checks. The compliance agent generates audit logs and routes notifications to the correct downstream systems. The one concession to demo simplicity is in-memory storage in the notification server — in production that would be a database. Everything else maps directly to a real deployment.

---

**Q: What happens if one of the MCP servers goes down mid-pipeline?**

> The agent attempting to connect will throw an exception. The LangGraph node catches it, sets `state["error"]`, and all downstream nodes detect the error flag and skip execution. The API returns a structured error response with `status: "error"` rather than an unhandled crash.

---

**Q: Can you add a new approval rule without touching the agents?**

> Yes. Adding a rule means editing a tool in one MCP server — for example, adding a new condition in `determine_loan_classification` in `decision_synthesis_server.py`. The agent upstream calls that tool and automatically receives the updated result. No agent code, no orchestrator code, no API code changes.

---

*Document prepared for internal evaluation — Intelligent Loan Approval System, May 2026.*
