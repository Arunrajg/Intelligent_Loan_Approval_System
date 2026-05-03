"""
Streamlit Chatbot UI – Intelligent Loan Approval System

Provides a conversational interface for loan application submission
and displays a detailed multi-agent decision report.
"""
import streamlit as st
import requests
import json
import time
from datetime import datetime

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

API_URL = f"{config.API_BASE_URL}/api/v1/loan/apply"
HEALTH_URL = f"{config.API_BASE_URL}/api/v1/loan/health"

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Intelligent Loan Approval System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .decision-approved {
        background: linear-gradient(135deg, #d4edda, #c3e6cb);
        border: 2px solid #28a745;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
    }
    .decision-rejected {
        background: linear-gradient(135deg, #f8d7da, #f5c6cb);
        border: 2px solid #dc3545;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
    }
    .decision-review {
        background: linear-gradient(135deg, #fff3cd, #ffeeba);
        border: 2px solid #ffc107;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
    }
    .agent-card {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 15px;
        margin: 8px 0;
    }
    .metric-row {
        display: flex;
        gap: 10px;
        margin: 5px 0;
    }
    .chat-message {
        padding: 12px 16px;
        border-radius: 10px;
        margin: 8px 0;
        max-width: 85%;
    }
    .user-message {
        background: #007bff;
        color: white;
        margin-left: auto;
    }
    .bot-message {
        background: #e9ecef;
        color: #212529;
    }
</style>
""", unsafe_allow_html=True)


# ─── Session State ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "processing" not in st.session_state:
    st.session_state.processing = False


# ─── Helper Functions ──────────────────────────────────────────────────────────

def check_api_health() -> bool:
    try:
        resp = requests.get(HEALTH_URL, timeout=5)
        return resp.status_code == 200
    except Exception:
        return False


def submit_application(payload: dict) -> dict:
    resp = requests.post(API_URL, json=payload, timeout=300)
    resp.raise_for_status()
    return resp.json()


def decision_badge(classification: str) -> str:
    badges = {
        "Approved": "✅ APPROVED",
        "Rejected": "❌ REJECTED",
        "Requires Manual Review": "🔍 MANUAL REVIEW",
    }
    return badges.get(classification, classification)


def risk_color(level: str) -> str:
    colors = {
        "Low": "green", "Low-Medium": "lightgreen", "Medium": "orange",
        "Medium-High": "darkorange", "High": "red", "Very High": "darkred",
    }
    return colors.get(level, "gray")


def render_chat_history():
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="chat-message user-message">👤 {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="chat-message bot-message">🤖 {msg["content"]}</div>',
                unsafe_allow_html=True,
            )


def render_decision_card(result: dict):
    decision = result.get("loan_decision", {})
    classification = decision.get("classification", "Unknown")
    risk_score = decision.get("risk_score", 0)
    confidence = decision.get("confidence_level", 0)

    css_class = {
        "Approved": "decision-approved",
        "Rejected": "decision-rejected",
        "Requires Manual Review": "decision-review",
    }.get(classification, "decision-review")

    st.markdown(
        f'<div class="{css_class}"><h2 style="margin:0">{decision_badge(classification)}</h2>'
        f'<p style="margin:5px 0">Risk Score: <strong>{risk_score:.1f}/100</strong> &nbsp;|&nbsp; '
        f'Confidence: <strong>{confidence:.1f}%</strong> &nbsp;|&nbsp; '
        f'Case: <strong>{result.get("compliance_action", {}).get("case_id", "N/A")}</strong></p>'
        f'<p style="margin:5px 0;font-size:0.9em">{decision.get("explanation", "")}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🏦 Loan Approval AI")
    st.markdown("**Multi-Agent System**")
    st.divider()

    api_healthy = check_api_health()
    if api_healthy:
        st.success("API Service: Online")
    else:
        st.error("API Service: Offline\nStart with: python main.py api")

    st.divider()
    st.markdown("**Agent Pipeline**")
    st.markdown("""
    1. 🔍 **Applicant Profile Agent**
       ↳ ApplicantDB MCP
    2. 📊 **Financial Risk Agent**
       ↳ RiskRulesDB MCP
    3. ⚖️ **Loan Decision Agent**
       ↳ DecisionSynthesis MCP
    4. 📋 **Compliance Action Agent**
       ↳ NotificationSystem MCP
    """)
    st.divider()
    st.markdown("**Technology Stack**")
    st.caption("Claude Sonnet 4.6 • LangGraph • FastMCP • FastAPI")

    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.session_state.last_result = None
        st.rerun()


# ─── Main Layout ───────────────────────────────────────────────────────────────
st.title("🏦 Intelligent Loan Approval System")
st.markdown("*Multi-Agent Agentic AI | Claude Sonnet 4.6 | LangGraph Orchestration*")
st.divider()

tab_form, tab_result, tab_about = st.tabs(["📝 Apply for Loan", "📊 Decision Report", "ℹ️ About"])

# ─── Application Form Tab ──────────────────────────────────────────────────────
with tab_form:
    st.subheader("Loan Application Form")
    st.markdown("Fill in the applicant details below. All fields are required.")

    with st.form("loan_form", clear_on_submit=False):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Applicant Information**")
            applicant_id = st.text_input(
                "Applicant ID (auto-generated if blank)",
                placeholder="APP-12345678",
            )
            age = st.number_input("Age (years)", min_value=18, max_value=100, value=35)
            income = st.number_input(
                "Annual Income (USD)", min_value=1000.0, value=75000.0, step=1000.0,
                format="%.2f",
            )
            employment_type = st.selectbox(
                "Employment Type",
                ["salaried", "self_employed", "retired", "unemployed", "student"],
                index=0,
            )
            location = st.text_input("Location (City, State)", value="New York, NY")

        with col2:
            st.markdown("**Loan & Financial Details**")
            credit_score = st.slider(
                "Credit Score (FICO)", min_value=300, max_value=850, value=720,
                help="300 = Very Poor, 850 = Exceptional",
            )
            loan_amount = st.number_input(
                "Loan Amount (USD)", min_value=1000.0, value=50000.0, step=500.0,
                format="%.2f",
            )
            tenure_months = st.selectbox(
                "Loan Tenure",
                [12, 24, 36, 48, 60, 84, 120, 180, 240, 360],
                index=4,
                format_func=lambda x: f"{x} months ({x//12} {'year' if x//12==1 else 'years'})"
                    if x >= 12 else f"{x} months",
            )
            existing_liabilities = st.number_input(
                "Existing Liabilities (USD)", min_value=0.0, value=10000.0, step=500.0,
                format="%.2f",
                help="Total outstanding loans, credit card balances, etc.",
            )

        st.divider()
        submitted = st.form_submit_button(
            "🚀 Submit Loan Application",
            use_container_width=True,
            type="primary",
        )

    if submitted:
        if not api_healthy:
            st.error("Cannot submit: API service is not running. Start it with: python main.py api")
        else:
            import uuid as _uuid
            final_id = applicant_id.strip() if applicant_id.strip() else f"APP-{_uuid.uuid4().hex[:8].upper()}"

            payload = {
                "applicant_id": final_id,
                "age": int(age),
                "income": float(income),
                "employment_type": employment_type,
                "credit_score": int(credit_score),
                "loan_amount": float(loan_amount),
                "tenure_months": int(tenure_months),
                "existing_liabilities": float(existing_liabilities),
                "location": location,
                "timestamp": datetime.now().isoformat(),
            }

            summary_msg = (
                f"Loan application submitted for Applicant {final_id}: "
                f"${loan_amount:,.0f} over {tenure_months} months, "
                f"Income ${income:,.0f}/yr, Credit Score {credit_score}, "
                f"Employment: {employment_type}"
            )
            st.session_state.chat_history.append({"role": "user", "content": summary_msg})

            with st.status("🤖 Multi-Agent AI is evaluating your application...", expanded=True) as status:
                st.write("**Step 1/4** – Applicant Profile Agent analysing profile...")
                time.sleep(0.3)
                st.write("**Step 2/4** – Financial Risk Agent running risk assessment...")
                time.sleep(0.3)
                st.write("**Step 3/4** – Loan Decision Agent synthesising decision...")
                time.sleep(0.3)
                st.write("**Step 4/4** – Compliance Agent executing actions...")

                try:
                    result = submit_application(payload)
                    st.session_state.last_result = result

                    decision = result.get("loan_decision", {})
                    classification = decision.get("classification", "Unknown")
                    risk_score = decision.get("risk_score", 0)
                    compliance = result.get("compliance_action", {})

                    bot_reply = (
                        f"Application {final_id} processed in {result.get('processing_time_seconds', 0):.1f}s. "
                        f"**Decision: {classification}** | Risk Score: {risk_score:.1f}/100 | "
                        f"Case: {compliance.get('case_id', 'N/A')}. "
                        f"See the Decision Report tab for full details."
                    )
                    st.session_state.chat_history.append({"role": "assistant", "content": bot_reply})

                    status.update(label="✅ Analysis complete!", state="complete", expanded=False)
                    st.success(f"Decision ready! Switch to the **Decision Report** tab. Case: {compliance.get('case_id', 'N/A')}")

                except requests.exceptions.ConnectionError:
                    err = "Connection failed. Ensure all services are running (python main.py all)"
                    st.session_state.chat_history.append({"role": "assistant", "content": f"Error: {err}"})
                    status.update(label="❌ Connection error", state="error")
                    st.error(err)
                except requests.exceptions.HTTPError as exc:
                    err = f"API error: {exc.response.text if exc.response else str(exc)}"
                    st.session_state.chat_history.append({"role": "assistant", "content": f"Error: {err}"})
                    status.update(label="❌ API error", state="error")
                    st.error(err)
                except Exception as exc:
                    err = f"Unexpected error: {exc}"
                    st.session_state.chat_history.append({"role": "assistant", "content": f"Error: {err}"})
                    status.update(label="❌ Error", state="error")
                    st.error(err)

    # Chat history display
    if st.session_state.chat_history:
        st.divider()
        st.subheader("💬 Session History")
        render_chat_history()


# ─── Decision Report Tab ───────────────────────────────────────────────────────
with tab_result:
    if not st.session_state.last_result:
        st.info("Submit a loan application in the **Apply for Loan** tab to see the decision report here.")
    else:
        result = st.session_state.last_result

        st.subheader(f"Decision Report – {result.get('application_id', 'N/A')}")
        st.caption(f"Processing time: {result.get('processing_time_seconds', 0):.2f}s")

        # Main decision banner
        render_decision_card(result)

        st.divider()

        # Four-column agent results
        col_a, col_b = st.columns(2)

        with col_a:
            # Agent 1 – Applicant Profile
            with st.expander("🔍 Agent 1: Applicant Profile Analysis", expanded=True):
                profile = result.get("profile_analysis", {})
                if profile:
                    st.metric("Income Stability Score", f"{profile.get('income_stability_score', 0):.1f}/100")
                    emp_risk = profile.get("employment_risk", "N/A")
                    color = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}.get(emp_risk, "⚪")
                    st.markdown(f"**Employment Risk:** {color} {emp_risk}")
                    st.markdown(f"**Credit History:**\n{profile.get('credit_history_summary', 'N/A')}")
                    flags = profile.get("application_completeness_flags", [])
                    if flags:
                        st.warning("**Completeness Flags:**\n" + "\n".join(f"• {f}" for f in flags))
                    else:
                        st.success("Application completeness: All checks passed")
                else:
                    st.warning("Profile analysis not available")

            # Agent 3 – Loan Decision
            with st.expander("⚖️ Agent 3: Loan Decision", expanded=True):
                decision = result.get("loan_decision", {})
                if decision:
                    classification = decision.get("classification", "N/A")
                    risk_score = decision.get("risk_score", 0)
                    confidence = decision.get("confidence_level", 0)

                    col_r1, col_r2 = st.columns(2)
                    with col_r1:
                        st.metric("Risk Score", f"{risk_score:.1f}/100")
                    with col_r2:
                        st.metric("Confidence", f"{confidence:.1f}%")

                    st.markdown("**Key Decision Factors:**")
                    for factor in decision.get("key_decision_factors", []):
                        st.markdown(f"• {factor}")
                else:
                    st.warning("Decision data not available")

        with col_b:
            # Agent 2 – Financial Risk
            with st.expander("📊 Agent 2: Financial Risk Analysis", expanded=True):
                risk = result.get("risk_analysis", {})
                if risk:
                    col_r1, col_r2 = st.columns(2)
                    with col_r1:
                        dti = risk.get("debt_to_income_ratio", 0)
                        st.metric("DTI Ratio", f"{dti:.1f}%",
                                  delta="Within range" if dti < 43 else "High",
                                  delta_color="normal" if dti < 43 else "inverse")
                    with col_r2:
                        st.metric("Credit Risk", risk.get("credit_score_risk_level", "N/A"))

                    st.markdown(f"**Loan Amount Risk:** {risk.get('loan_amount_risk', 'N/A')}")

                    anomalies = risk.get("anomaly_detection", [])
                    if anomalies:
                        st.warning(f"**Anomalies Detected ({len(anomalies)}):**")
                        for a in anomalies:
                            if isinstance(a, dict):
                                sev_icon = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(a.get("severity", ""), "⚪")
                                st.markdown(f"{sev_icon} **{a.get('type', '')}**: {a.get('detail', '')}")
                            else:
                                st.markdown(f"• {a}")
                    else:
                        st.success("No financial anomalies detected")

                    with st.expander("Full Risk Reasoning"):
                        st.markdown(risk.get("reasoning", "N/A"))
                else:
                    st.warning("Risk analysis not available")

            # Agent 4 – Compliance Action
            with st.expander("📋 Agent 4: Compliance & Actions", expanded=True):
                compliance = result.get("compliance_action", {})
                if compliance:
                    st.markdown(f"**Case ID:** `{compliance.get('case_id', 'N/A')}`")
                    st.markdown(f"**Action Taken:** {compliance.get('action_taken', 'N/A')}")
                    notif_icon = "✅" if compliance.get("notification_sent") else "⏳"
                    st.markdown(f"**Notification Sent:** {notif_icon} {'Yes' if compliance.get('notification_sent') else 'No'}")
                    st.markdown(f"**Timestamp:** {compliance.get('timestamp', 'N/A')}")
                    st.divider()
                    st.markdown("**Summary:**")
                    st.markdown(compliance.get("summary", "N/A"))
                else:
                    st.warning("Compliance data not available")

        # Raw JSON for developers
        with st.expander("🔧 Raw JSON Response (Developer View)"):
            st.json(result)


# ─── About Tab ─────────────────────────────────────────────────────────────────
with tab_about:
    st.subheader("About This System")
    st.markdown("""
    ## Intelligent Loan Approval System

    A production-grade Multi-Agent Agentic AI system that analyses loan applications
    using four specialised domain agents coordinated by a LangGraph orchestration engine.

    ### Architecture

    ```
    Streamlit UI  →  FastAPI Microservice  →  LangGraph Orchestrator
                                                       │
                    ┌──────────────────────────────────┤
                    ↓          ↓          ↓            ↓
              Agent 1      Agent 2    Agent 3      Agent 4
           (Profile)     (Risk)    (Decision)  (Compliance)
                ↓            ↓          ↓            ↓
          ApplicantDB   RiskRulesDB  DecisionSynth  NotifSystem
            MCP:8001     MCP:8002    MCP:8003       MCP:8004
    ```

    ### Agent Responsibilities

    | Agent | MCP Server | Key Outputs |
    |-------|-----------|-------------|
    | Applicant Profile | ApplicantDB | Income Stability, Employment Risk, Credit Summary |
    | Financial Risk | RiskRulesDB | DTI Ratio, Credit Risk, Anomaly Detection |
    | Loan Decision | DecisionSynthesis | Classification, Risk Score, Confidence |
    | Compliance Action | NotificationSystem | Case ID, Notification, Audit Log |

    ### Technology Stack
    - **LLM**: Anthropic Claude Sonnet 4.6
    - **Orchestration**: LangGraph + LangChain
    - **MCP Framework**: FastMCP (Model Context Protocol)
    - **API**: FastAPI + Uvicorn
    - **UI**: Streamlit
    - **SDK**: Anthropic Agent SDK (Python)
    """)
