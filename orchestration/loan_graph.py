"""
LangGraph-based Orchestration Engine for the Loan Approval System.

Graph topology (linear pipeline):
  [START] → applicant_profile → financial_risk → loan_decision → compliance_action → [END]

Each node invokes the corresponding domain agent which communicates
with its dedicated MCP server to do the actual work.
"""
import time
import operator
from typing import TypedDict, Optional, List, Annotated

from langgraph.graph import StateGraph, END

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.schemas import (
    LoanApplication,
    ApplicantProfileOutput,
    FinancialRiskOutput,
    LoanDecisionOutput,
    ComplianceActionOutput,
    LoanApplicationResponse,
)
from agents import (
    ApplicantProfileAgent,
    FinancialRiskAgent,
    LoanDecisionAgent,
    ComplianceActionAgent,
)


# ─── Graph State ───────────────────────────────────────────────────────────────

class LoanState(TypedDict):
    application: dict                               # serialised LoanApplication
    profile_analysis: Optional[dict]
    risk_analysis: Optional[dict]
    loan_decision: Optional[dict]
    compliance_action: Optional[dict]
    error: Optional[str]
    step_log: Annotated[List[str], operator.add]    # append-only execution log


# ─── Node Functions ─────────────────────────────────────────────────────────────

def _applicant_profile_node(state: LoanState) -> LoanState:
    try:
        application = LoanApplication(**state["application"])
        agent = ApplicantProfileAgent()
        result = agent.analyse(application)
        return {
            **state,
            "profile_analysis": result.model_dump(),
            "step_log": [f"[ApplicantProfileAgent] Completed – income stability: {result.income_stability_score:.1f}, employment risk: {result.employment_risk}"],
        }
    except Exception as exc:
        return {
            **state,
            "error": f"ApplicantProfileAgent failed: {exc}",
            "step_log": [f"[ApplicantProfileAgent] ERROR: {exc}"],
        }


def _financial_risk_node(state: LoanState) -> LoanState:
    if state.get("error"):
        return state

    try:
        application = LoanApplication(**state["application"])
        profile = ApplicantProfileOutput(**state["profile_analysis"])
        agent = FinancialRiskAgent()
        result = agent.analyse(application, profile)
        return {
            **state,
            "risk_analysis": result.model_dump(),
            "step_log": [f"[FinancialRiskAgent] Completed – DTI: {result.debt_to_income_ratio:.1f}%, credit risk: {result.credit_score_risk_level}"],
        }
    except Exception as exc:
        return {
            **state,
            "error": f"FinancialRiskAgent failed: {exc}",
            "step_log": [f"[FinancialRiskAgent] ERROR: {exc}"],
        }


def _loan_decision_node(state: LoanState) -> LoanState:
    if state.get("error"):
        return state

    try:
        application = LoanApplication(**state["application"])
        profile = ApplicantProfileOutput(**state["profile_analysis"])
        risk = FinancialRiskOutput(**state["risk_analysis"])
        agent = LoanDecisionAgent()
        result = agent.decide(application, profile, risk)
        return {
            **state,
            "loan_decision": result.model_dump(),
            "step_log": [f"[LoanDecisionAgent] Completed – decision: {result.classification.value}, risk score: {result.risk_score:.1f}"],
        }
    except Exception as exc:
        return {
            **state,
            "error": f"LoanDecisionAgent failed: {exc}",
            "step_log": [f"[LoanDecisionAgent] ERROR: {exc}"],
        }


def _compliance_action_node(state: LoanState) -> LoanState:
    if state.get("error"):
        return state

    try:
        application = LoanApplication(**state["application"])
        decision = LoanDecisionOutput(**state["loan_decision"])
        agent = ComplianceActionAgent()
        result = agent.execute(application, decision)
        return {
            **state,
            "compliance_action": result.model_dump(),
            "step_log": [f"[ComplianceActionAgent] Completed – case: {result.case_id}, notification sent: {result.notification_sent}"],
        }
    except Exception as exc:
        return {
            **state,
            "error": f"ComplianceActionAgent failed: {exc}",
            "step_log": [f"[ComplianceActionAgent] ERROR: {exc}"],
        }


# ─── Graph Builder ──────────────────────────────────────────────────────────────

def _build_graph() -> StateGraph:
    graph = StateGraph(LoanState)

    graph.add_node("applicant_profile", _applicant_profile_node)
    graph.add_node("financial_risk", _financial_risk_node)
    graph.add_node("loan_decision", _loan_decision_node)
    graph.add_node("compliance_action", _compliance_action_node)

    graph.set_entry_point("applicant_profile")
    graph.add_edge("applicant_profile", "financial_risk")
    graph.add_edge("financial_risk", "loan_decision")
    graph.add_edge("loan_decision", "compliance_action")
    graph.add_edge("compliance_action", END)

    return graph.compile()


# ─── Orchestrator ───────────────────────────────────────────────────────────────

class LoanOrchestrator:
    """
    High-level entry point for the LangGraph-based loan approval workflow.
    Converts a LoanApplication into a LoanApplicationResponse by running
    all four agents in sequence via the compiled LangGraph.
    """

    def __init__(self):
        self._graph = _build_graph()

    def process(self, application: LoanApplication) -> LoanApplicationResponse:
        start_time = time.time()

        initial_state: LoanState = {
            "application": application.model_dump(mode="json"),
            "profile_analysis": None,
            "risk_analysis": None,
            "loan_decision": None,
            "compliance_action": None,
            "error": None,
            "step_log": [f"[Orchestrator] Processing application {application.applicant_id}"],
        }

        final_state = self._graph.invoke(initial_state)
        elapsed = round(time.time() - start_time, 2)

        if final_state.get("error"):
            return LoanApplicationResponse(
                application_id=application.applicant_id,
                processing_time_seconds=elapsed,
                status="error",
                error=final_state["error"],
            )

        profile = ApplicantProfileOutput(**final_state["profile_analysis"]) if final_state.get("profile_analysis") else None
        risk = FinancialRiskOutput(**final_state["risk_analysis"]) if final_state.get("risk_analysis") else None
        decision = LoanDecisionOutput(**final_state["loan_decision"]) if final_state.get("loan_decision") else None
        compliance = ComplianceActionOutput(**final_state["compliance_action"]) if final_state.get("compliance_action") else None

        return LoanApplicationResponse(
            application_id=application.applicant_id,
            profile_analysis=profile,
            risk_analysis=risk,
            loan_decision=decision,
            compliance_action=compliance,
            processing_time_seconds=elapsed,
            status="completed",
        )
