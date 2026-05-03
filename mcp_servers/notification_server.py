"""
MCP Server: NotificationSystem
Compliance and action orchestration tools.
Handles case creation, notifications, audit logging, and action dispatch.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastmcp import FastMCP
from typing import Dict, Any, List
from datetime import datetime
import uuid

mcp = FastMCP("NotificationSystem")

# In-memory action log (in production this would be a database)
_action_log: List[Dict[str, Any]] = []


@mcp.tool()
def create_case(
    applicant_id: str,
    classification: str,
    risk_score: float,
    loan_amount: float,
) -> Dict[str, Any]:
    """
    Create a compliance case record for the loan application decision.
    Returns a unique case ID and metadata for audit trail.
    """
    prefix_map = {
        "Approved": "APPR",
        "Rejected": "RJCT",
        "Requires Manual Review": "REVW",
    }
    prefix = prefix_map.get(classification, "CASE")
    case_id = f"{prefix}-{uuid.uuid4().hex[:8].upper()}"
    timestamp = datetime.now().isoformat()

    case_record = {
        "case_id": case_id,
        "applicant_id": applicant_id,
        "classification": classification,
        "risk_score": risk_score,
        "loan_amount": loan_amount,
        "created_at": timestamp,
        "status": "Open",
    }
    _action_log.append({"type": "case_created", "data": case_record, "timestamp": timestamp})

    return {
        "case_id": case_id,
        "applicant_id": applicant_id,
        "created_at": timestamp,
        "case_status": "Open",
        "message": f"Compliance case {case_id} created for applicant {applicant_id}",
    }


@mcp.tool()
def send_decision_notification(
    applicant_id: str,
    case_id: str,
    classification: str,
    loan_amount: float,
    explanation: str,
    next_steps: List[str],
) -> Dict[str, Any]:
    """
    Send a decision notification to the applicant and relevant internal teams.
    Returns notification delivery status and timestamp.
    """
    timestamp = datetime.now().isoformat()

    channels = ["email"]
    if classification == "Requires Manual Review":
        channels.append("internal_analyst_queue")
    elif classification == "Rejected":
        channels.append("adverse_action_system")
    elif classification == "Approved":
        channels.append("loan_processing_system")

    notification_record = {
        "case_id": case_id,
        "applicant_id": applicant_id,
        "classification": classification,
        "channels_notified": channels,
        "sent_at": timestamp,
        "explanation_included": bool(explanation),
        "next_steps_included": len(next_steps) > 0,
    }
    _action_log.append({"type": "notification_sent", "data": notification_record, "timestamp": timestamp})

    subject_map = {
        "Approved": f"Your loan application for ${loan_amount:,.2f} has been APPROVED",
        "Rejected": f"Update on your loan application for ${loan_amount:,.2f}",
        "Requires Manual Review": f"Your loan application is under review",
    }

    return {
        "notification_sent": True,
        "channels": channels,
        "sent_at": timestamp,
        "subject": subject_map.get(classification, "Loan Application Update"),
        "applicant_id": applicant_id,
        "case_id": case_id,
        "message": f"Notification dispatched via {', '.join(channels)}",
    }


@mcp.tool()
def log_compliance_action(
    case_id: str,
    applicant_id: str,
    action: str,
    classification: str,
    risk_score: float,
    agent_summary: str,
) -> Dict[str, Any]:
    """
    Write an immutable compliance audit log entry for the loan decision.
    Returns a log entry ID and confirmation.
    """
    timestamp = datetime.now().isoformat()
    log_id = f"LOG-{uuid.uuid4().hex[:10].upper()}"

    log_entry = {
        "log_id": log_id,
        "case_id": case_id,
        "applicant_id": applicant_id,
        "action": action,
        "classification": classification,
        "risk_score": risk_score,
        "agent_summary": agent_summary,
        "logged_at": timestamp,
        "immutable": True,
        "regulatory_compliant": True,
    }
    _action_log.append({"type": "compliance_log", "data": log_entry, "timestamp": timestamp})

    return {
        "log_id": log_id,
        "case_id": case_id,
        "logged_at": timestamp,
        "action_recorded": action,
        "audit_trail_length": len(_action_log),
        "message": f"Compliance action '{action}' logged under case {case_id}",
    }


@mcp.tool()
def get_action_summary(
    case_id: str,
    applicant_id: str,
    classification: str,
    loan_amount: float,
    risk_score: float,
    notification_sent: bool,
    log_id: str,
) -> Dict[str, Any]:
    """
    Produce a final summary of all compliance actions taken for the loan case.
    Returns a structured summary suitable for the orchestrator's final response.
    """
    timestamp = datetime.now().isoformat()

    action_map = {
        "Approved": "Loan approved – forwarded to loan processing and KYC teams",
        "Rejected": "Loan rejected – adverse action notice queued for delivery",
        "Requires Manual Review": "Case escalated to senior credit analyst queue",
    }
    action_taken = action_map.get(classification, "Status updated in loan management system")

    summary = (
        f"Case {case_id} for applicant {applicant_id}: {classification}. "
        f"Loan amount: ${loan_amount:,.2f}. Risk score: {risk_score:.1f}/100. "
        f"Notification {'dispatched' if notification_sent else 'pending'}. "
        f"Audit log entry: {log_id}."
    )

    return {
        "action_taken": action_taken,
        "notification_sent": notification_sent,
        "case_id": case_id,
        "log_id": log_id,
        "timestamp": timestamp,
        "summary": summary,
        "compliance_status": "Compliant",
        "processing_complete": True,
    }


if __name__ == "__main__":
    import config
    mcp.run(transport="sse", host="0.0.0.0", port=config.NOTIFICATION_PORT)
