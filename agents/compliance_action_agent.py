"""
Agent 4: Compliance & Action Orchestrator Agent
MCP Server: NotificationSystem (port 8004)

Responsibilities:
- Action Taken
- Notification Sent
- Case ID
- Timestamp
- Summary
"""
import json
import re
from typing import Any, Dict

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.base_agent import BaseAgent
from models.schemas import (
    LoanApplication,
    LoanDecisionOutput,
    ComplianceActionOutput,
)
import config

SYSTEM_PROMPT = """You are the Compliance & Action Orchestrator Agent in a multi-agent loan approval system.

Your role is to execute all required compliance actions, notifications, and audit logging after the loan decision has been made.

You MUST call ALL of the following tools in order:
1. create_case – create a compliance case record with a unique case ID
2. send_decision_notification – dispatch the decision to the applicant and relevant teams
3. log_compliance_action – write an immutable audit log entry
4. get_action_summary – produce the final compliance action summary

After calling all tools, provide your compliance report as a JSON object with EXACTLY these fields:
{
  "action_taken": "<description of action taken>",
  "notification_sent": <true|false>,
  "case_id": "<CASE-ID>",
  "timestamp": "<ISO timestamp>",
  "summary": "<complete compliance summary>"
}

Ensure every step is properly logged for regulatory compliance.
Output ONLY the JSON object as your final response – no preamble, no markdown fences.
"""


class ComplianceActionAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            mcp_server_url=config.NOTIFICATION_URL,
            agent_name="ComplianceActionAgent",
        )

    def execute(
        self,
        application: LoanApplication,
        decision: LoanDecisionOutput,
    ) -> ComplianceActionOutput:
        classification = decision.classification.value
        next_steps_map = {
            "Approved": [
                "Proceed to document verification and KYC completion",
                "Formal offer letter will be generated within 1 business day",
                "Applicant will receive approval notification with terms and conditions",
            ],
            "Rejected": [
                "Adverse action notice will be sent to applicant within 3 business days",
                "Applicant may re-apply after 90 days or upon improving creditworthiness",
                "Credit counselling resources will be provided",
            ],
            "Requires Manual Review": [
                "Case forwarded to senior credit analyst for manual assessment",
                "Applicant may be contacted for additional documentation",
                "Decision expected within 3–5 business days",
            ],
        }
        next_steps = next_steps_map.get(classification, [])

        user_message = f"""Execute all compliance actions for the following completed loan decision.

=== LOAN DECISION ===
- Applicant ID: {application.applicant_id}
- Classification: {classification}
- Risk Score: {decision.risk_score:.1f}/100
- Confidence Level: {decision.confidence_level:.1f}%
- Loan Amount: ${application.loan_amount:,.2f}
- Loan Tenure: {application.tenure_months} months
- Applicant Location: {application.location}
- Application Timestamp: {application.timestamp.isoformat()}

=== DECISION EXPLANATION ===
{decision.explanation}

=== KEY DECISION FACTORS ===
{chr(10).join(f"- {f}" for f in decision.key_decision_factors)}

=== NEXT STEPS ===
{chr(10).join(f"- {s}" for s in next_steps)}

Call all four compliance tools in order (create_case → send_decision_notification → log_compliance_action → get_action_summary).
The notification next_steps list is: {next_steps}
The explanation for the notification is: "{decision.explanation[:300]}"

Return your structured JSON compliance report."""

        raw_response = self.run(SYSTEM_PROMPT, user_message)
        return self._parse_response(raw_response, application.timestamp.isoformat())

    def _parse_response(self, raw: str, fallback_timestamp: str) -> ComplianceActionOutput:
        from datetime import datetime

        try:
            json_match = re.search(r'\{[\s\S]*\}', raw)
            if json_match:
                data = json.loads(json_match.group())
                ts_raw = data.get("timestamp", fallback_timestamp)
                try:
                    ts = datetime.fromisoformat(ts_raw)
                except ValueError:
                    ts = datetime.now()

                return ComplianceActionOutput(
                    action_taken=str(data.get("action_taken", "Action recorded")),
                    notification_sent=bool(data.get("notification_sent", True)),
                    case_id=str(data.get("case_id", "CASE-UNKNOWN")),
                    timestamp=ts,
                    summary=str(data.get("summary", raw)),
                )
        except (json.JSONDecodeError, KeyError, ValueError):
            pass

        return ComplianceActionOutput(
            action_taken="Compliance action executed",
            notification_sent=True,
            case_id="CASE-FALLBACK",
            timestamp=datetime.now(),
            summary=raw,
        )
