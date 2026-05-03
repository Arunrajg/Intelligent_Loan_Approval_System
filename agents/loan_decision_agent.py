"""
Agent 3: Loan Decision Agent
MCP Server: DecisionSynthesis (port 8003)

Responsibilities:
- Classification (Approve / Reject / Requires Manual Review)
- Risk Score
- Confidence Level
- Key Decision Factors
- Explanation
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
    ApplicantProfileOutput,
    FinancialRiskOutput,
    LoanDecisionOutput,
    LoanDecisionEnum,
)
import config

SYSTEM_PROMPT = """You are the Loan Decision Agent in a multi-agent loan approval system.

Your role is to synthesise all prior analysis into a final, explainable loan decision.

You MUST call ALL of the following tools in order:
1. calculate_composite_risk_score – combine all risk signals into one score
2. determine_loan_classification – apply decision rules to produce Approved/Rejected/Requires Manual Review
3. generate_decision_explanation – create an auditable explanation for regulators and the applicant

After calling all tools, provide your final decision as a JSON object with EXACTLY these fields:
{
  "classification": "<Approved|Rejected|Requires Manual Review>",
  "risk_score": <float 0-100>,
  "confidence_level": <float 0-100>,
  "key_decision_factors": ["<factor1>", "<factor2>", ...],
  "explanation": "<full explanation narrative>"
}

Your decision must be fair, explainable, and consistent with the tool outputs.
Output ONLY the JSON object as your final response – no preamble, no markdown fences.
"""


class LoanDecisionAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            mcp_server_url=config.DECISION_SYNTHESIS_URL,
            agent_name="LoanDecisionAgent",
        )

    def decide(
        self,
        application: LoanApplication,
        profile_output: ApplicantProfileOutput,
        risk_output: FinancialRiskOutput,
    ) -> LoanDecisionOutput:
        # Derive numeric values for tool calls
        employment_risk_score_map = {"Low": 18, "Medium": 48, "High": 78}
        employment_risk_score = employment_risk_score_map.get(profile_output.employment_risk, 48)

        credit_risk_map = {
            "Very Low": 5, "Low": 15, "Low-Medium": 30,
            "Medium": 48, "Medium-High": 62, "High": 78, "Very High": 92,
        }
        credit_risk_index = credit_risk_map.get(risk_output.credit_score_risk_level, 48)

        loan_risk_map = {
            "Low": 15, "Low-Medium": 30, "Medium": 50, "High": 70, "Very High": 90,
        }
        loan_amount_risk_score = loan_risk_map.get(risk_output.loan_amount_risk, 50)

        high_severity_anomalies = sum(
            1 for a in risk_output.anomaly_detection
            if "High" in str(a)
        )
        total_anomalies = len(risk_output.anomaly_detection)
        application_is_complete = not any(
            "CRITICAL" in str(f) for f in profile_output.application_completeness_flags
        )

        user_message = f"""Synthesise the following loan analysis data into a final loan decision.

=== APPLICANT DATA ===
- Applicant ID: {application.applicant_id}
- Annual Income: ${application.income:,.2f}
- Credit Score: {application.credit_score}
- Loan Amount: ${application.loan_amount:,.2f}
- Tenure: {application.tenure_months} months
- Location: {application.location}

=== PROFILE ANALYSIS ===
- Income Stability Score: {profile_output.income_stability_score}/100
- Employment Risk: {profile_output.employment_risk}
- Credit History: {profile_output.credit_history_summary}
- Completeness Flags: {profile_output.application_completeness_flags}
- Application Complete: {application_is_complete}

=== FINANCIAL RISK ANALYSIS ===
- Debt-to-Income Ratio: {risk_output.debt_to_income_ratio:.1f}%
- Credit Score Risk Level: {risk_output.credit_score_risk_level}
- Loan Amount Risk: {risk_output.loan_amount_risk}
- Anomalies Detected: {total_anomalies} ({high_severity_anomalies} high-severity)
- Anomaly Details: {risk_output.anomaly_detection}

=== NUMERIC INPUTS FOR TOOLS ===
Use these values in your tool calls:
- income_stability_score: {profile_output.income_stability_score}
- employment_risk_score: {employment_risk_score}
- dti_ratio: {risk_output.debt_to_income_ratio}
- credit_risk_index: {credit_risk_index}
- loan_amount_risk_score: {loan_amount_risk_score}
- anomaly_count: {total_anomalies}
- high_severity_anomaly_count: {high_severity_anomalies}
- credit_score: {application.credit_score}
- loan_amount: {application.loan_amount}
- income: {application.income}
- application_is_complete: {application_is_complete}

Call all three decision tools and return your structured JSON decision."""

        raw_response = self.run(SYSTEM_PROMPT, user_message)
        return self._parse_response(raw_response)

    def _parse_response(self, raw: str) -> LoanDecisionOutput:
        try:
            json_match = re.search(r'\{[\s\S]*\}', raw)
            if json_match:
                data = json.loads(json_match.group())

                classification_raw = str(data.get("classification", "Requires Manual Review"))
                if classification_raw == "Approved":
                    classification = LoanDecisionEnum.APPROVED
                elif classification_raw == "Rejected":
                    classification = LoanDecisionEnum.REJECTED
                else:
                    classification = LoanDecisionEnum.MANUAL_REVIEW

                return LoanDecisionOutput(
                    classification=classification,
                    risk_score=float(data.get("risk_score", 50)),
                    confidence_level=float(data.get("confidence_level", 65)),
                    key_decision_factors=list(data.get("key_decision_factors", [])),
                    explanation=str(data.get("explanation", raw)),
                )
        except (json.JSONDecodeError, KeyError, ValueError):
            pass

        return LoanDecisionOutput(
            classification=LoanDecisionEnum.MANUAL_REVIEW,
            risk_score=50.0,
            confidence_level=65.0,
            key_decision_factors=["Analysis completed – manual review recommended"],
            explanation=raw,
        )
