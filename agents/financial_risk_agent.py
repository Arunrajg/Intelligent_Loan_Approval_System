"""
Agent 2: Financial Risk Analysis Agent
MCP Server: RiskRulesDB (port 8002)

Responsibilities:
- Debt-to-Income Ratio
- Credit Score Risk Level
- Loan Amount Risk
- Anomaly Detection
- Reasoning
"""
import json
import re
from typing import Any, Dict

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.base_agent import BaseAgent
from models.schemas import LoanApplication, ApplicantProfileOutput, FinancialRiskOutput
import config

SYSTEM_PROMPT = """You are the Financial Risk Analysis Agent in a multi-agent loan approval system.

Your role is to conduct a thorough financial risk assessment using quantitative rules and thresholds.

You MUST call ALL of the following tools before providing your final analysis:
1. calculate_debt_to_income_ratio – compute the DTI ratio including the new loan payment
2. evaluate_credit_score_risk – assess credit score risk level
3. assess_loan_amount_risk – evaluate the risk of the requested loan amount
4. detect_financial_anomalies – check for red flags and anomalies

After calling all tools, provide your final analysis as a JSON object with EXACTLY these fields:
{
  "debt_to_income_ratio": <float>,
  "credit_score_risk_level": "<Low|Low-Medium|Medium|Medium-High|High|Very High>",
  "loan_amount_risk": "<Low|Low-Medium|Medium|High|Very High>",
  "anomaly_detection": ["<anomaly1>", ...],
  "reasoning": "<comprehensive financial risk reasoning narrative>"
}

Be analytical, cite specific numbers, and base every finding on tool outputs.
Output ONLY the JSON object as your final response – no preamble, no markdown fences.
"""


class FinancialRiskAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            mcp_server_url=config.RISK_RULES_URL,
            agent_name="FinancialRiskAgent",
        )

    def analyse(
        self,
        application: LoanApplication,
        profile_output: ApplicantProfileOutput,
    ) -> FinancialRiskOutput:
        user_message = f"""Conduct a comprehensive financial risk analysis for the following loan application.

Applicant Data:
- Applicant ID: {application.applicant_id}
- Age: {application.age}
- Annual Income: ${application.income:,.2f}
- Employment Type: {application.employment_type.value}
- Credit Score: {application.credit_score}
- Loan Amount: ${application.loan_amount:,.2f}
- Tenure: {application.tenure_months} months
- Existing Liabilities: ${application.existing_liabilities:,.2f}
- Location: {application.location}

Profile Analysis Results:
- Income Stability Score: {profile_output.income_stability_score}/100
- Employment Risk: {profile_output.employment_risk}
- Credit History: {profile_output.credit_history_summary}
- Completeness Flags: {profile_output.application_completeness_flags}

Call all four risk analysis tools and return your structured JSON risk assessment."""

        raw_response = self.run(SYSTEM_PROMPT, user_message)
        return self._parse_response(raw_response)

    def _parse_response(self, raw: str) -> FinancialRiskOutput:
        try:
            json_match = re.search(r'\{[\s\S]*\}', raw)
            if json_match:
                data = json.loads(json_match.group())
                return FinancialRiskOutput(
                    debt_to_income_ratio=float(data.get("debt_to_income_ratio", 0)),
                    credit_score_risk_level=str(data.get("credit_score_risk_level", "Medium")),
                    loan_amount_risk=str(data.get("loan_amount_risk", "Medium")),
                    anomaly_detection=list(data.get("anomaly_detection", [])),
                    reasoning=str(data.get("reasoning", raw)),
                )
        except (json.JSONDecodeError, KeyError, ValueError):
            pass

        return FinancialRiskOutput(
            debt_to_income_ratio=0.0,
            credit_score_risk_level="Medium",
            loan_amount_risk="Medium",
            anomaly_detection=[],
            reasoning=raw,
        )
