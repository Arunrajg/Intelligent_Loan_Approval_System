"""
Agent 1: Applicant Profile Agent
MCP Server: ApplicantDB (port 8001)

Responsibilities:
- Income Stability Score
- Employment Risk
- Credit History Summary
- Application Completeness Flags
"""
import json
import re
from typing import Any, Dict

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.base_agent import BaseAgent
from models.schemas import LoanApplication, ApplicantProfileOutput
import config

SYSTEM_PROMPT = """You are the Applicant Profile Agent in a multi-agent loan approval system.

Your role is to analyse the applicant's personal and financial profile using the tools available to you.

You MUST call ALL of the following tools before providing your final analysis:
1. get_income_stability_score – to calculate the income stability score
2. assess_employment_risk – to evaluate employment risk
3. summarize_credit_history – to summarise credit history
4. check_application_completeness – to validate application completeness

After calling all tools, provide your final analysis as a JSON object with EXACTLY these fields:
{
  "income_stability_score": <float 0-100>,
  "employment_risk": "<Low|Medium|High>",
  "credit_history_summary": "<string>",
  "application_completeness_flags": ["<flag1>", ...],
  "raw_analysis": "<comprehensive narrative analysis>"
}

Be thorough, precise, and base every claim on actual tool outputs.
Output ONLY the JSON object as your final response – no preamble, no markdown fences.
"""


class ApplicantProfileAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            mcp_server_url=config.APPLICANT_DB_URL,
            agent_name="ApplicantProfileAgent",
        )

    def analyse(self, application: LoanApplication) -> ApplicantProfileOutput:
        user_message = f"""Analyse the following loan application and use your tools to produce a complete profile assessment.

Applicant Data:
- Applicant ID: {application.applicant_id}
- Age: {application.age} years
- Annual Income: ${application.income:,.2f}
- Employment Type: {application.employment_type.value}
- Credit Score: {application.credit_score}
- Loan Amount Requested: ${application.loan_amount:,.2f}
- Loan Tenure: {application.tenure_months} months
- Existing Liabilities: ${application.existing_liabilities:,.2f}
- Location: {application.location}
- Application Timestamp: {application.timestamp.isoformat()}

Call all four profile analysis tools and return your structured JSON analysis."""

        raw_response = self.run(SYSTEM_PROMPT, user_message)

        return self._parse_response(raw_response)

    def _parse_response(self, raw: str) -> ApplicantProfileOutput:
        try:
            json_match = re.search(r'\{[\s\S]*\}', raw)
            if json_match:
                data = json.loads(json_match.group())
                return ApplicantProfileOutput(
                    income_stability_score=float(data.get("income_stability_score", 50)),
                    employment_risk=str(data.get("employment_risk", "Medium")),
                    credit_history_summary=str(data.get("credit_history_summary", "Unable to summarise")),
                    application_completeness_flags=list(data.get("application_completeness_flags", [])),
                    raw_analysis=str(data.get("raw_analysis", raw)),
                )
        except (json.JSONDecodeError, KeyError, ValueError):
            pass

        return ApplicantProfileOutput(
            income_stability_score=50.0,
            employment_risk="Medium",
            credit_history_summary="Profile analysis completed – see raw analysis for details.",
            application_completeness_flags=[],
            raw_analysis=raw,
        )
