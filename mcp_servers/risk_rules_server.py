"""
MCP Server: RiskRulesDB
Financial risk analysis tools based on debt-to-income ratio, credit risk,
loan amount risk, and anomaly detection.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastmcp import FastMCP
from typing import Dict, Any, List

mcp = FastMCP("RiskRulesDB")


@mcp.tool()
def calculate_debt_to_income_ratio(
    annual_income: float,
    existing_liabilities: float,
    loan_amount: float,
    tenure_months: int,
) -> Dict[str, Any]:
    """
    Calculate the Debt-to-Income (DTI) ratio including the new loan.
    DTI = (total monthly debt obligations / gross monthly income) × 100.
    Returns DTI value, category, and risk assessment.
    """
    if annual_income <= 0:
        return {
            "dti_ratio": 999.0,
            "dti_category": "Undefined",
            "risk_level": "Very High",
            "monthly_income": 0,
            "monthly_new_payment": 0,
            "total_monthly_obligations": 0,
            "interpretation": "Cannot calculate DTI – income is zero or negative",
        }

    monthly_income = annual_income / 12

    # Estimate monthly payment for existing liabilities (assume 5% avg rate, 3-year amortisation)
    monthly_existing = existing_liabilities * 0.03 if existing_liabilities > 0 else 0

    # Estimate monthly payment for new loan (simple amortisation approximation)
    if tenure_months > 0 and loan_amount > 0:
        monthly_rate = 0.07 / 12  # assumed 7% annual rate
        if monthly_rate > 0:
            monthly_new = loan_amount * (monthly_rate * (1 + monthly_rate) ** tenure_months) / (
                (1 + monthly_rate) ** tenure_months - 1
            )
        else:
            monthly_new = loan_amount / tenure_months
    else:
        monthly_new = 0

    total_monthly_obligations = monthly_existing + monthly_new
    dti = (total_monthly_obligations / monthly_income) * 100 if monthly_income > 0 else 100

    if dti < 20:
        category, risk = "Excellent", "Low"
        interpretation = "DTI is well within safe lending range"
    elif dti < 35:
        category, risk = "Good", "Low-Medium"
        interpretation = "DTI is acceptable – manageable debt load"
    elif dti < 43:
        category, risk = "Acceptable", "Medium"
        interpretation = "DTI approaching upper acceptable limit"
    elif dti < 50:
        category, risk = "Concerning", "High"
        interpretation = "DTI exceeds typical lender thresholds"
    else:
        category, risk = "Excessive", "Very High"
        interpretation = "DTI is dangerously high – likely to default"

    return {
        "dti_ratio": round(dti, 2),
        "dti_category": category,
        "risk_level": risk,
        "monthly_income": round(monthly_income, 2),
        "monthly_existing_obligations": round(monthly_existing, 2),
        "monthly_new_payment": round(monthly_new, 2),
        "total_monthly_obligations": round(total_monthly_obligations, 2),
        "interpretation": interpretation,
    }


@mcp.tool()
def evaluate_credit_score_risk(
    credit_score: int,
    loan_amount: float,
    income: float,
) -> Dict[str, Any]:
    """
    Evaluate credit score risk level, factoring in the loan amount relative to income.
    Returns risk level, numeric risk index, and descriptive interpretation.
    """
    if credit_score >= 800:
        base_risk, risk_label = 5, "Very Low"
    elif credit_score >= 740:
        base_risk, risk_label = 15, "Low"
    elif credit_score >= 670:
        base_risk, risk_label = 30, "Low-Medium"
    elif credit_score >= 620:
        base_risk, risk_label = 48, "Medium"
    elif credit_score >= 580:
        base_risk, risk_label = 62, "Medium-High"
    elif credit_score >= 500:
        base_risk, risk_label = 78, "High"
    else:
        base_risk, risk_label = 92, "Very High"

    # Large loan relative to income increases credit risk
    loan_to_income = loan_amount / income if income > 0 else 10
    if loan_to_income > 8:
        base_risk = min(100, base_risk + 12)
    elif loan_to_income > 5:
        base_risk = min(100, base_risk + 6)

    if base_risk >= 75:
        risk_label = "Very High"
    elif base_risk >= 55:
        risk_label = "High"
    elif base_risk >= 38:
        risk_label = "Medium"
    elif base_risk >= 20:
        risk_label = "Low-Medium"
    else:
        risk_label = "Low"

    historical_context = {
        "Very High": "Applicants in this range have >35% default rates historically",
        "High": "Applicants in this range have 15–35% default rates historically",
        "Medium": "Applicants in this range have 5–15% default rates historically",
        "Low-Medium": "Applicants in this range have 2–5% default rates historically",
        "Low": "Applicants in this range have <2% default rates historically",
    }

    return {
        "credit_score": credit_score,
        "credit_score_risk_level": risk_label,
        "credit_risk_index": round(base_risk, 1),
        "loan_to_income_ratio": round(loan_to_income, 2),
        "historical_default_context": historical_context.get(risk_label, ""),
        "recommendation": "Proceed" if base_risk < 55 else "Flag for review" if base_risk < 75 else "High caution",
    }


@mcp.tool()
def assess_loan_amount_risk(
    loan_amount: float,
    income: float,
    credit_score: int,
    tenure_months: int,
) -> Dict[str, Any]:
    """
    Assess the risk of the requested loan amount relative to income and creditworthiness.
    Returns loan amount risk level and supporting metrics.
    """
    loan_to_income = loan_amount / income if income > 0 else 999

    if loan_to_income < 2:
        amount_risk, amount_risk_score = "Low", 15
    elif loan_to_income < 4:
        amount_risk, amount_risk_score = "Low-Medium", 30
    elif loan_to_income < 6:
        amount_risk, amount_risk_score = "Medium", 50
    elif loan_to_income < 9:
        amount_risk, amount_risk_score = "High", 70
    else:
        amount_risk, amount_risk_score = "Very High", 90

    # Good credit score can partially offset high loan amount
    if credit_score >= 740 and loan_to_income < 7:
        amount_risk_score = max(0, amount_risk_score - 10)

    # Very short or very long tenure effects
    if tenure_months < 12:
        amount_risk_score = min(100, amount_risk_score + 10)
        notes = "Short tenure creates high monthly burden"
    elif tenure_months > 240:
        amount_risk_score = min(100, amount_risk_score + 5)
        notes = "Long tenure increases total interest exposure"
    else:
        notes = "Tenure is within standard range"

    affordable_max = income * 6 if credit_score >= 670 else income * 4
    exceeds_recommended = loan_amount > affordable_max

    return {
        "loan_amount": loan_amount,
        "loan_to_income_ratio": round(loan_to_income, 2),
        "loan_amount_risk": amount_risk,
        "loan_amount_risk_score": round(amount_risk_score, 1),
        "recommended_max_loan": round(affordable_max, 2),
        "exceeds_recommended_limit": exceeds_recommended,
        "tenure_notes": notes,
    }


@mcp.tool()
def detect_financial_anomalies(
    applicant_id: str,
    age: int,
    income: float,
    credit_score: int,
    loan_amount: float,
    existing_liabilities: float,
    employment_type: str,
    location: str,
) -> Dict[str, Any]:
    """
    Detect financial anomalies and red flags in the loan application.
    Returns a list of detected anomalies with severity levels.
    """
    anomalies: List[Dict[str, str]] = []

    # Income vs age anomaly
    if age < 22 and income > 150000:
        anomalies.append({
            "type": "Income-Age Mismatch",
            "severity": "Medium",
            "detail": f"Income of ${income:,.0f} at age {age} is unusually high – verify",
        })

    if employment_type.lower() == "unemployed" and income > 30000:
        anomalies.append({
            "type": "Employment-Income Conflict",
            "severity": "High",
            "detail": "Unemployed status conflicts with declared income",
        })

    if employment_type.lower() == "student" and income > 60000:
        anomalies.append({
            "type": "Student-Income Mismatch",
            "severity": "Medium",
            "detail": "Student status with high income – unusual pattern",
        })

    # Loan amount anomalies
    if loan_amount > income * 15:
        anomalies.append({
            "type": "Extreme Loan-to-Income",
            "severity": "High",
            "detail": f"Loan amount {loan_amount/income:.1f}× income far exceeds safe limits",
        })

    # Credit score vs liabilities anomaly
    if credit_score >= 750 and existing_liabilities > income * 2:
        anomalies.append({
            "type": "High Credit but High Liabilities",
            "severity": "Low",
            "detail": "Good credit score despite very high existing liabilities – monitor",
        })

    if credit_score < 450 and loan_amount > 50000:
        anomalies.append({
            "type": "Poor Credit – Large Loan",
            "severity": "High",
            "detail": "Very poor credit score combined with large loan request",
        })

    # Liabilities vs income
    if existing_liabilities > income * 3:
        anomalies.append({
            "type": "Extreme Liability Load",
            "severity": "High",
            "detail": f"Existing liabilities ({existing_liabilities/income:.1f}× income) severely overextended",
        })

    severity_order = {"High": 0, "Medium": 1, "Low": 2}
    anomalies.sort(key=lambda x: severity_order.get(x["severity"], 3))

    return {
        "applicant_id": applicant_id,
        "anomalies_detected": len(anomalies),
        "high_severity_count": sum(1 for a in anomalies if a["severity"] == "High"),
        "anomalies": anomalies,
        "overall_anomaly_status": (
            "Clean" if len(anomalies) == 0
            else "Minor Flags" if all(a["severity"] == "Low" for a in anomalies)
            else "Moderate Concerns" if not any(a["severity"] == "High" for a in anomalies)
            else "Significant Red Flags"
        ),
    }


if __name__ == "__main__":
    import config
    mcp.run(transport="sse", host="0.0.0.0", port=config.RISK_RULES_PORT)
