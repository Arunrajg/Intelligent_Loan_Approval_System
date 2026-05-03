"""
MCP Server: ApplicantDB
Handles applicant profile analysis tools.
Exposes tools for income stability, employment risk, credit history, and completeness checks.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastmcp import FastMCP
from typing import Dict, Any, List

mcp = FastMCP("ApplicantDB")


@mcp.tool()
def get_income_stability_score(
    income: float,
    employment_type: str,
    age: int,
    tenure_months: int,
) -> Dict[str, Any]:
    """
    Calculate an income stability score (0-100) based on annual income,
    employment type, age, and requested loan tenure.
    Higher score = more stable income.
    """
    if income >= 120000:
        base_score = 92
    elif income >= 80000:
        base_score = 82
    elif income >= 55000:
        base_score = 70
    elif income >= 35000:
        base_score = 55
    elif income >= 20000:
        base_score = 38
    else:
        base_score = 18

    employment_modifiers = {
        "salaried": 8,
        "self_employed": -5,
        "retired": 3,
        "unemployed": -35,
        "student": -25,
    }
    emp_modifier = employment_modifiers.get(employment_type.lower(), 0)

    if 25 <= age <= 54:
        age_modifier = 5
    elif 22 <= age < 25 or 55 <= age <= 64:
        age_modifier = 0
    else:
        age_modifier = -8

    # Long tenure on unstable income is riskier
    tenure_modifier = -5 if tenure_months > 120 and employment_type.lower() in ("self_employed", "unemployed", "student") else 0

    score = min(100.0, max(0.0, base_score + emp_modifier + age_modifier + tenure_modifier))

    if score >= 75:
        interpretation = "High – stable income expected"
    elif score >= 50:
        interpretation = "Moderate – some income variability"
    elif score >= 30:
        interpretation = "Low – income instability likely"
    else:
        interpretation = "Very Low – significant income risk"

    return {
        "income_stability_score": round(score, 1),
        "base_score": base_score,
        "employment_modifier": emp_modifier,
        "age_modifier": age_modifier,
        "tenure_modifier": tenure_modifier,
        "interpretation": interpretation,
    }


@mcp.tool()
def assess_employment_risk(
    employment_type: str,
    age: int,
    income: float,
) -> Dict[str, Any]:
    """
    Assess employment risk (Low / Medium / High) given employment type, age, and income.
    Returns a risk level, numeric risk score, and a list of contributing risk factors.
    """
    high_risk_types = {"unemployed", "student"}
    medium_risk_types = {"self_employed"}
    low_risk_types = {"salaried", "retired"}

    emp_lower = employment_type.lower()

    if emp_lower in high_risk_types:
        risk_level = "High"
        risk_score = 78
    elif emp_lower in medium_risk_types:
        risk_level = "Medium"
        risk_score = 48
    else:
        risk_level = "Low"
        risk_score = 18

    risk_factors = [f"Employment type: {employment_type}"]

    if income >= 100000:
        risk_score = max(0, risk_score - 12)
        risk_factors.append("High income offsets employment risk")
    elif income < 18000:
        risk_score = min(100, risk_score + 18)
        risk_factors.append("Very low income amplifies employment risk")
    elif income < 35000:
        risk_score = min(100, risk_score + 8)
        risk_factors.append("Below-average income increases risk")

    if age < 22:
        risk_score = min(100, risk_score + 10)
        risk_factors.append("Young applicant – limited employment track record")
    elif age > 62:
        risk_score = min(100, risk_score + 5)
        risk_factors.append("Near retirement age – future income uncertainty")

    # Re-evaluate level after adjustments
    if risk_score >= 65:
        risk_level = "High"
    elif risk_score >= 35:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "employment_risk": risk_level,
        "employment_risk_score": round(risk_score, 1),
        "employment_type": employment_type,
        "risk_factors": risk_factors,
    }


@mcp.tool()
def summarize_credit_history(
    credit_score: int,
    existing_liabilities: float,
    income: float,
) -> Dict[str, Any]:
    """
    Produce a credit history summary from the credit score and existing liabilities.
    Returns a human-readable summary, credit grade, risk level, and liability-to-income ratio.
    """
    if credit_score >= 800:
        credit_grade, credit_risk = "Exceptional", "Very Low"
    elif credit_score >= 740:
        credit_grade, credit_risk = "Very Good", "Low"
    elif credit_score >= 670:
        credit_grade, credit_risk = "Good", "Low-Medium"
    elif credit_score >= 580:
        credit_grade, credit_risk = "Fair", "Medium"
    elif credit_score >= 500:
        credit_grade, credit_risk = "Poor", "High"
    else:
        credit_grade, credit_risk = "Very Poor", "Very High"

    liability_to_income = round((existing_liabilities / income * 100) if income > 0 else 100.0, 2)

    if liability_to_income < 15:
        liability_status = "Healthy – minimal outstanding obligations"
    elif liability_to_income < 30:
        liability_status = "Manageable – reasonable existing debt load"
    elif liability_to_income < 50:
        liability_status = "Concerning – significant existing liabilities"
    else:
        liability_status = "Overextended – liabilities exceed safe thresholds"

    summary = (
        f"Credit Score {credit_score} ({credit_grade}) indicates {credit_risk} credit risk. "
        f"Existing liabilities are {liability_to_income:.1f}% of annual income – {liability_status}. "
        f"{'Adequate' if liability_to_income < 40 else 'Limited'} headroom for new debt obligations."
    )

    return {
        "credit_history_summary": summary,
        "credit_grade": credit_grade,
        "credit_risk": credit_risk,
        "liability_to_income_ratio": liability_to_income,
        "liability_status": liability_status,
    }


@mcp.tool()
def check_application_completeness(
    applicant_id: str,
    age: int,
    income: float,
    employment_type: str,
    credit_score: int,
    loan_amount: float,
    tenure_months: int,
    existing_liabilities: float,
    location: str,
) -> Dict[str, Any]:
    """
    Validate and check the completeness of a loan application.
    Returns flags for critical issues, warnings, and an overall completeness score.
    """
    flags: List[str] = []
    warnings: List[str] = []

    if age < 18:
        flags.append("CRITICAL: Applicant is under 18 years old")
    elif age < 21:
        warnings.append("WARNING: Applicant under 21 – limited credit history expected")
    elif age > 70:
        warnings.append("WARNING: Applicant age may limit eligible tenure options")

    if income <= 0:
        flags.append("CRITICAL: No income reported")
    elif income < 15000:
        warnings.append("WARNING: Annual income below recommended minimum ($15,000)")

    if credit_score < 300 or credit_score > 850:
        flags.append("CRITICAL: Credit score out of valid range (300–850)")
    elif credit_score < 500:
        warnings.append("WARNING: Very low credit score – high default risk")

    if loan_amount <= 0:
        flags.append("CRITICAL: Loan amount must be greater than zero")
    elif loan_amount > income * 12:
        warnings.append("WARNING: Loan amount exceeds 12× annual income")

    if tenure_months < 6 or tenure_months > 360:
        flags.append("CRITICAL: Tenure must be between 6 and 360 months")

    if existing_liabilities < 0:
        flags.append("CRITICAL: Existing liabilities cannot be negative")

    if not location or len(location.strip()) < 2:
        warnings.append("WARNING: Location not specified")

    is_complete = len(flags) == 0
    completeness_score = max(0, 100 - len(flags) * 25 - len(warnings) * 7)

    return {
        "is_complete": is_complete,
        "critical_flags": flags,
        "warnings": warnings,
        "completeness_score": completeness_score,
        "applicant_id": applicant_id,
    }


if __name__ == "__main__":
    import config
    mcp.run(transport="sse", host="0.0.0.0", port=config.APPLICANT_DB_PORT)
