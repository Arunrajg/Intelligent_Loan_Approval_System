"""
MCP Server: DecisionSynthesis
Tools for synthesizing loan approval decisions from risk signals.
Implements weighted scoring rules and decision thresholds.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastmcp import FastMCP
from typing import Dict, Any, List

mcp = FastMCP("DecisionSynthesis")


@mcp.tool()
def calculate_composite_risk_score(
    income_stability_score: float,
    employment_risk_score: float,
    dti_ratio: float,
    credit_risk_index: float,
    loan_amount_risk_score: float,
    anomaly_count: int,
    high_severity_anomaly_count: int,
) -> Dict[str, Any]:
    """
    Compute a composite risk score (0–100, higher = riskier) from all agent signals.
    Uses a weighted formula aligned with industry lending standards.
    """
    # Convert income stability (higher = better) to risk metric
    income_risk = max(0, 100 - income_stability_score)

    # Normalise DTI (50%+ = max risk)
    dti_risk = min(100, (dti_ratio / 50) * 100)

    # Weighted combination
    weights = {
        "credit_risk": 0.30,
        "dti_risk": 0.25,
        "loan_amount_risk": 0.20,
        "income_risk": 0.15,
        "employment_risk": 0.10,
    }

    weighted_score = (
        weights["credit_risk"] * credit_risk_index
        + weights["dti_risk"] * dti_risk
        + weights["loan_amount_risk"] * loan_amount_risk_score
        + weights["income_risk"] * income_risk
        + weights["employment_risk"] * employment_risk_score
    )

    # Anomaly penalties
    anomaly_penalty = (anomaly_count * 3) + (high_severity_anomaly_count * 8)
    composite_score = min(100, weighted_score + anomaly_penalty)

    if composite_score < 25:
        risk_band = "Low Risk"
    elif composite_score < 45:
        risk_band = "Moderate Risk"
    elif composite_score < 65:
        risk_band = "High Risk"
    else:
        risk_band = "Very High Risk"

    return {
        "composite_risk_score": round(composite_score, 2),
        "risk_band": risk_band,
        "component_breakdown": {
            "credit_risk_contribution": round(weights["credit_risk"] * credit_risk_index, 2),
            "dti_contribution": round(weights["dti_risk"] * dti_risk, 2),
            "loan_amount_contribution": round(weights["loan_amount_risk"] * loan_amount_risk_score, 2),
            "income_stability_contribution": round(weights["income_risk"] * income_risk, 2),
            "employment_contribution": round(weights["employment_risk"] * employment_risk_score, 2),
            "anomaly_penalty": round(anomaly_penalty, 2),
        },
    }


@mcp.tool()
def determine_loan_classification(
    composite_risk_score: float,
    dti_ratio: float,
    credit_score: int,
    income_stability_score: float,
    high_severity_anomaly_count: int,
    application_is_complete: bool,
) -> Dict[str, Any]:
    """
    Apply rule-based decision logic to classify the loan as Approved, Rejected,
    or Requires Manual Review based on composite risk and hard stop criteria.
    Returns classification, key factors, and a preliminary explanation.
    """
    hard_reject_reasons: List[str] = []
    soft_concerns: List[str] = []
    positive_factors: List[str] = []

    # Hard reject conditions
    if not application_is_complete:
        hard_reject_reasons.append("Application has critical completeness failures")
    if dti_ratio > 55:
        hard_reject_reasons.append(f"DTI ratio {dti_ratio:.1f}% exceeds maximum threshold (55%)")
    if credit_score < 450:
        hard_reject_reasons.append(f"Credit score {credit_score} below minimum threshold (450)")
    if high_severity_anomaly_count >= 2:
        hard_reject_reasons.append(f"{high_severity_anomaly_count} high-severity anomalies detected")
    if composite_risk_score > 78:
        hard_reject_reasons.append(f"Composite risk score {composite_risk_score:.1f} exceeds rejection threshold (78)")

    # Soft concerns (push toward manual review)
    if 43 <= dti_ratio <= 55:
        soft_concerns.append(f"DTI ratio {dti_ratio:.1f}% is elevated (threshold 43%)")
    if 450 <= credit_score < 580:
        soft_concerns.append(f"Credit score {credit_score} indicates poor credit history")
    if high_severity_anomaly_count == 1:
        soft_concerns.append("One high-severity anomaly requires manual investigation")
    if income_stability_score < 35:
        soft_concerns.append("Low income stability warrants human review")
    if 55 <= composite_risk_score <= 78:
        soft_concerns.append("Composite risk in borderline zone")

    # Positive factors
    if credit_score >= 740:
        positive_factors.append(f"Strong credit score ({credit_score})")
    if dti_ratio < 28:
        positive_factors.append(f"Healthy DTI ratio ({dti_ratio:.1f}%)")
    if income_stability_score >= 70:
        positive_factors.append(f"High income stability score ({income_stability_score:.0f}/100)")
    if composite_risk_score < 30:
        positive_factors.append("Low overall risk profile")

    # Classification logic
    if hard_reject_reasons:
        classification = "Rejected"
        confidence = min(99, 80 + len(hard_reject_reasons) * 5)
        key_factors = hard_reject_reasons + soft_concerns
    elif soft_concerns:
        classification = "Requires Manual Review"
        confidence = 65 + min(20, len(positive_factors) * 5)
        key_factors = soft_concerns + positive_factors
    else:
        classification = "Approved"
        confidence = min(99, 70 + len(positive_factors) * 6 - int(composite_risk_score / 5))
        key_factors = positive_factors

    return {
        "classification": classification,
        "confidence_level": round(confidence, 1),
        "key_decision_factors": key_factors[:6],
        "hard_reject_reasons": hard_reject_reasons,
        "soft_concerns": soft_concerns,
        "positive_factors": positive_factors,
        "decision_rationale": f"{classification} based on composite risk score of {composite_risk_score:.1f} ({len(hard_reject_reasons)} hard stop(s), {len(soft_concerns)} concern(s))",
    }


@mcp.tool()
def generate_decision_explanation(
    classification: str,
    composite_risk_score: float,
    credit_score: int,
    dti_ratio: float,
    loan_amount: float,
    income: float,
    key_factors: List[str],
) -> Dict[str, Any]:
    """
    Generate a structured, auditable explanation of the loan decision
    for regulatory compliance and applicant communication.
    """
    loan_to_income = round(loan_amount / income, 2) if income > 0 else 0

    if classification == "Approved":
        opening = f"Loan application has been APPROVED with a composite risk score of {composite_risk_score:.1f}/100."
        next_steps = [
            "Proceed to document verification and KYC completion",
            "Formal offer letter will be generated within 1 business day",
            "Applicant will receive approval notification with terms and conditions",
        ]
        regulatory_note = "Application meets all lending criteria under standard policy."
    elif classification == "Rejected":
        opening = f"Loan application has been REJECTED. Composite risk score: {composite_risk_score:.1f}/100."
        next_steps = [
            "Adverse action notice will be sent to applicant within 3 business days",
            "Applicant may re-apply after 90 days or upon improving creditworthiness",
            "Credit counselling resources will be provided",
        ]
        regulatory_note = "Rejection is based on objective risk criteria per fair lending policy."
    else:
        opening = f"Loan application requires MANUAL REVIEW. Composite risk score: {composite_risk_score:.1f}/100."
        next_steps = [
            "Case forwarded to senior credit analyst for manual assessment",
            "Applicant may be contacted for additional documentation",
            "Decision expected within 3–5 business days",
        ]
        regulatory_note = "Manual review initiated per policy for borderline risk profiles."

    metrics_summary = (
        f"Key metrics: Credit Score {credit_score}, DTI {dti_ratio:.1f}%, "
        f"Loan-to-Income {loan_to_income:.1f}×."
    )

    explanation = f"{opening} {metrics_summary} Primary decision factors: {'; '.join(key_factors[:3])}."

    return {
        "explanation": explanation,
        "opening_statement": opening,
        "metrics_summary": metrics_summary,
        "next_steps": next_steps,
        "regulatory_note": regulatory_note,
        "compliance_ready": True,
    }


if __name__ == "__main__":
    import config
    mcp.run(transport="sse", host="0.0.0.0", port=config.DECISION_SYNTHESIS_PORT)
