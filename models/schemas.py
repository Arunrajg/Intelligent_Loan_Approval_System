from pydantic import BaseModel, Field, field_validator
from typing import Optional, List
from datetime import datetime
from enum import Enum
import uuid


class EmploymentType(str, Enum):
    SALARIED = "salaried"
    SELF_EMPLOYED = "self_employed"
    UNEMPLOYED = "unemployed"
    RETIRED = "retired"
    STUDENT = "student"


class LoanDecisionEnum(str, Enum):
    APPROVED = "Approved"
    REJECTED = "Rejected"
    MANUAL_REVIEW = "Requires Manual Review"


class LoanApplication(BaseModel):
    applicant_id: str = Field(default_factory=lambda: f"APP-{uuid.uuid4().hex[:8].upper()}")
    age: int = Field(..., ge=18, le=100, description="Applicant age in years")
    income: float = Field(..., gt=0, description="Annual income in USD")
    employment_type: EmploymentType
    credit_score: int = Field(..., ge=300, le=850, description="FICO credit score")
    loan_amount: float = Field(..., gt=0, description="Requested loan amount in USD")
    tenure_months: int = Field(..., ge=6, le=360, description="Loan tenure in months")
    existing_liabilities: float = Field(..., ge=0, description="Total existing liabilities in USD")
    location: str = Field(..., min_length=2, description="City, State")
    timestamp: datetime = Field(default_factory=datetime.now)


class ApplicantProfileOutput(BaseModel):
    income_stability_score: float = Field(..., ge=0, le=100)
    employment_risk: str
    credit_history_summary: str
    application_completeness_flags: List[str] = Field(default_factory=list)
    raw_analysis: str = ""


class FinancialRiskOutput(BaseModel):
    debt_to_income_ratio: float
    credit_score_risk_level: str
    loan_amount_risk: str
    anomaly_detection: List[str] = Field(default_factory=list)
    reasoning: str


class LoanDecisionOutput(BaseModel):
    classification: LoanDecisionEnum
    risk_score: float = Field(..., ge=0, le=100)
    confidence_level: float = Field(..., ge=0, le=100)
    key_decision_factors: List[str] = Field(default_factory=list)
    explanation: str


class ComplianceActionOutput(BaseModel):
    action_taken: str
    notification_sent: bool
    case_id: str
    timestamp: datetime = Field(default_factory=datetime.now)
    summary: str


class LoanApplicationResponse(BaseModel):
    application_id: str
    profile_analysis: Optional[ApplicantProfileOutput] = None
    risk_analysis: Optional[FinancialRiskOutput] = None
    loan_decision: Optional[LoanDecisionOutput] = None
    compliance_action: Optional[ComplianceActionOutput] = None
    processing_time_seconds: float = 0.0
    status: str = "completed"
    error: Optional[str] = None
