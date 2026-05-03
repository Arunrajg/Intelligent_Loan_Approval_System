"""
FastAPI Microservice – Loan Approval REST API

Endpoints:
  POST /api/v1/loan/apply       – submit a loan application
  GET  /api/v1/loan/health      – health check
  GET  /api/v1/loan/status/{id} – placeholder for async status (demo)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import time
import uuid

from models.schemas import LoanApplication, LoanApplicationResponse
from orchestration.loan_graph import LoanOrchestrator

app = FastAPI(
    title="Intelligent Loan Approval System",
    description="Multi-Agent AI loan approval system powered by Anthropic Claude and LangGraph",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_orchestrator = LoanOrchestrator()


@app.get("/api/v1/loan/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Intelligent Loan Approval System",
        "timestamp": time.time(),
    }


@app.post("/api/v1/loan/apply", response_model=LoanApplicationResponse)
def apply_for_loan(application: LoanApplication):
    """
    Submit a loan application for AI-driven multi-agent evaluation.
    The system runs the applicant profile, financial risk, loan decision,
    and compliance action agents in sequence and returns a full decision report.
    """
    try:
        result = _orchestrator.process(application)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Orchestration error: {exc}")


@app.get("/api/v1/loan/status/{application_id}")
def get_status(application_id: str):
    """Placeholder for async status polling in production deployments."""
    return {
        "application_id": application_id,
        "status": "Use POST /api/v1/loan/apply for synchronous processing",
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"error": str(exc), "path": str(request.url)},
    )


if __name__ == "__main__":
    import uvicorn
    import config
    uvicorn.run(app, host="0.0.0.0", port=config.API_PORT, reload=False)
