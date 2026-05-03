import os
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")

APPLICANT_DB_PORT = int(os.getenv("APPLICANT_DB_PORT", "8001"))
RISK_RULES_PORT = int(os.getenv("RISK_RULES_PORT", "8002"))
DECISION_SYNTHESIS_PORT = int(os.getenv("DECISION_SYNTHESIS_PORT", "8003"))
NOTIFICATION_PORT = int(os.getenv("NOTIFICATION_PORT", "8004"))
API_PORT = int(os.getenv("API_PORT", "8000"))

APPLICANT_DB_URL = f"http://localhost:{APPLICANT_DB_PORT}/sse"
RISK_RULES_URL = f"http://localhost:{RISK_RULES_PORT}/sse"
DECISION_SYNTHESIS_URL = f"http://localhost:{DECISION_SYNTHESIS_PORT}/sse"
NOTIFICATION_URL = f"http://localhost:{NOTIFICATION_PORT}/sse"

API_BASE_URL = f"http://localhost:{API_PORT}"
