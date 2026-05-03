"""
Main entry point for the Intelligent Loan Approval System.

Usage:
    # Start everything (MCP servers + API + UI) in separate windows:
    python main.py all

    # Individual components:
    python main.py mcp        # Start all 4 MCP servers
    python main.py api        # Start FastAPI service (port 8000)
    python main.py ui         # Start Streamlit UI (port 8501)

    # Direct test (no UI/API needed):
    python main.py test
"""
import sys
import os
import subprocess
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def start_mcp_servers():
    print("[+] Starting MCP servers...")
    return subprocess.Popen(
        [sys.executable, "start_servers.py"],
        cwd=BASE_DIR,
    )


def start_api():
    print("[+] Starting FastAPI service on port 8000...")
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.loan_service:app",
         "--host", "0.0.0.0", "--port", "8000", "--reload"],
        cwd=BASE_DIR,
    )


def start_ui():
    print("[+] Starting Streamlit UI on port 8501...")
    env = os.environ.copy()
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    return subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "ui/app.py",
         "--server.port", "8501",
         "--server.address", "0.0.0.0",
         "--server.headless", "true",
         "--browser.gatherUsageStats", "false"],
        cwd=BASE_DIR,
        stdin=subprocess.DEVNULL,
        env=env,
    )


def run_test():
    """Quick end-to-end test without starting UI/API (connects directly to MCP servers)."""
    print("=" * 60)
    print("  Intelligent Loan Approval System – Direct Test")
    print("=" * 60)

    # Ensure .env is loaded
    from dotenv import load_dotenv
    load_dotenv()

    from models.schemas import LoanApplication, EmploymentType
    from orchestration.loan_graph import LoanOrchestrator

    test_app = LoanApplication(
        applicant_id="TEST-001",
        age=35,
        income=85000.0,
        employment_type=EmploymentType.SALARIED,
        credit_score=710,
        loan_amount=45000.0,
        tenure_months=60,
        existing_liabilities=12000.0,
        location="Chicago, IL",
    )

    print(f"\nTest Application: {test_app.applicant_id}")
    print(f"  Income: ${test_app.income:,.0f}/yr | Credit: {test_app.credit_score}")
    print(f"  Loan: ${test_app.loan_amount:,.0f} over {test_app.tenure_months} months")
    print(f"\nRunning orchestration pipeline...\n")

    orchestrator = LoanOrchestrator()
    result = orchestrator.process(test_app)

    print(f"Processing time: {result.processing_time_seconds:.1f}s")

    if result.loan_decision:
        print(f"\n{'='*40}")
        print(f"  DECISION: {result.loan_decision.classification.value}")
        print(f"  Risk Score: {result.loan_decision.risk_score:.1f}/100")
        print(f"  Confidence: {result.loan_decision.confidence_level:.1f}%")
        print(f"{'='*40}")
        print(f"\nExplanation:\n{result.loan_decision.explanation}")
    else:
        print(f"Error: {result.error}")

    if result.compliance_action:
        print(f"\nCompliance Case ID: {result.compliance_action.case_id}")
        print(f"Notification Sent: {result.compliance_action.notification_sent}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "help"

    if mode == "all":
        print("Starting all components of the Loan Approval System...\n")
        processes = []

        mcp_proc = start_mcp_servers()
        processes.append(mcp_proc)
        print("  Waiting for MCP servers to initialise...")
        time.sleep(6)

        api_proc = start_api()
        processes.append(api_proc)
        time.sleep(3)

        ui_proc = start_ui()
        processes.append(ui_proc)

        print("\n" + "=" * 60)
        print("  All services started!")
        print("  Streamlit UI: http://localhost:8501")
        print("  FastAPI docs: http://localhost:8000/docs")
        print("  MCP servers:  ports 8001–8004")
        print("  Press Ctrl+C to stop all services")
        print("=" * 60)

        try:
            for proc in processes:
                proc.wait()
        except KeyboardInterrupt:
            print("\nStopping all services...")
            for proc in processes:
                proc.terminate()

    elif mode == "mcp":
        proc = start_mcp_servers()
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()

    elif mode == "api":
        proc = start_api()
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()

    elif mode == "ui":
        proc = start_ui()
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()

    elif mode == "test":
        run_test()

    else:
        print(__doc__)
        print("\nAvailable commands:")
        print("  python main.py all    – Start everything")
        print("  python main.py mcp    – Start MCP servers only")
        print("  python main.py api    – Start FastAPI only")
        print("  python main.py ui     – Start Streamlit UI only")
        print("  python main.py test   – Run a direct test (requires MCP servers)")


if __name__ == "__main__":
    main()
