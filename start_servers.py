"""
Start all four MCP servers as background subprocesses.
Run this BEFORE starting the API or UI.

Usage:
    python start_servers.py
"""
import subprocess
import sys
import time
import os
import signal
import atexit

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SERVERS = [
    {
        "name": "ApplicantDB MCP",
        "module": "mcp_servers.applicant_db_server",
        "port": 8001,
    },
    {
        "name": "RiskRulesDB MCP",
        "module": "mcp_servers.risk_rules_server",
        "port": 8002,
    },
    {
        "name": "DecisionSynthesis MCP",
        "module": "mcp_servers.decision_synthesis_server",
        "port": 8003,
    },
    {
        "name": "NotificationSystem MCP",
        "module": "mcp_servers.notification_server",
        "port": 8004,
    },
]

_processes = []


def cleanup():
    print("\nShutting down MCP servers...")
    for proc in _processes:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    print("All MCP servers stopped.")


atexit.register(cleanup)


def start_server(server_config: dict) -> subprocess.Popen:
    cmd = [
        sys.executable, "-m", server_config["module"]
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=BASE_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return proc


def main():
    print("=" * 55)
    print("  Intelligent Loan Approval System – MCP Servers")
    print("=" * 55)

    for server in SERVERS:
        print(f"  Starting {server['name']} on port {server['port']}...", end="", flush=True)
        proc = start_server(server)
        _processes.append(proc)
        time.sleep(1.5)  # allow server to bind port
        if proc.poll() is not None:
            print(f" FAILED (exit code {proc.returncode})")
            stderr = proc.stderr.read().decode()
            print(f"    Error: {stderr[:200]}")
        else:
            print(f" OK (PID {proc.pid})")

    print("\nAll MCP servers started. Press Ctrl+C to stop.\n")

    try:
        while True:
            time.sleep(5)
            for i, (server, proc) in enumerate(zip(SERVERS, _processes)):
                if proc.poll() is not None:
                    print(f"WARNING: {server['name']} (PID {proc.pid}) has stopped. Restarting...")
                    new_proc = start_server(server)
                    _processes[i] = new_proc
                    time.sleep(1.5)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")


if __name__ == "__main__":
    main()
