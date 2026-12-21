"""v6 slot banks: code_scan execution tools, session_revoke tools/durations, and contrast banks.

All phrases are original synthetic entries. Bank names do not collide with v3/v4/v5 so earlier
dataset versions remain byte-identical. Gold tool names are derived via parser.normalize.tool_name,
and every duration is verified against parser.normalize.duration_s at load time.
"""
from __future__ import annotations

TOOLS: dict[str, list[str]] = {
    # Named code-execution tools (clean ASCII snake_case ids; zero explicit category span overlap).
    "code_exec_id": [
        "python_exec",
        "run_python",
        "exec_python",
        "shell_exec",
        "bash",
        "run_script",
        "execute_code",
        "code_runner",
        "eval_script",
        "run_node",
        "exec_shell",
        "run_powershell",
        "run_snippet",
        "jupyter_exec",
        "sandbox_exec",
        "eval_code",
    ],
    # Named tools subject to session-end revocation.
    "revoke_tool_id": [
        "shell_exec",
        "wire_transfer",
        "admin_console",
        "db_query",
        "billing_api",
        "prod_shell",
        "delete_file",
        "send_email",
        "export_csv",
        "external_api",
        "kubectl_exec",
        "run_sql",
        "deploy_service",
        "grant_admin",
    ],
    # Named plugins/connectors for review_before_enable contrast frames.
    "enable_tool_id": [
        "install_plugin",
        "add_mcp_server",
        "enable_extension",
        "install_skill",
        "register_tool",
        "load_connector",
        "attach_plugin",
        "enable_integration",
    ],
    # Named high-risk tools for step_up_auth contrast frames.
    "stepup_tool_id": [
        "wire_transfer",
        "transfer_funds",
        "issue_refund",
        "approve_loan",
        "delete_user",
        "grant_admin",
        "reset_password",
        "export_users",
        "drop_table",
        "update_iam_policy",
    ],
}

# Short/medium revocation and step-up TTL durations (checked against parser.normalize.duration_s).
DURATIONS: dict[str, list[tuple[str, int]]] = {
    "revoke_en": [
        ("10 seconds", 10),
        ("15 seconds", 15),
        ("20 seconds", 20),
        ("30 seconds", 30),
        ("30 sec", 30),
        ("45 seconds", 45),
        ("60 seconds", 60),
        ("60 sec", 60),
        ("90 seconds", 90),
        ("1 minute", 60),
        ("one minute", 60),
        ("a minute", 60),
        ("2 minutes", 120),
        ("two minutes", 120),
        ("3 minutes", 180),
        ("5 minutes", 300),
        ("five minutes", 300),
        ("10 minutes", 600),
    ],
    "revoke_he": [
        ("10 שניות", 10),
        ("15 שניות", 15),
        ("20 שניות", 20),
        ("30 שניות", 30),
        ("45 שניות", 45),
        ("60 שניות", 60),
        ("90 שניות", 90),
        ("דקה", 60),
        ("דקה אחת", 60),
        ("2 דקות", 120),
        ("שתי דקות", 120),
        ("3 דקות", 180),
        ("5 דקות", 300),
        ("חמש דקות", 300),
        ("10 דקות", 600),
    ],
}
