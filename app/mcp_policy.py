"""Least-privilege access and audit logging for the MCP server (app/mcp_server.py).

An MCP client (Claude Desktop, an IDE, another agent) connects with a ROLE. The role
decides which tools the client can see and call, and how often. Every call is checked
and written to an audit log, whether it was allowed or denied:

  - scoped access:   a role only gets the tools listed for it in mcp_policy.json
  - rate limits:     calls per minute per role, so a looping agent cannot run up cost
  - input screening: prompt-injection patterns in tool arguments are blocked (app/guardrails.py)
  - output redaction: API-key patterns and the system-prompt canary are removed from results
  - audit log:       one JSON line per call in logs/mcp_audit.jsonl (who, what, decision, why,
                     how long); long or sensitive arguments are hashed, not stored

Plain Python with no MCP dependency, so it can be unit-tested on its own.
"""
import hashlib
import json
import os
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from app.guardrails import check_input, check_output

POLICY_FILE = os.getenv("MCP_POLICY_FILE", "mcp_policy.json")
AUDIT_FILE = os.getenv("MCP_AUDIT_FILE", "logs/mcp_audit.jsonl")
MAX_LOGGED_ARG_CHARS = 200  # longer values are logged as a hash, never in full


@dataclass
class Decision:
    allowed: bool
    reason: str


def load_policy(path: str = POLICY_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _redact_args(args: dict) -> dict:
    """Keep the audit log useful without storing pasted emails or secrets in it."""
    safe = {}
    for key, value in args.items():
        text = str(value)
        redacted, findings = check_output(text)
        if findings or len(text) > MAX_LOGGED_ARG_CHARS:
            safe[key] = {"sha256": hashlib.sha256(text.encode()).hexdigest()[:16], "chars": len(text)}
        else:
            safe[key] = redacted
    return safe


class Gateway:
    def __init__(self, policy: dict, role: str, audit_file: str = AUDIT_FILE, clock: Callable[[], float] = time.time):
        roles = policy["roles"]
        if role not in roles:
            raise ValueError(f"Unknown MCP role '{role}'. Known roles: {', '.join(sorted(roles))}")
        self.role = role
        self.allowed_tools = set(roles[role]["tools"])
        self.rate_limit = int(roles[role].get("rate_limit_per_minute", 30))
        self.audit_file = audit_file
        self.clock = clock
        self._recent_calls: deque = deque()

    @classmethod
    def from_env(cls) -> "Gateway":
        policy = load_policy()
        return cls(policy, os.getenv("MCP_ROLE", policy.get("default_role", "triage")))

    def authorize(self, tool: str, args: dict) -> Decision:
        if tool not in self.allowed_tools:
            return Decision(False, f"role '{self.role}' is not allowed to use '{tool}'")
        now = self.clock()
        while self._recent_calls and now - self._recent_calls[0] > 60:
            self._recent_calls.popleft()
        if len(self._recent_calls) >= self.rate_limit:
            return Decision(False, f"rate limit of {self.rate_limit} calls per minute reached")
        for value in args.values():
            check = check_input(str(value))
            if check.blocked:
                return Decision(False, f"blocked possible prompt injection ({', '.join(check.findings)})")
        self._recent_calls.append(now)
        return Decision(True, "allowed")

    def audit(self, tool: str, args: dict, decision: Decision, duration_ms: int | None = None,
              error: str | None = None, output_findings: list | None = None) -> None:
        os.makedirs(os.path.dirname(self.audit_file) or ".", exist_ok=True)
        entry = {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "role": self.role,
            "tool": tool,
            "args": _redact_args(args),
            "allowed": decision.allowed,
            "reason": decision.reason,
            "duration_ms": duration_ms,
            "output_redactions": output_findings or [],
            "error": error,
        }
        with open(self.audit_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def run(self, tool: str, args: dict, call: Callable[[], str]) -> str:
        """Authorize, run, redact and audit one tool call. Always returns text for the client."""
        decision = self.authorize(tool, args)
        if not decision.allowed:
            self.audit(tool, args, decision)
            return f"Access denied: {decision.reason}."
        start = time.perf_counter()
        try:
            result = str(call())
        except Exception as exc:  # report the failure to the client without crashing the server
            self.audit(tool, args, decision, int((time.perf_counter() - start) * 1000), error=type(exc).__name__)
            return f"The tool failed: {type(exc).__name__}."
        result, findings = check_output(result)
        self.audit(tool, args, decision, int((time.perf_counter() - start) * 1000), output_findings=findings)
        return result
