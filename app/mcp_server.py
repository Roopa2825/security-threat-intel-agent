"""Step 7: expose the agent's tools to any MCP client (Claude Desktop, IDEs, other agents)
through the Model Context Protocol, with least-privilege access and an audit log.

The client connects with a role (MCP_ROLE). It only sees the tools that role allows in
mcp_policy.json; every call is rate-limited, screened for prompt injection, redacted
and written to logs/mcp_audit.jsonl (see app/mcp_policy.py).

Run (stdio transport, which is what desktop MCP clients use):
    MCP_ROLE=triage python -m app.mcp_server          (macOS / Linux)
    $env:MCP_ROLE="triage"; python -m app.mcp_server  (Windows PowerShell)

Try it in the MCP Inspector:
    npx @modelcontextprotocol/inspector python -m app.mcp_server
"""
import os
import sys
from pathlib import Path

# Desktop MCP clients may start the server from any folder: run from the project root so
# .env, the knowledge base (chroma_db/), mcp_policy.json and logs/ are found.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from app import config  # noqa: E402,F401  (loads .env and quiet settings first)
from app import tools as agent_tools  # noqa: E402
from app.mcp_policy import Gateway  # noqa: E402

gateway = Gateway.from_env()
server = FastMCP("security-threat-intel")


def _call(name: str, tool, **args) -> str:
    return gateway.run(name, args, lambda: tool.invoke(args))


def search_threat_intel(query: str) -> str:
    """Search the threat-intelligence knowledge base (CISA Known Exploited Vulnerabilities,
    MITRE ATT&CK techniques, security advisories). Results cite their source IDs."""
    return _call("search_threat_intel", agent_tools.search_threat_intel, query=query)


def lookup_cve(cve_id: str) -> str:
    """Look up an exact CVE ID (for example CVE-2021-44228) in the CISA KEV catalog."""
    return _call("lookup_cve", agent_tools.lookup_cve, cve_id=cve_id)


def check_url(url: str) -> str:
    """Check a URL for phishing indicators (lookalike domains, brand names in subdomains,
    raw IPs). Pass it exactly as written; the URL is analyzed as text and never visited."""
    return _call("check_url", agent_tools.check_url, url=url)


def classify_phishing_text(text: str) -> str:
    """Classify email or SMS text as phishing or legitimate with a fine-tuned DistilBERT model."""
    return _call("classify_phishing_text", agent_tools.classify_phishing_text, text=text)


# Least privilege: register only the tools this role may use, so the client never sees the rest.
for _fn in (search_threat_intel, lookup_cve, check_url, classify_phishing_text):
    if _fn.__name__ in gateway.allowed_tools:
        server.tool()(_fn)


if __name__ == "__main__":
    server.run()
