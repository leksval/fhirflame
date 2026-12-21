"""Launch the local MCP server. Keep application diagnostics off the protocol stream."""

import asyncio
import os
import sys
import anyio
from contextlib import redirect_stdout

if __name__ == "__main__":
    os.environ.setdefault("DISABLE_LANGFUSE", "true")
    sys.stdout.reconfigure(encoding="utf-8")
    protocol = anyio.wrap_file(sys.stdout)
    with redirect_stdout(sys.stderr):
        from src.fhirflame_mcp_server import FhirFlameMCPServer

        asyncio.run(FhirFlameMCPServer().run_server(stdout=protocol))
