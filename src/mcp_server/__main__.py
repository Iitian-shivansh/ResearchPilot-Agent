"""Serve the production tools over stdio: ``python -m src.mcp_server``.

The server loads ``.env`` itself, so API keys stay in the server process. Over
stdio the client spawns the server, so both run in the same trust domain; an HTTP
deployment would need authentication.
"""

from pathlib import Path

from dotenv import load_dotenv

from src.mcp_server.server import build_server
from src.tools import get_tools

if __name__ == "__main__":
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    build_server(get_tools()).run()
