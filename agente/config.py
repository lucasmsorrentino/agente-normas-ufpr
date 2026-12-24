import os

URL_GRAPHRAG = os.environ.get("GRAPHRAG_URL", "").rstrip("/")
URL_API = URL_GRAPHRAG + "/api"
URL_MCP = URL_GRAPHRAG + "/mcp"
TEMPO_MAX_S = 20
