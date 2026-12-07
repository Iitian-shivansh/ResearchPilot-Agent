"""
Tool definitions for the LangGraph agent.
"""
import logging
import os
from langchain_core.tools import tool
from qdrant_client import QdrantClient
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from src.contracts import Evidence, ToolResult, parse_tool_result
from src.sandbox import run_code_in_subprocess

logger = logging.getLogger(__name__)

DEFAULT_KB_LIMIT = 5
DEFAULT_KB_SCORE_THRESHOLD = 0.0
DEFAULT_KB_COLLECTION = "documents"
# Show the model whole chunks: ingestion chunks are up to 1200 characters by default, and
# facts past a smaller per-chunk cut were silently invisible (found by the agent_v1 recording,
# 2026-12-06: Halcyon's regions at character 651 of an 809-character chunk never reached the model).
MAX_KB_CHUNK_CHARS = 1500
# Total budget for one query: about three full chunks (~1,100 tokens).
MAX_KB_RESULT_CHARS = 4500


def knowledge_base_collection() -> str:
    """Collection queried by the agent; must match the one used by ingest.py."""
    return os.getenv("KB_COLLECTION", "").strip() or DEFAULT_KB_COLLECTION


def _normalize_tavily_output(output) -> str:
    """Convert Tavily's provider-specific result shape to the shared contract."""
    if isinstance(output, str):
        parsed = parse_tool_result(output)
        if parsed is not None:
            return parsed.to_json()
    rows = output if isinstance(output, list) else output.get("results", []) if isinstance(output, dict) else []
    evidence = []
    rendered = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            continue
        url = row.get("url") or row.get("source")
        if not url:
            logger.warning("Ignoring Tavily result without a source URL")
            continue
        url = str(url)
        excerpt = str(row.get("content") or row.get("raw_content") or row.get("title") or "")
        evidence.append(Evidence(
            evidence_id=f"WEB-{index}", source_type="web", source_id=url,
            excerpt=excerpt[:1000], title=str(row.get("title") or ""),
        ))
        rendered.append(f"[Evidence: WEB-{index} | URL: {url}]\n{excerpt[:500]}")
    return ToolResult(
        ok=True, tool_name="tavily_search",
        data={"results": "\n\n---\n\n".join(rendered), "count": len(rendered)},
        evidence=tuple(evidence),
    ).to_json()


def _knowledge_base_limit() -> int:
    try:
        return max(1, int(os.getenv("KB_TOP_K", DEFAULT_KB_LIMIT)))
    except ValueError:
        logger.warning("Invalid KB_TOP_K; using %d", DEFAULT_KB_LIMIT)
        return DEFAULT_KB_LIMIT


def _knowledge_base_threshold() -> float:
    try:
        return max(0.0, min(1.0, float(os.getenv(
            "KB_SCORE_THRESHOLD", DEFAULT_KB_SCORE_THRESHOLD
        ))))
    except ValueError:
        logger.warning(
            "Invalid KB_SCORE_THRESHOLD; using %.2f",
            DEFAULT_KB_SCORE_THRESHOLD,
        )
        return DEFAULT_KB_SCORE_THRESHOLD


@tool
def query_knowledge_base(query: str) -> str:
    """
    Search the AI Knowledge Workspace vector database for information.
    Use this tool for domain-specific questions related to indexed documents.
    """
    try:
        # Initialize connections
        client = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
)
        embeddings_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        
        # Embed query
        query_vector = embeddings_model.embed_query(query)
        
        # Search Qdrant
        results = client.query_points(
            collection_name=knowledge_base_collection(),
            query=query_vector,
            limit=_knowledge_base_limit(),
            score_threshold=_knowledge_base_threshold(),
            with_payload=True,
        )
        
        # Format results
        if not results.points:
            return ToolResult(
                ok=True,
                tool_name="query_knowledge_base",
                data={"message": "No relevant information found in the knowledge base."},
            ).to_json()
            
        formatted_results = []
        evidence_points = []
        current_chars = 0
        
        for point in results.points:
            payload = point.payload or {}
            raw_text = payload.get("text", "")
            text = raw_text[:MAX_KB_CHUNK_CHARS]
            if len(raw_text) > MAX_KB_CHUNK_CHARS:
                text += "... [truncated]"
                
            doc_id = payload.get("document_id", "Unknown")
            chunk_index = payload.get("chunk_index", 0)
            score = point.score
            
            chunk_str = (
                f"[Evidence: KB-{len(formatted_results) + 1} | Doc: {doc_id} | "
                f"Chunk: {chunk_index} | Score: {score:.3f}]\n{text}"
            )
            
            if current_chars + len(chunk_str) > MAX_KB_RESULT_CHARS:
                formatted_results.append("[Remaining results truncated to fit token limits]")
                break
                
            formatted_results.append(chunk_str)
            evidence_points.append(point)
            current_chars += len(chunk_str)
            
        return ToolResult(
            ok=True,
            tool_name="query_knowledge_base",
            data={"results": "\n\n---\n\n".join(formatted_results)},
            evidence=tuple(
                Evidence(
                    evidence_id=f"KB-{index}",
                    source_type="knowledge_base",
                    source_id=str((point.payload or {}).get("document_id", "Unknown")),
                    excerpt=str((point.payload or {}).get("text", ""))[:MAX_KB_CHUNK_CHARS],
                    score=point.score,
                )
                for index, point in enumerate(evidence_points, start=1)
            ),
        ).to_json()
    except Exception as e:
        logger.exception("Knowledge-base query failed")
        return ToolResult(
            ok=False,
            tool_name="query_knowledge_base",
            error_type=type(e).__name__,
            error_message=str(e),
        ).to_json()

@tool
def execute_python(code: str) -> str:
    """
    Execute Python code in a sandboxed environment and return the standard output.
    Use this tool to perform calculations, data analysis, or manipulate retrieved information.
    The code should use `print()` to output results.
    execute_python(code="text = '''retrieved text...'''\nprint(len(text))").
    """
    # Execute in an isolated subprocess via the sandbox module.
    # All validation (blocklist, code length), timeout enforcement,
    # and output capture are handled by run_code_in_subprocess().
    # See src/sandbox.py for configurable limits (SandboxConfig).
    result = run_code_in_subprocess(code)

    # Log safe metadata only — never log the code itself or secrets
    logger.info(
        "execute_python: success=%s duration_ms=%.1f error_type=%s "
        "code_length=%d output_length=%d",
        result.success,
        result.execution_time_ms,
        result.error_type,
        len(code),
        len(result.stdout),
    )

    # Convert structured result back to string for LangGraph compatibility.
    # The agent expects a plain string return — same interface as before.
    if result.success:
        return ToolResult(
            ok=True,
            tool_name="execute_python",
            data={"stdout": result.stdout or "", "printed": bool(result.stdout.strip())},
            evidence=(
                Evidence(
                    evidence_id="CALC-1",
                    source_type="calculation",
                    source_id="execute_python",
                    excerpt=result.stdout[:1000],
                ),
            ),
        ).to_json()
    else:
        return ToolResult(
            ok=False,
            tool_name="execute_python",
            error_type=result.error_type,
            error_message=result.stderr or "Execution failed without an error message",
        ).to_json()

def get_tools():
    """
    Returns a list of tools available for the agent.
    """
    # The provider is created on first use, not here: building the tool list must
    # not need TAVILY_API_KEY, so replayed evaluation runs (src/harness/replay.py)
    # can bind the real tool definitions without credentials.
    provider = None

    @tool
    def tavily_search(query: str) -> str:
        """Search the web and return normalized, citeable evidence."""
        nonlocal provider
        try:
            if provider is None:
                from langchain_tavily import TavilySearch

                provider = TavilySearch(max_results=3)
            output = provider.invoke({"query": query})
            return _normalize_tavily_output(output)
        except Exception as error:
            logger.exception("Tavily search failed")
            return ToolResult(
                ok=False, tool_name="tavily_search",
                error_type=type(error).__name__, error_message=str(error),
            ).to_json()

    return [tavily_search, query_knowledge_base, execute_python]
