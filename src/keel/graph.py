import base64
import mimetypes
import re
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from keel.models import Settings, build_chat_model
from keel.normalizer import normalize_answer
from keel.tools import ALL_TOOLS

MEDIA_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".mp3", ".wav", ".m4a"}
_YT_URL_RE = re.compile(
    r"https?://(?:www\.)?(?:youtube\.com/watch\?v=|youtu\.be/)[\w-]+"
)

SOLVER_SYSTEM_PROMPT = """You are a careful benchmark solver.
Use the provided tools to look up facts, read attachments, fetch YouTube transcripts, and run Python for exact arithmetic or code tracing.
Search discipline:
- Avoid quotes or site: operators in web_search.
- Do not repeat similar web searches. Once a search returns a relevant URL (especially Wikipedia), immediately call fetch_webpage(url, find_text=...) instead of searching again.
Never guess calculations when you can run Python.
When you have verified the answer, respond concisely with the answer and the key supporting fact."""

FORMATTER_SYSTEM_PROMPT = """Extract ONLY the exact final answer requested by the user's question from the solver's response.
Output rules:
- Return ONLY the bare answer string (no explanation, no prefix like "FINAL ANSWER:", no trailing period).
- For numbers, use bare digits without thousands commas or units unless the question explicitly asks for them.
- For comma-separated lists, use "a, b, c" with no "and" or "or".
- Match the exact casing/format requested by the question."""


class AgentState(MessagesState):
    final_answer: str


def build_user_message(
    question: str,
    attachment_path: Path | None = None,
    attach_youtube: bool = True,
) -> HumanMessage:
    """Build a HumanMessage, attaching local media or public YouTube URLs natively."""
    text = question
    media_blocks: list[dict] = []

    if attachment_path is not None:
        suffix = attachment_path.suffix.lower()
        if suffix in MEDIA_SUFFIXES:
            mime_type = mimetypes.guess_type(attachment_path.name)[0]
            if not mime_type:
                mime_type = (
                    "audio/mpeg" if suffix == ".mp3" else "application/octet-stream"
                )
            data_b64 = base64.b64encode(attachment_path.read_bytes()).decode("ascii")
            media_blocks.append(
                {
                    "type": "image_url" if mime_type.startswith("image/") else "media",
                    **(
                        {"image_url": {"url": f"data:{mime_type};base64,{data_b64}"}}
                        if mime_type.startswith("image/")
                        else {"mime_type": mime_type, "data": data_b64}
                    ),
                }
            )
        else:
            text += (
                f"\n\nAttached file: {attachment_path.name} "
                "(use read_attachment or run_python to inspect it)."
            )

    yt_match = _YT_URL_RE.search(question) if attach_youtube else None
    if yt_match is not None:
        media_blocks.append({"type": "media", "file_uri": yt_match.group(0)})
        text += (
            "\n\n(The YouTube video above is attached directly for visual and audio "
            "inspection. Do not call get_youtube_transcript.)"
        )

    if not media_blocks:
        return HumanMessage(content=text)
    return HumanMessage(content=[{"type": "text", "text": text}, *media_blocks])


def _extract_text(content) -> str:
    """Safely extract plain text from a LangChain message content field."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts)
    return str(content)


def _tool_rounds_used(messages) -> int:
    return sum(1 for msg in messages if getattr(msg, "tool_calls", None))


def _latest_draft_text(messages) -> str:
    for msg in reversed(messages):
        if msg.type == "ai":
            text = _extract_text(msg.content).strip()
            if text:
                return text
    return _extract_text(messages[-1].content)


def _build_wrapup_message(messages) -> HumanMessage:
    """Flatten gathered tool outputs into a plain HumanMessage to avoid ghost tool calls."""
    first = messages[0].content
    evidence_lines = [
        f"[{msg.name}]\n{_extract_text(msg.content)}"
        for msg in messages[1:]
        if msg.type == "tool"
    ]
    evidence = (
        "\n\nGathered tool outputs:\n" + "\n\n---\n\n".join(evidence_lines)
        if evidence_lines
        else "\n\n(No tool outputs were gathered.)"
    )
    suffix = (
        evidence
        + "\n\nTool call limit reached. Do not call any tools. "
        "Give your best final answer now using only the evidence above."
    )
    if isinstance(first, list):
        return HumanMessage(content=[*first, {"type": "text", "text": suffix}])
    return HumanMessage(content=f"{first}{suffix}")


def build_graph(
    settings: Settings,
    solver_provider: str = "gemini",
    formatter_provider: str = "gemini",
    max_tool_rounds: int = 4,
):
    """Compile the ReAct solver + minimal-thinking formatter LangGraph."""
    solver_base_llm = build_chat_model(
        settings,
        provider=solver_provider,
        thinking_level="high" if solver_provider.startswith("gemini") else None,
    )
    solver_llm = solver_base_llm.bind_tools(ALL_TOOLS)
    formatter_llm = build_chat_model(
        settings,
        provider=formatter_provider,
        thinking_level="minimal" if formatter_provider.startswith("gemini") else None,
    )

    def solve(state: AgentState) -> dict:
        rounds = _tool_rounds_used(state["messages"])
        if rounds >= max_tool_rounds:
            wrapup = _build_wrapup_message(state["messages"])
            response = solver_base_llm.invoke(
                [SystemMessage(content=SOLVER_SYSTEM_PROMPT), wrapup]
            )
        else:
            response = solver_llm.invoke(
                [SystemMessage(content=SOLVER_SYSTEM_PROMPT), *state["messages"]]
            )
        return {"messages": [response]}

    def route_after_solve(state: AgentState) -> str:
        last = state["messages"][-1]
        if (
            getattr(last, "tool_calls", None)
            and _tool_rounds_used(state["messages"]) <= max_tool_rounds
        ):
            return "tools"
        return "format"

    def format_answer(state: AgentState) -> dict:
        question = _extract_text(state["messages"][0].content)
        draft = _latest_draft_text(state["messages"])
        response = formatter_llm.invoke(
            [
                SystemMessage(content=FORMATTER_SYSTEM_PROMPT),
                HumanMessage(
                    content=f"Question:\n{question}\n\nSolver response:\n{draft}"
                ),
            ]
        )
        raw_final = _extract_text(response.content)
        return {"final_answer": normalize_answer(raw_final)}

    builder = StateGraph(AgentState)
    builder.add_node("solve", solve)
    builder.add_node("tools", ToolNode(ALL_TOOLS))
    builder.add_node("format", format_answer)

    builder.add_edge(START, "solve")
    builder.add_conditional_edges(
        "solve",
        route_after_solve,
        {"tools": "tools", "format": "format"},
    )
    builder.add_edge("tools", "solve")
    builder.add_edge("format", END)

    return builder.compile()
