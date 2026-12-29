import base64
import mimetypes
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from keel.models import Settings, build_chat_model
from keel.normalizer import normalize_answer
from keel.tools import ALL_TOOLS

MEDIA_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".mp3", ".wav", ".m4a"}

SOLVER_SYSTEM_PROMPT = """You are a careful benchmark solver.
Use the provided tools to look up facts, read attachments, fetch YouTube transcripts, and run Python for exact arithmetic or code tracing.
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
    question: str, attachment_path: Path | None = None
) -> HumanMessage:
    """Build a HumanMessage, attaching images/audio as base64 multimodal blocks."""
    if attachment_path is None:
        return HumanMessage(content=question)

    suffix = attachment_path.suffix.lower()
    if suffix in MEDIA_SUFFIXES:
        mime_type = mimetypes.guess_type(attachment_path.name)[0]
        if not mime_type:
            mime_type = "audio/mpeg" if suffix == ".mp3" else "application/octet-stream"
        data_b64 = base64.b64encode(attachment_path.read_bytes()).decode("ascii")
        return HumanMessage(
            content=[
                {"type": "text", "text": question},
                {
                    "type": "image_url" if mime_type.startswith("image/") else "media",
                    **(
                        {"image_url": {"url": f"data:{mime_type};base64,{data_b64}"}}
                        if mime_type.startswith("image/")
                        else {"mime_type": mime_type, "data": data_b64}
                    ),
                },
            ]
        )

    return HumanMessage(
        content=f"{question}\n\nAttached file: {attachment_path.name} "
        "(use read_attachment or run_python to inspect it)."
    )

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


def build_graph(settings: Settings):
    """Compile the ReAct solver + minimal-thinking formatter LangGraph."""
    solver_llm = build_chat_model(
        settings, provider="gemini", thinking_level="high"
    ).bind_tools(ALL_TOOLS)
    formatter_llm = build_chat_model(
        settings, provider="gemini", thinking_level="minimal"
    )

    def solve(state: AgentState) -> dict:
        messages = [SystemMessage(content=SOLVER_SYSTEM_PROMPT), *state["messages"]]
        response = solver_llm.invoke(messages)
        return {"messages": [response]}

    def format_answer(state: AgentState) -> dict:
        question = _extract_text(state["messages"][0].content)
        draft = _extract_text(state["messages"][-1].content)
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
        tools_condition,
        {"tools": "tools", END: "format"},
    )
    builder.add_edge("tools", "solve")
    builder.add_edge("format", END)

    return builder.compile()