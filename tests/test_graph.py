from langchain_core.messages import AIMessage, HumanMessage

from keel.graph import build_graph, build_user_message
from keel.models import Settings


def _settings(tmp_path) -> Settings:
    return Settings(
        google_api_key="fake-key",
        gemini_model="gemini-helium",
        gemini_fallback_model="gemini-3.5-flash-lite",
        openrouter_api_key="",
        openrouter_model="",
        local_llm_base_url="http://127.0.0.1:9931/v1",
        local_llm_model="Qwen3.5-4B-abliterated-Q4_K_M",
        local_llm_disable_thinking=True,
        hf_token="fake-hf",
        hf_username="test-user",
        agent_code_url="https://github.com/moazzamaliakamonad-byte/keel",
        scoring_api_base="https://agents-course-unit4-scoring.hf.space",
        data_dir=tmp_path,
    )


class _FakeLLM:
    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        reply = self._replies[self.calls]
        self.calls += 1
        return reply


def test_build_user_message_variants(tmp_path):
    plain = build_user_message("What is 6 * 7?")
    assert isinstance(plain, HumanMessage)
    assert plain.content == "What is 6 * 7?"

    xlsx = tmp_path / "data.xlsx"
    xlsx.write_bytes(b"fake")
    sheet_msg = build_user_message("Sum column B.", xlsx)
    assert "data.xlsx" in sheet_msg.content
    assert "read_attachment" in sheet_msg.content

    png = tmp_path / "chart.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    img_msg = build_user_message("What color is the bar?", png)
    assert isinstance(img_msg.content, list)
    assert img_msg.content[0]["type"] == "text"
    assert img_msg.content[1]["type"] == "image_url"
    assert img_msg.content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_graph_runs_tool_loop_and_normalizes_final_answer(tmp_path, monkeypatch):
    solver = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "run_python",
                        "args": {"code": "print(6 * 7)"},
                        "id": "call-1",
                    }
                ],
            ),
            AIMessage(content="The product of 6 and 7 is 42."),
        ]
    )
    formatter = _FakeLLM([AIMessage(content='FINAL ANSWER: "**42**."')])

    def fake_build_chat_model(settings, provider, thinking_level):
        return solver if thinking_level == "high" else formatter

    monkeypatch.setattr("keel.graph.build_chat_model", fake_build_chat_model)

    graph = build_graph(_settings(tmp_path))
    result = graph.invoke({"messages": [build_user_message("What is 6 * 7?")]})

    assert solver.calls == 2
    assert formatter.calls == 1
    assert result["final_answer"] == "42"