from core.llm_client import extract_json_from_text, generate_summary, get_chat_response


class FakeProvider:
    def __init__(self):
        self.chat_calls = []
        self.summary_calls = []

    def chat(self, history, user_input, system_instruction=None):
        self.chat_calls.append(
            {
                "history": history,
                "user_input": user_input,
                "system_instruction": system_instruction,
            }
        )
        return "chat-ok", [{"role": "assistant", "content": "chat-ok"}]

    def summarize(self, content, prompt):
        self.summary_calls.append({"content": content, "prompt": prompt})
        return "summary-ok"


def test_get_chat_response_delegates_to_provider():
    provider = FakeProvider()

    text, history = get_chat_response(
        provider,
        history=[],
        user_input="hello",
        system_instruction="system",
    )

    assert text == "chat-ok"
    assert history == [{"role": "assistant", "content": "chat-ok"}]
    assert provider.chat_calls == [
        {
            "history": [],
            "user_input": "hello",
            "system_instruction": "system",
        }
    ]


def test_generate_summary_delegates_to_provider():
    provider = FakeProvider()

    summary = generate_summary(provider, "content")

    assert summary == "summary-ok"
    assert provider.summary_calls[0]["content"] == "content"
    assert provider.summary_calls[0]["prompt"]


def test_extract_json_from_text_handles_explanation_before_bare_array():
    text = """
### 分析思路
优先覆盖登录主流程。

[
  {
    "id": "TC_001",
    "module": "登录模块",
    "priority": "P0"
  }
]
"""

    data = extract_json_from_text(text)

    assert data == [
        {
            "id": "TC_001",
            "module": "登录模块",
            "priority": "P0",
        }
    ]


def test_extract_json_from_text_handles_explanation_before_bare_object():
    text = """
评估结果如下：

{
  "score": 92,
  "summary": "质量良好"
}
"""

    data = extract_json_from_text(text)

    assert data == {"score": 92, "summary": "质量良好"}
