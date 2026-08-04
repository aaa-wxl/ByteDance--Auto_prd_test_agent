from core.evaluator import Evaluator


class FakeProvider:
    def __init__(self):
        self.calls = []

    def chat(self, history, user_input, system_instruction=None):
        self.calls.append(
            {
                "history": history,
                "user_input": user_input,
                "system_instruction": system_instruction,
            }
        )
        return (
            """```json
{
  "score": 88,
  "summary": "覆盖较好",
  "coverage_gap": [],
  "logic_issues": [],
  "duplicates": [],
  "suggestions": ["补充异常场景"]
}
```""",
            [],
        )


def test_evaluator_uses_provider_and_parses_json_report():
    provider = FakeProvider()
    evaluator = Evaluator(provider)

    report = evaluator.evaluate_cases("原始 PRD", [{"module": "登录"}])

    assert report["score"] == 88
    assert report["suggestions"] == ["补充异常场景"]
    assert provider.calls
    assert provider.calls[0]["system_instruction"]
    assert "原始 PRD" in provider.calls[0]["user_input"]
