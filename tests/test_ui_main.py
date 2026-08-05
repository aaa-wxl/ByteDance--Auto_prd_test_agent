import json

from ui.main import (
    build_rag_context,
    decode_text_bytes,
    format_message_json_for_display,
    normalize_test_cases_data,
)


class FailingRagEngine:
    def search_context(self, *args, **kwargs):
        raise AssertionError("RAG search should not be called when both switches are off")


class FailingProvider:
    pass


class ReturningRagEngine:
    def search_context(self, *args, **kwargs):
        return "原始检索片段", ["规范A"]


class BrokenProvider:
    def chat(self, *args, **kwargs):
        raise RuntimeError("filter failed")


def test_decode_text_bytes_supports_gb18030_text():
    raw = "手机号验证码登录".encode("gb18030")

    assert decode_text_bytes(raw) == "手机号验证码登录"


def test_build_rag_context_skips_search_when_all_rag_switches_are_off():
    context, sources = build_rag_context(
        FailingProvider(),
        FailingRagEngine(),
        "登录功能 PRD",
        use_kb=False,
        use_hist=False,
    )

    assert context == ""
    assert sources == []


def test_build_rag_context_falls_back_to_raw_context_when_filtering_fails():
    context, sources = build_rag_context(
        BrokenProvider(),
        ReturningRagEngine(),
        "登录功能 PRD",
        use_kb=True,
        use_hist=False,
    )

    assert context == "原始检索片段"
    assert sources == ["规范A"]


def test_normalize_test_cases_data_wraps_single_case_dict():
    data = {
        "id": "TC_001",
        "module": "登录模块",
        "priority": "P0",
    }

    assert normalize_test_cases_data(data) == [data]


def test_normalize_test_cases_data_unwraps_common_case_container():
    cases = [
        {"id": "TC_001", "module": "登录模块"},
        {"id": "TC_002", "module": "验证码模块"},
    ]

    assert normalize_test_cases_data({"summary": "生成完成", "test_cases": cases}) == cases


def test_normalize_test_cases_data_converts_mapping_of_cases_to_list():
    data = {
        "TC_001": {"id": "TC_001", "module": "登录模块"},
        "TC_002": {"id": "TC_002", "module": "验证码模块"},
    }

    assert normalize_test_cases_data(data) == list(data.values())


def test_normalize_test_cases_data_ignores_non_case_scalar_dict():
    assert normalize_test_cases_data({"score": 92, "summary": "质量良好"}) == []


def test_format_message_json_for_display_shows_complete_pretty_json():
    text = """
分析说明：

{
  "id": "TC_001",
  "module": "账号登录",
  "step": "输入正确账号密码并登录"
},
{
  "id": "TC_002",
  "module": "账号登录",
  "step": "输入错误密码并登录"
}
"""

    display_text = format_message_json_for_display(text)

    assert json.loads(display_text) == [
        {
            "id": "TC_001",
            "module": "账号登录",
            "step": "输入正确账号密码并登录",
        },
        {
            "id": "TC_002",
            "module": "账号登录",
            "step": "输入错误密码并登录",
        },
    ]
    assert display_text.startswith("[\n")
