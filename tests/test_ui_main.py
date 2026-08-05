from ui.main import build_rag_context, decode_text_bytes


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
