import httpx

from core.providers.doubao import DoubaoProvider


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChoice:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeChatResponse:
    def __init__(self, content):
        self.choices = [FakeChoice(content)]


class FakeChatCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeChatResponse("ok")


class FakeEmbeddingsResponseItem:
    embedding = [0.1, 0.2, 0.3]


class FakeEmbeddingsResponse:
    data = [FakeEmbeddingsResponseItem()]


class FakeEmbeddings:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeEmbeddingsResponse()


class FakeClient:
    def __init__(self):
        self.chat = type("Chat", (), {"completions": FakeChatCompletions()})()
        self.embeddings = FakeEmbeddings()


class FakeHTTPResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            request = httpx.Request("POST", "https://ark.example")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError("fake http error", request=request, response=response)
        pass

    def json(self):
        return self.payload


class FakeHTTPClient:
    def __init__(self, payload=None, response_queue=None):
        self.calls = []
        self.payload = payload or {"data": {"embedding": [0.1, 0.2]}}
        self.response_queue = list(response_queue or [])

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if self.response_queue:
            return self.response_queue.pop(0)
        call_number = len(self.calls)
        if "/chat/completions" in url:
            return FakeHTTPResponse(self.payload)
        if "/responses" in url:
            return FakeHTTPResponse(self.payload)
        return FakeHTTPResponse({"data": {"embedding": [float(call_number), 0.2]}})


def responses_payload(text="ok"):
    return {
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            }
        ]
    }


def chat_completions_payload(text="ok"):
    return {"choices": [{"message": {"content": text}}]}


def make_provider():
    fake_client = FakeClient()
    fake_http_client = FakeHTTPClient(responses_payload())
    provider = DoubaoProvider(
        api_key="key",
        base_url="https://ark.example/v3",
        chat_model="chat",
        vision_model="vision",
        embedding_model="embedding",
        client=fake_client,
        http_client=fake_http_client,
    )
    return provider, fake_client, fake_http_client


def test_chat_sends_system_instruction_and_user_text():
    provider, _fake_client, fake_http_client = make_provider()

    text, history = provider.chat(
        history=[],
        user_input="生成测试用例",
        system_instruction="你是测试专家",
    )

    assert text == "ok"
    assert history[-1]["role"] == "assistant"
    call = fake_http_client.calls[0]
    assert call["url"] == "https://ark.example/v3/responses"
    assert call["json"]["model"] == "chat"
    assert call["json"]["thinking"] == {"type": "disabled"}
    assert call["json"]["max_output_tokens"] == 4096
    assert call["json"]["input"][0] == {
        "role": "system",
        "content": [{"type": "input_text", "text": "你是测试专家"}],
    }
    assert call["json"]["input"][1] == {
        "role": "user",
        "content": [{"type": "input_text", "text": "生成测试用例"}],
    }


def test_embed_returns_provider_vectors():
    provider, fake_client, _fake_http_client = make_provider()

    vectors = provider.embed(["hello"])

    assert vectors == [[0.1, 0.2, 0.3]]
    call = fake_client.embeddings.calls[0]
    assert call["model"] == "embedding"
    assert call["input"] == ["hello"]


def test_embed_uses_multimodal_endpoint_for_vision_embedding_model():
    fake_client = FakeClient()
    fake_http_client = FakeHTTPClient()
    provider = DoubaoProvider(
        api_key="key",
        base_url="https://ark.example/v3",
        chat_model="chat",
        vision_model="vision",
        embedding_model="doubao-embedding-vision-251215",
        client=fake_client,
        http_client=fake_http_client,
    )

    vectors = provider.embed(["hello", "world"])

    assert vectors == [[1.0, 0.2], [2.0, 0.2]]
    assert fake_client.embeddings.calls == []
    first_call = fake_http_client.calls[0]
    assert first_call["url"] == "https://ark.example/v3/embeddings/multimodal"
    assert first_call["headers"]["Authorization"] == "Bearer key"
    assert first_call["json"] == {
        "model": "doubao-embedding-vision-251215",
        "encoding_format": "float",
        "input": [{"type": "text", "text": "hello"}],
    }


def test_chat_normalizes_list_prompt_to_text():
    provider, _fake_client, fake_http_client = make_provider()

    provider.chat(
        history=[],
        user_input=["第一段", "第二段"],
        system_instruction=None,
    )

    call = fake_http_client.calls[0]
    assert call["json"]["input"][0] == {
        "role": "user",
        "content": [{"type": "input_text", "text": "第一段\n\n第二段"}],
    }


def test_chat_sends_history_in_request_without_storing_expanded_prompt():
    provider, _fake_client, fake_http_client = make_provider()

    _text, history = provider.chat(
        history=[
            {"role": "user", "content": "旧问题"},
            {"role": "assistant", "content": "旧回答"},
        ],
        user_input="新问题",
        system_instruction=None,
    )

    call = fake_http_client.calls[0]
    request_text = call["json"]["input"][0]["content"][0]["text"]
    assert "【历史对话】" in request_text
    assert "user: 旧问题" in request_text
    assert "assistant: 旧回答" in request_text
    assert "【本次用户输入】\n新问题" in request_text
    assert history[-2] == {"role": "user", "content": "新问题"}


def test_turbo_chat_uses_chat_completions_with_thinking_disabled():
    fake_client = FakeClient()
    fake_http_client = FakeHTTPClient(chat_completions_payload("turbo-ok"))
    provider = DoubaoProvider(
        api_key="key",
        base_url="https://ark.example/v3",
        chat_model="doubao-seed-2-1-turbo-260628",
        vision_model="vision",
        embedding_model="embedding",
        client=fake_client,
        http_client=fake_http_client,
    )

    text, _history = provider.chat(
        history=[],
        user_input="生成测试用例",
        system_instruction="你是测试专家",
    )

    assert text == "turbo-ok"
    call = fake_http_client.calls[0]
    assert call["url"] == "https://ark.example/v3/chat/completions"
    assert call["json"]["model"] == "doubao-seed-2-1-turbo-260628"
    assert call["json"]["thinking"] == {"type": "disabled"}
    assert call["json"]["max_tokens"] == 2048
    assert call["json"]["messages"] == [
        {"role": "system", "content": "你是测试专家"},
        {"role": "user", "content": "生成测试用例"},
    ]


def test_turbo_chat_falls_back_to_responses_when_chat_completions_fails():
    fake_client = FakeClient()
    fake_http_client = FakeHTTPClient(
        response_queue=[
            FakeHTTPResponse({"error": {"code": "ModelNotOpen"}}, status_code=404),
            FakeHTTPResponse(responses_payload("fallback-ok")),
        ]
    )
    provider = DoubaoProvider(
        api_key="key",
        base_url="https://ark.example/v3",
        chat_model="doubao-seed-2-1-turbo-260628",
        vision_model="vision",
        embedding_model="embedding",
        client=fake_client,
        http_client=fake_http_client,
    )

    text, _history = provider.chat(history=[], user_input="hello")

    assert text == "fallback-ok"
    assert fake_http_client.calls[0]["url"] == "https://ark.example/v3/chat/completions"
    assert fake_http_client.calls[1]["url"] == "https://ark.example/v3/responses"
