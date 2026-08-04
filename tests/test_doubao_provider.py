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
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeHTTPClient:
    def __init__(self):
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        call_number = len(self.calls)
        return FakeHTTPResponse({"data": {"embedding": [float(call_number), 0.2]}})


def make_provider():
    fake_client = FakeClient()
    provider = DoubaoProvider(
        api_key="key",
        base_url="https://ark.example/v3",
        chat_model="chat",
        vision_model="vision",
        embedding_model="embedding",
        client=fake_client,
    )
    return provider, fake_client


def test_chat_sends_system_instruction_and_user_text():
    provider, fake_client = make_provider()

    text, history = provider.chat(
        history=[],
        user_input="生成测试用例",
        system_instruction="你是测试专家",
    )

    assert text == "ok"
    assert history[-1]["role"] == "assistant"
    call = fake_client.chat.completions.calls[0]
    assert call["model"] == "chat"
    assert call["messages"][0] == {"role": "system", "content": "你是测试专家"}
    assert call["messages"][1] == {"role": "user", "content": "生成测试用例"}


def test_embed_returns_provider_vectors():
    provider, fake_client = make_provider()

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
    provider, fake_client = make_provider()

    provider.chat(
        history=[],
        user_input=["第一段", "第二段"],
        system_instruction=None,
    )

    call = fake_client.chat.completions.calls[0]
    assert call["messages"][0] == {"role": "user", "content": "第一段\n\n第二段"}
