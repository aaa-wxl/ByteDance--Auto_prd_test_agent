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


def test_chat_normalizes_list_prompt_to_text():
    provider, fake_client = make_provider()

    provider.chat(
        history=[],
        user_input=["第一段", "第二段"],
        system_instruction=None,
    )

    call = fake_client.chat.completions.calls[0]
    assert call["messages"][0] == {"role": "user", "content": "第一段\n\n第二段"}
