# Doubao Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the current Gemini-only integration with a domestic Doubao / Volcengine Ark integration while preserving the app's current Streamlit workflow: PRD upload, RAG retrieval, test-case generation, evaluation, and export.

**Architecture:** Introduce a provider boundary so UI/business code stops depending directly on `google.generativeai`. Use Doubao/Ark for text generation, summarization, evaluation, embeddings, and image understanding; parse normal PDFs locally first and only send extracted text to the model. Rebuild the local Chroma vector database after switching embedding models.

**Tech Stack:** Python 3.10, Streamlit, ChromaDB, OpenAI-compatible Volcengine Ark API, Doubao text/vision/vector models, pytest for provider-level tests.

---

## Scope and Assumptions

- Target provider: 豆包 / 火山方舟 Ark.
- Domestic-network goal: remove the dependency on Google Gemini API and `generativelanguage.googleapis.com`.
- Keep the current Streamlit UI shape; do not redesign the product.
- Use an OpenAI-compatible client where possible to keep the integration small.
- Model IDs must be configurable because 火山方舟 often uses console-created model names or endpoint IDs. Do not hard-code one model name throughout the codebase.
- Existing Gemini ChromaDB data is not reusable after changing embeddings. The app should create/use a separate Doubao vector DB path or collection name.

## External Setup Required Before Live Testing

1. Open 火山方舟 / 豆包大模型 service in Volcengine.
2. Create or obtain an API key.
3. Enable/select:
   - one text generation model or endpoint;
   - one vision-capable model or endpoint if image/UI upload should remain supported;
   - one embedding/vector model or endpoint for RAG.
4. Record:
   - `ARK_API_KEY`
   - `ARK_BASE_URL`, commonly an Ark API base URL from the console/docs
   - `DOUBAO_CHAT_MODEL`
   - `DOUBAO_VISION_MODEL`
   - `DOUBAO_EMBEDDING_MODEL`

## File Structure

Create:

- `core/providers/__init__.py`  
  Exposes provider factory helpers.

- `core/providers/base.py`  
  Defines small provider interfaces for chat, summary, vision parsing, and embeddings.

- `core/providers/doubao.py`  
  Implements Doubao / Volcengine Ark provider.

- `core/pdf_parser.py`  
  Extracts text from uploaded PDFs before sending to the LLM.

- `tests/test_settings.py`  
  Tests config precedence and Doubao settings loading.

- `tests/test_doubao_provider.py`  
  Tests request-shaping logic without calling the live API.

- `tests/test_pdf_parser.py`  
  Tests local PDF parsing fallback behavior.

Modify:

- `requirements.txt`  
  Replace Gemini SDK with OpenAI-compatible SDK and add PDF/test dependencies.

- `data/user_config.example.json`  
  Replace Gemini-only config with Doubao/Ark config fields.

- `config/settings.py`  
  Load Ark/Doubao settings from JSON or environment variables.

- `core/llm_client.py`  
  Replace Gemini-specific helper functions with provider-backed helpers.

- `core/rag_engine.py`  
  Replace `GeminiEmbeddingFunction` and Gemini multimodal parsing.

- `core/evaluator.py`  
  Replace Gemini direct calls with provider-backed JSON evaluation.

- `ui/sidebar.py`  
  Rename UI labels and expose Doubao model configuration.

- `ui/main.py`  
  Rename imports and stop building Gemini-specific PDF/image payloads.

- `readme.md` and `RUN_REQUIREMENTS.md`  
  Document Doubao setup and remove Gemini-only requirements.

---

### Task 1: Add Doubao configuration and dependencies

**Files:**
- Modify: `requirements.txt`
- Modify: `data/user_config.example.json`
- Modify: `config/settings.py`
- Test: `tests/test_settings.py`

- [ ] **Step 1: Write the failing config tests**

Create `tests/test_settings.py`:

```python
import json
import os

from config import settings


def test_load_config_reads_doubao_json(tmp_path, monkeypatch):
    config_file = tmp_path / "user_config.json"
    config_file.write_text(
        json.dumps(
            {
                "provider": "doubao",
                "ark_api_key": "json-key",
                "ark_base_url": "https://ark.example/v3",
                "doubao_chat_model": "chat-model",
                "doubao_vision_model": "vision-model",
                "doubao_embedding_model": "embedding-model",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(settings, "CONFIG_FILE", str(config_file))
    monkeypatch.delenv("ARK_API_KEY", raising=False)

    config = settings.load_config()

    assert config["provider"] == "doubao"
    assert config["ark_api_key"] == "json-key"
    assert config["ark_base_url"] == "https://ark.example/v3"
    assert config["doubao_chat_model"] == "chat-model"
    assert config["doubao_vision_model"] == "vision-model"
    assert config["doubao_embedding_model"] == "embedding-model"


def test_load_config_env_overrides_json(tmp_path, monkeypatch):
    config_file = tmp_path / "user_config.json"
    config_file.write_text(
        json.dumps(
            {
                "provider": "doubao",
                "ark_api_key": "json-key",
                "ark_base_url": "json-base",
                "doubao_chat_model": "json-chat",
                "doubao_vision_model": "json-vision",
                "doubao_embedding_model": "json-embedding",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(settings, "CONFIG_FILE", str(config_file))
    monkeypatch.setenv("ARK_API_KEY", "env-key")
    monkeypatch.setenv("ARK_BASE_URL", "env-base")
    monkeypatch.setenv("DOUBAO_CHAT_MODEL", "env-chat")
    monkeypatch.setenv("DOUBAO_VISION_MODEL", "env-vision")
    monkeypatch.setenv("DOUBAO_EMBEDDING_MODEL", "env-embedding")

    config = settings.load_config()

    assert config["ark_api_key"] == "env-key"
    assert config["ark_base_url"] == "env-base"
    assert config["doubao_chat_model"] == "env-chat"
    assert config["doubao_vision_model"] == "env-vision"
    assert config["doubao_embedding_model"] == "env-embedding"
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
pytest tests/test_settings.py -v
```

Expected: FAIL because Doubao config keys are not loaded yet.

- [ ] **Step 3: Update dependencies**

Modify `requirements.txt` to:

```text
chromadb==1.3.5
openai==2.11.0
pandas==2.3.3
pillow==12.0.0
PyYAML==6.0.3
streamlit==1.51.0
watchdog==6.0.0
pypdf==6.4.1
pytest==9.0.2
```

- [ ] **Step 4: Update example config**

Modify `data/user_config.example.json` to:

```json
{
  "provider": "doubao",
  "ark_api_key": "YOUR_VOLCENGINE_ARK_API_KEY_HERE",
  "ark_base_url": "YOUR_ARK_BASE_URL_HERE",
  "doubao_chat_model": "YOUR_DOUBAO_CHAT_MODEL_OR_ENDPOINT_HERE",
  "doubao_vision_model": "YOUR_DOUBAO_VISION_MODEL_OR_ENDPOINT_HERE",
  "doubao_embedding_model": "YOUR_DOUBAO_EMBEDDING_MODEL_OR_ENDPOINT_HERE"
}
```

- [ ] **Step 5: Implement config loading**

Modify `config/settings.py` so `load_config()` keeps JSON support and overlays environment variables:

```python
env_mapping = {
    "ARK_API_KEY": "ark_api_key",
    "ARK_BASE_URL": "ark_base_url",
    "DOUBAO_CHAT_MODEL": "doubao_chat_model",
    "DOUBAO_VISION_MODEL": "doubao_vision_model",
    "DOUBAO_EMBEDDING_MODEL": "doubao_embedding_model",
}

for env_name, config_key in env_mapping.items():
    env_value = os.environ.get(env_name)
    if env_value:
        config[config_key] = env_value

config.setdefault("provider", "doubao")
return config
```

Keep `save_config(config)` unchanged except that it should now persist the new Doubao keys.

- [ ] **Step 6: Run tests to verify config passes**

Run:

```bash
pytest tests/test_settings.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add requirements.txt data/user_config.example.json config/settings.py tests/test_settings.py
git commit -m "chore: add doubao configuration"
```

---

### Task 2: Add provider boundary and Doubao client

**Files:**
- Create: `core/providers/__init__.py`
- Create: `core/providers/base.py`
- Create: `core/providers/doubao.py`
- Test: `tests/test_doubao_provider.py`

- [ ] **Step 1: Write provider request-shaping tests**

Create `tests/test_doubao_provider.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
pytest tests/test_doubao_provider.py -v
```

Expected: FAIL because provider files do not exist.

- [ ] **Step 3: Create provider interface**

Create `core/providers/base.py`:

```python
from typing import Protocol


class LLMProvider(Protocol):
    def chat(self, history, user_input, system_instruction=None):
        ...

    def summarize(self, content, prompt):
        ...

    def parse_image(self, image, prompt):
        ...

    def embed(self, texts):
        ...
```

- [ ] **Step 4: Implement Doubao provider**

Create `core/providers/doubao.py`:

```python
import base64
from io import BytesIO

from openai import OpenAI


class DoubaoProvider:
    def __init__(
        self,
        api_key,
        base_url,
        chat_model,
        vision_model,
        embedding_model,
        client=None,
    ):
        if not api_key:
            raise ValueError("DoubaoProvider 需要 ark_api_key")
        if not base_url:
            raise ValueError("DoubaoProvider 需要 ark_base_url")
        if not chat_model:
            raise ValueError("DoubaoProvider 需要 doubao_chat_model")
        if not embedding_model:
            raise ValueError("DoubaoProvider 需要 doubao_embedding_model")

        self.chat_model = chat_model
        self.vision_model = vision_model or chat_model
        self.embedding_model = embedding_model
        self.client = client or OpenAI(api_key=api_key, base_url=base_url)

    def chat(self, history, user_input, system_instruction=None):
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})

        for item in history or []:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_input})

        response = self.client.chat.completions.create(
            model=self.chat_model,
            messages=messages,
            temperature=0.2,
        )
        text = response.choices[0].message.content or ""
        new_history = list(history or [])
        new_history.append({"role": "user", "content": user_input})
        new_history.append({"role": "assistant", "content": text})
        return text, new_history

    def summarize(self, content, prompt):
        text, _ = self.chat([], f"{prompt}\n\n{str(content)[:8000]}")
        return text.strip()

    def parse_image(self, image, prompt):
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
        data_url = f"data:image/png;base64,{encoded}"

        response = self.client.chat.completions.create(
            model=self.vision_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url},
                        },
                    ],
                }
            ],
            temperature=0.1,
        )
        return response.choices[0].message.content or ""

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=texts,
        )
        return [item.embedding for item in response.data]
```

- [ ] **Step 5: Add provider factory**

Create `core/providers/__init__.py`:

```python
from core.providers.doubao import DoubaoProvider


def create_provider(config):
    provider = config.get("provider", "doubao")
    if provider != "doubao":
        raise ValueError(f"暂不支持的模型供应商: {provider}")

    return DoubaoProvider(
        api_key=config.get("ark_api_key", ""),
        base_url=config.get("ark_base_url", ""),
        chat_model=config.get("doubao_chat_model", ""),
        vision_model=config.get("doubao_vision_model", ""),
        embedding_model=config.get("doubao_embedding_model", ""),
    )
```

- [ ] **Step 6: Run provider tests**

Run:

```bash
pytest tests/test_doubao_provider.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add core/providers tests/test_doubao_provider.py
git commit -m "feat: add doubao provider"
```

---

### Task 3: Replace Gemini helper functions

**Files:**
- Modify: `core/llm_client.py`
- Modify: `ui/main.py`
- Test: `tests/test_doubao_provider.py`

- [ ] **Step 1: Replace Gemini-specific helpers with provider-backed helpers**

Modify `core/llm_client.py` to remove `google.generativeai` imports and expose:

```python
import json
import re

from config.prompts import PromptManager


def get_available_models(config):
    models = []
    for key in ["doubao_chat_model", "doubao_vision_model"]:
        value = config.get(key)
        if value and value not in models:
            models.append(value)
    return models or ["请先在配置中填写豆包模型/Endpoint"]


def extract_json_from_text(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    pattern = r"```(?:json)?\s*(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        longest_match = max(matches, key=len)
        try:
            return json.loads(longest_match.strip())
        except json.JSONDecodeError:
            pass
    return None


def get_chat_response(provider, history, user_input, system_instruction=None):
    try:
        return provider.chat(history, user_input, system_instruction)
    except Exception as e:
        error_msg = f"模型调用出错: {str(e)}"
        print(error_msg)
        return error_msg, history


def generate_summary(provider, content):
    try:
        return provider.summarize(str(content)[:8000], PromptManager.SUMMARY_PROMPT)
    except Exception as e:
        print(f"摘要生成失败: {e}")
        return "未命名业务文档"
```

- [ ] **Step 2: Update imports in `ui/main.py`**

Replace:

```python
from core.llm_client import get_gemini_chat_response, generate_summary, extract_json_from_text
```

With:

```python
from core.llm_client import get_chat_response, generate_summary, extract_json_from_text
```

- [ ] **Step 3: Replace chat calls in `ui/main.py`**

Replace every `get_gemini_chat_response(api_key, selected_model, ...)` call with:

```python
resp_text, updated_history = get_chat_response(
    provider,
    st.session_state["gemini_history"],
    full_payload,
    system_instruction=PromptManager.CORE_SYSTEM_PROMPT,
)
```

For the RAG filtering call, use:

```python
filtered_text, _ = get_chat_response(
    provider,
    [],
    filter_prompt,
)
```

Rename the session key later in Task 7; keep `gemini_history` temporarily to minimize changes in this task.

- [ ] **Step 4: Replace summary calls**

Replace:

```python
summary = generate_summary(api_key, str(final_data), model_name=selected_model)
```

With:

```python
summary = generate_summary(provider, str(final_data))
```

- [ ] **Step 5: Run provider tests**

Run:

```bash
pytest tests/test_doubao_provider.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add core/llm_client.py ui/main.py
git commit -m "refactor: route generation through provider"
```

---

### Task 4: Replace RAG embeddings and PDF/image parsing

**Files:**
- Create: `core/pdf_parser.py`
- Modify: `core/rag_engine.py`
- Modify: `ui/main.py`
- Test: `tests/test_pdf_parser.py`

- [ ] **Step 1: Write PDF parser tests**

Create `tests/test_pdf_parser.py`:

```python
from io import BytesIO

from core.pdf_parser import extract_pdf_text


def test_extract_pdf_text_returns_error_marker_for_invalid_pdf():
    result = extract_pdf_text(BytesIO(b"not a pdf"))
    assert result.startswith("[PDF解析失败]")
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
pytest tests/test_pdf_parser.py -v
```

Expected: FAIL because `core/pdf_parser.py` does not exist.

- [ ] **Step 3: Add local PDF parser**

Create `core/pdf_parser.py`:

```python
from pypdf import PdfReader


def extract_pdf_text(file_obj, max_chars=20000):
    try:
        file_obj.seek(0)
        reader = PdfReader(file_obj)
        parts = []
        for page in reader.pages:
            text = page.extract_text() or ""
            if text.strip():
                parts.append(text.strip())
            if sum(len(part) for part in parts) >= max_chars:
                break
        content = "\n\n".join(parts).strip()
        return content[:max_chars] if content else "[PDF解析为空] 当前 PDF 可能是扫描件或图片型 PDF"
    except Exception as e:
        return f"[PDF解析失败] {str(e)}"
```

- [ ] **Step 4: Replace Gemini embedding function**

Modify the bottom of `core/rag_engine.py`:

```python
class DoubaoEmbeddingFunction(chromadb.EmbeddingFunction):
    def __init__(self, provider):
        self.provider = provider

    def __call__(self, input):
        if isinstance(input, str):
            input = [input]
        try:
            return self.provider.embed(input)
        except Exception as e:
            print(f"向量生成失败: {e}")
            return [[0.0] * 1024 for _ in input]
```

Set a Doubao-specific DB path near the top:

```python
DB_PATH = os.path.join(BASE_DIR, "data", "vector_db_doubao")
```

Modify `RAGEngine.__init__`:

```python
def __init__(self, provider):
    if not provider:
        raise ValueError("RAG Engine 需要模型 Provider")
    self.client = chromadb.PersistentClient(path=DB_PATH)
    self.embedding_fn = DoubaoEmbeddingFunction(provider)
    self.provider = provider
    self.history_coll = self.client.get_or_create_collection(
        name="history_cases_doubao",
        embedding_function=self.embedding_fn,
    )
    self.knowledge_coll = self.client.get_or_create_collection(
        name="company_knowledge_doubao",
        embedding_function=self.embedding_fn,
    )
```

- [ ] **Step 5: Replace Gemini PDF/image parser in `RAGEngine.parse_file_content`**

Use:

```python
from core.pdf_parser import extract_pdf_text
```

Then implement:

```python
def parse_file_content(self, file_obj, file_type, model_name=None):
    try:
        file_obj.seek(0)
        prompt = PromptManager.MULTIMODAL_PARSE_PROMPT

        if "image" in file_type:
            img = Image.open(file_obj)
            return self.provider.parse_image(img, prompt)

        if "pdf" in file_type:
            return extract_pdf_text(file_obj)

        return file_obj.read().decode("utf-8")
    except Exception as e:
        return f"[解析失败] {str(e)}"
```

- [ ] **Step 6: Update `ui/main.py` PDF/image prompt construction**

Replace the Gemini-specific PDF payload:

```python
prompt_content.extend([f"文档 {file.name}:", {"mime_type": "application/pdf", "data": file.read()}])
```

With:

```python
parsed_text = rag_engine.parse_file_content(file, file.type)
prompt_content.append(f"文档 {file.name}:\n{parsed_text}")
preview_txt += parsed_text[:500]
```

Replace the image payload:

```python
prompt_content.extend([f"图片 {file.name}:", img])
```

With:

```python
parsed_text = rag_engine.parse_file_content(file, file.type)
prompt_content.append(f"图片 {file.name} 解析结果:\n{parsed_text}")
preview_txt += parsed_text[:500]
```

- [ ] **Step 7: Run parser test**

Run:

```bash
pytest tests/test_pdf_parser.py -v
```

Expected: PASS.

- [ ] **Step 8: Commit**

```bash
git add core/pdf_parser.py core/rag_engine.py ui/main.py tests/test_pdf_parser.py
git commit -m "feat: use doubao embeddings and local document parsing"
```

---

### Task 5: Replace evaluator Gemini dependency

**Files:**
- Modify: `core/evaluator.py`
- Modify: `ui/main.py`
- Test: `tests/test_doubao_provider.py`

- [ ] **Step 1: Refactor evaluator constructor**

Modify `core/evaluator.py`:

```python
class Evaluator:
    def __init__(self, provider):
        if not provider:
            raise ValueError("Evaluator 需要模型 Provider")
        self.provider = provider
```

- [ ] **Step 2: Refactor evaluation call**

Replace the direct Gemini call with:

```python
prompt_text = PromptManager.get_evaluation_prompt(
    prd_text,
    current_cases,
    rag_text=rag_context,
    golden_cases_text=golden_cases_content,
)

response_text, _ = self.provider.chat(
    [],
    prompt_text,
    system_instruction=PromptManager.EVALUATOR_SYSTEM_PROMPT,
)

report_json = extract_json_from_text(response_text)
```

Keep the existing fallback JSON when parsing fails.

- [ ] **Step 3: Update evaluator construction in `ui/main.py`**

Replace:

```python
evaluator = Evaluator(api_key)
```

With:

```python
evaluator = Evaluator(provider)
```

- [ ] **Step 4: Run tests**

Run:

```bash
pytest tests/test_doubao_provider.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add core/evaluator.py ui/main.py
git commit -m "refactor: route evaluator through provider"
```

---

### Task 6: Update sidebar and provider lifecycle

**Files:**
- Modify: `ui/sidebar.py`
- Modify: `ui/main.py`
- Modify: `config/settings.py`

- [ ] **Step 1: Update sidebar labels**

Modify `ui/sidebar.py` so it displays:

```python
st.header("🔑 豆包 / 火山方舟配置")

ark_api_key = st.text_input(
    "Ark API Key",
    value=config.get("ark_api_key", ""),
    type="password",
)
ark_base_url = st.text_input(
    "Ark Base URL",
    value=config.get("ark_base_url", ""),
)
chat_model = st.text_input(
    "文本模型/Endpoint",
    value=config.get("doubao_chat_model", ""),
)
vision_model = st.text_input(
    "视觉模型/Endpoint",
    value=config.get("doubao_vision_model", ""),
)
embedding_model = st.text_input(
    "向量模型/Endpoint",
    value=config.get("doubao_embedding_model", ""),
)
```

Save:

```python
save_config(
    {
        "provider": "doubao",
        "ark_api_key": ark_api_key,
        "ark_base_url": ark_base_url,
        "doubao_chat_model": chat_model,
        "doubao_vision_model": vision_model,
        "doubao_embedding_model": embedding_model,
    }
)
```

Return:

```python
return config
```

- [ ] **Step 2: Create provider in `ui/main.py`**

At imports:

```python
from config.settings import setup_proxy, load_config
from core.providers import create_provider
```

In `main()`:

```python
config = render_sidebar()
provider = None
rag_engine = None
evaluator = None

if config.get("ark_api_key"):
    try:
        provider = create_provider(config)
        rag_engine = RAGEngine(provider)
        evaluator = Evaluator(provider)
    except Exception as e:
        st.sidebar.error(f"引擎初始化失败: {e}")
```

Replace `api_key` checks with:

```python
if not provider:
    st.error("请配置火山方舟 API Key、Base URL 和模型/Endpoint")
    st.stop()
```

- [ ] **Step 3: Rename session state**

Replace `gemini_history` with `llm_history`:

```python
if "llm_history" not in st.session_state:
    st.session_state["llm_history"] = []
```

Replace every access to `st.session_state["gemini_history"]` with `st.session_state["llm_history"]`.

- [ ] **Step 4: Commit**

```bash
git add ui/sidebar.py ui/main.py config/settings.py
git commit -m "feat: expose doubao settings in sidebar"
```

---

### Task 7: Update Docker, runtime docs, and README

**Files:**
- Modify: `docker-compose.yml`
- Modify: `Dockerfile`
- Modify: `readme.md`
- Modify: `RUN_REQUIREMENTS.md`

- [ ] **Step 1: Update Docker Compose environment**

Replace Gemini/proxy-focused environment variables with:

```yaml
environment:
  - ARK_API_KEY=${ARK_API_KEY:-}
  - ARK_BASE_URL=${ARK_BASE_URL:-}
  - DOUBAO_CHAT_MODEL=${DOUBAO_CHAT_MODEL:-}
  - DOUBAO_VISION_MODEL=${DOUBAO_VISION_MODEL:-}
  - DOUBAO_EMBEDDING_MODEL=${DOUBAO_EMBEDDING_MODEL:-}
```

Do not include Google/Gemini proxy defaults.

- [ ] **Step 2: Update README install section**

Replace Gemini setup text with:

```markdown
#### 配置火山方舟 / 豆包

1. 在火山方舟控制台开通豆包模型服务。
2. 创建 API Key。
3. 选择文本、视觉、向量模型或 Endpoint。
4. 复制 `data/user_config.example.json` 为 `data/user_config.json` 并填写配置。

```json
{
  "provider": "doubao",
  "ark_api_key": "YOUR_VOLCENGINE_ARK_API_KEY_HERE",
  "ark_base_url": "YOUR_ARK_BASE_URL_HERE",
  "doubao_chat_model": "YOUR_DOUBAO_CHAT_MODEL_OR_ENDPOINT_HERE",
  "doubao_vision_model": "YOUR_DOUBAO_VISION_MODEL_OR_ENDPOINT_HERE",
  "doubao_embedding_model": "YOUR_DOUBAO_EMBEDDING_MODEL_OR_ENDPOINT_HERE"
}
```
```

- [ ] **Step 3: Update runtime requirements doc**

In `RUN_REQUIREMENTS.md`, replace Gemini entries with:

```markdown
项目依赖火山方舟 / 豆包 API：

- 文本生成：豆包文本模型或 Endpoint
- 图片/UI 图解析：豆包视觉模型或 Endpoint
- 向量嵌入：豆包向量/Embedding 模型或 Endpoint
- PDF：默认本地抽取文字，扫描件需要后续 OCR/视觉增强
```

- [ ] **Step 4: Commit**

```bash
git add docker-compose.yml Dockerfile readme.md RUN_REQUIREMENTS.md
git commit -m "docs: document doubao runtime setup"
```

---

### Task 8: Verification without leaking keys

**Files:**
- No code changes unless tests expose failures.

- [ ] **Step 1: Run unit tests**

Run:

```bash
pytest -v
```

Expected: all tests pass, no live API calls.

- [ ] **Step 2: Verify no Gemini imports remain**

Run:

```bash
rg -n "google.generativeai|Gemini|GEMINI|get_gemini|text-embedding-004" .
```

Expected: only historical changelog text if intentionally kept; no active code references.

- [ ] **Step 3: Verify secrets are ignored**

Run:

```bash
git status --short
git check-ignore -v data/user_config.json
```

Expected:

```text
.gitignore:...:data/user_config.json data/user_config.json
```

- [ ] **Step 4: Optional live smoke test**

Only run this after the user provides a valid Ark API key and model IDs locally.

PowerShell:

```powershell
$env:ARK_API_KEY="..."
$env:ARK_BASE_URL="..."
$env:DOUBAO_CHAT_MODEL="..."
$env:DOUBAO_VISION_MODEL="..."
$env:DOUBAO_EMBEDDING_MODEL="..."
streamlit run ui/main.py
```

Manual expected result:

- Sidebar accepts Doubao settings.
- Uploading `test_prd/prd.txt` can generate cases.
- Uploading `test_prd/test_fig.png` can produce image-derived context if vision model is configured.
- Uploading `test_prd/test_prd.pdf` extracts text locally.
- Knowledge-base upload creates data under `data/vector_db_doubao`.

- [ ] **Step 5: Commit fixes if verification reveals issues**

If any verification step fails, make the smallest fix and commit:

```bash
git add <changed-files>
git commit -m "fix: complete doubao migration verification"
```

---

## Rollout Notes

- First rollout should support text PRD and local PDF text extraction.
- Image/UI upload can remain enabled if the selected Doubao vision model supports image understanding.
- Scanned PDFs are a second-phase enhancement: convert pages to images and send selected pages to the vision model, or add OCR.
- Existing `data/vector_db/` generated by Gemini embeddings should not be reused.
- Keep `data/user_config.json` ignored.

## Source Notes

- Volcengine Doubao product docs describe Doubao model families, including visual understanding and vector models.
- Volcengine Ark CLI docs show Responses API calls with text and multimodal image inputs.
- Volcengine Ark docs/search results describe OpenAI-compatible Chat Completions, embeddings, and multimodal API usage.

