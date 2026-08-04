import base64
from io import BytesIO

import httpx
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
        http_client=None,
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
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.client = client or OpenAI(api_key=api_key, base_url=base_url)
        self.http_client = http_client or httpx.Client(timeout=60)

    def _normalize_text_content(self, content):
        if isinstance(content, list):
            return "\n\n".join(str(item) for item in content if item is not None)
        return str(content)

    def chat(self, history, user_input, system_instruction=None):
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})

        for item in history or []:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": self._normalize_text_content(content)})

        normalized_user_input = self._normalize_text_content(user_input)
        messages.append({"role": "user", "content": normalized_user_input})

        response = self.client.chat.completions.create(
            model=self.chat_model,
            messages=messages,
            temperature=0.2,
        )
        text = response.choices[0].message.content or ""
        new_history = list(history or [])
        new_history.append({"role": "user", "content": normalized_user_input})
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

        if "embedding-vision" in self.embedding_model:
            return self._embed_multimodal_texts(texts)

        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def _embed_multimodal_texts(self, texts):
        embeddings = []
        for text in texts:
            response = self.http_client.post(
                f"{self.base_url}/embeddings/multimodal",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.embedding_model,
                    "encoding_format": "float",
                    "input": [{"type": "text", "text": str(text)}],
                },
            )
            response.raise_for_status()
            data = response.json().get("data", {})
            embedding = data.get("embedding") if isinstance(data, dict) else None
            if not embedding:
                raise ValueError("Doubao multimodal embedding response missing data.embedding")
            embeddings.append(embedding)
        return embeddings
