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
        self.client = client or OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=90,
            max_retries=1,
        )
        self.http_client = http_client or httpx.Client(timeout=90)

    def _normalize_text_content(self, content):
        if isinstance(content, list):
            return "\n\n".join(str(item) for item in content if item is not None)
        return str(content)

    def chat(self, history, user_input, system_instruction=None):
        normalized_user_input = self._normalize_text_content(user_input)
        request_user_input = normalized_user_input

        if history:
            history_text = self._normalize_history(history)
            if history_text:
                request_user_input = (
                    f"【历史对话】\n{history_text}\n\n"
                    f"【本次用户输入】\n{normalized_user_input}"
                )

        text = self._request_chat_text(request_user_input, system_instruction)

        new_history = list(history or [])
        new_history.append({"role": "user", "content": normalized_user_input})
        new_history.append({"role": "assistant", "content": text})
        return text, new_history

    def _request_chat_text(self, user_text, system_instruction=None):
        if self._prefer_chat_completions():
            try:
                response_data = self._post_chat_completions(
                    self._build_chat_completions_payload(user_text, system_instruction)
                )
                return self._extract_chat_completions_text(response_data)
            except httpx.HTTPError:
                pass

        response_data = self._post_responses(
            self._build_responses_payload(user_text, system_instruction)
        )
        return self._extract_responses_text(response_data)

    def _prefer_chat_completions(self):
        return "turbo" in self.chat_model.lower()

    def _build_chat_completions_payload(self, user_text, system_instruction=None):
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": str(system_instruction)})
        messages.append({"role": "user", "content": str(user_text)})
        return {
            "model": self.chat_model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 2048,
            "thinking": {"type": "disabled"},
        }

    def _build_responses_payload(self, user_text, system_instruction=None):
        response_input = []
        if system_instruction:
            response_input.append(self._responses_message("system", system_instruction))
        response_input.append(self._responses_message("user", user_text))
        return {
            "model": self.chat_model,
            "input": response_input,
            "temperature": 0.2,
            "max_output_tokens": 4096,
            "thinking": {"type": "disabled"},
        }

    def _normalize_history(self, history):
        parts = []
        for item in history or []:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and content:
                parts.append(f"{role}: {self._normalize_text_content(content)}")
        return "\n\n".join(parts)

    def _responses_message(self, role, text):
        return {
            "role": role,
            "content": [{"type": "input_text", "text": str(text)}],
        }

    def _post_responses(self, payload):
        response = self.http_client.post(
            f"{self.base_url}/responses",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )

        if response.status_code == 400 and "thinking" in payload:
            fallback_payload = dict(payload)
            fallback_payload.pop("thinking", None)
            response = self.http_client.post(
                f"{self.base_url}/responses",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=fallback_payload,
            )

        response.raise_for_status()
        return response.json()

    def _post_chat_completions(self, payload):
        response = self.http_client.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )

        if response.status_code == 400 and "thinking" in payload:
            fallback_payload = dict(payload)
            fallback_payload.pop("thinking", None)
            response = self.http_client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=fallback_payload,
            )

        response.raise_for_status()
        return response.json()

    def _extract_responses_text(self, response_data):
        if response_data.get("output_text"):
            return response_data["output_text"] or ""

        texts = []
        for item in response_data.get("output", []) or []:
            for content in item.get("content", []) or []:
                if content.get("type") in {"output_text", "text"} and content.get("text"):
                    texts.append(content["text"])

        if texts:
            return "\n".join(texts)

        choices = response_data.get("choices", []) or []
        if choices:
            message = choices[0].get("message", {})
            return message.get("content") or ""

        return ""

    def _extract_chat_completions_text(self, response_data):
        choices = response_data.get("choices", []) or []
        if not choices:
            return ""

        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, dict) and item.get("text"):
                    texts.append(item["text"])
            return "\n".join(texts)
        return ""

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
