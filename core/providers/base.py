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
