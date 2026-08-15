"""
Provider-agnostic LLM client. Uses the OpenAI-compatible chat completions
API so it can point at a private enterprise LLM endpoint (data stays
in-VPC) just as easily as a public provider — set LLM_API_BASE /
LLM_API_KEY / LLM_MODEL in .env.
"""
from __future__ import annotations

from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from src.generation.prompt_templates import SYSTEM_PROMPT


class LLMClient:
    def __init__(self, api_base: str | None = None, api_key: str | None = None, model: str | None = None):
        from openai import OpenAI

        self.model = model or settings.llm_model
        self.client = OpenAI(base_url=api_base or settings.llm_api_base, api_key=api_key or settings.llm_api_key)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def generate(self, user_prompt: str, temperature: float = 0.0) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""
