import os
import json
import logging
from typing import Optional, Dict, Any
from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class GroqClient:
    """Client for interacting with Groq API using the official SDK."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        safeguard_model: Optional[str] = None,
        general_model: Optional[str] = None,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.safeguard_model = safeguard_model or os.getenv(
            "GROQ_SAFEGUARD_MODEL", "openai/gpt-oss-safeguard-20b"
        )
        self.general_model = general_model or os.getenv(
            "GROQ_GENERAL_MODEL", "openai/gpt-oss-20b"
        )

        if not self.api_key:
            raise ValueError("GROQ_API_KEY environment variable not set")

        self.client = Groq(api_key=self.api_key)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def call_safeguard_model(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.3
    ) -> Dict[str, Any]:
        """Call the safeguard model for policy-driven classification."""
        return self._call_model(
            model=self.safeguard_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def call_general_model(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.7
    ) -> Dict[str, Any]:
        """Call the general model for rewrite suggestions."""
        return self._call_model(
            model=self.general_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
        )

    def _call_model(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
    ) -> Dict[str, Any]:
        """Internal method to call a model via Groq API."""
        try:
            completion = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_completion_tokens=2048,
                top_p=1,
                stream=False,
            )

            if completion.choices and len(completion.choices) > 0:
                return {
                    "content": completion.choices[0].message.content,
                    "model": completion.model,
                    "usage": {
                        "prompt_tokens": completion.usage.prompt_tokens,
                        "completion_tokens": completion.usage.completion_tokens,
                        "total_tokens": completion.usage.total_tokens,
                    },
                }
            else:
                raise ValueError("Unexpected response format from Groq API")

        except Exception as e:
            logger.error(f"Groq API request failed: {e}")
            raise

    def parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """Parse JSON from model response, with fallback to empty object."""
        try:
            json_start = response_text.find("{")
            json_end = response_text.rfind("}") + 1
            if json_start != -1 and json_end > json_start:
                json_str = response_text[json_start:json_end]
                return json.loads(json_str)
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON from response, returning empty object")
        return {}
