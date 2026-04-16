"""
Groq API Client — Drop-in replacement for OllamaClient.
===============================================================
Uses Groq's OpenAI-compatible /chat/completions endpoint.

Supported models on Groq (as of April 2026):
  - meta-llama/llama-4-maverick-17b-128e-instruct  (fast, 128K ctx)
  - meta-llama/llama-4-scout-17b-16e-instruct       (lightweight)
  - llama-3.3-70b-versatile                         (high accuracy)
  - llama3-70b-8192                                 (classic)
  - mixtral-8x7b-32768                              (MoE, fast)
  - gemma2-9b-it                                    (Google)

The model "gpt-oss-120b" on Groq is:
  moonshotai/kimi-k1.5-32k  (or check via: https://console.groq.com/docs/models)
  Most likely you want:  meta-llama/llama-4-maverick-17b-128e-instruct

Set up:
  pip install groq
  export GROQ_API_KEY="gsk_..."
  python main.py --backend groq --model meta-llama/llama-4-maverick-17b-128e-instruct --task all --ablation
"""

import json
import os
import time
from typing import Optional


class GroqClient:
    """
    Groq API wrapper with the EXACT same interface as OllamaClient,
    so all pipeline code (FANTA, TPTC) can use it without modification.
    
    JSON-mode enforcement:
    - When response_format is provided, we set Groq's built-in
      response_format={"type": "json_object"} which guarantees valid JSON output.
    """

    def __init__(
        self,
        model: str = "meta-llama/llama-4-maverick-17b-128e-instruct",
        api_key: Optional[str] = None,
        temperature: float = 0.05,
        max_tokens: int = 1024,
        timeout: int = 120,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

        # Resolve API key: argument → env var
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "\n❌ GROQ_API_KEY is not set!\n"
                "   → export GROQ_API_KEY='gsk_...'\n"
                "   → Or pass it via: GroqClient(api_key='gsk_...')"
            )

        # Lazy import so groq package only needed when using this client
        try:
            from groq import Groq
            self._client = Groq(api_key=self.api_key, timeout=self.timeout)
        except ImportError:
            raise ImportError(
                "\n❌ The 'groq' package is not installed.\n"
                "   → pip install groq"
            )

    def _call(
        self,
        prompt: str,
        system: str = "",
        response_format: Optional[dict] = None,
    ) -> str:
        """Make a single call to Groq chat completion endpoint."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        # Groq enforces JSON via response_format={"type": "json_object"}
        # We ignore the detailed schema (Groq doesn't support full JSON schema)
        # but the json_object mode guarantees parseable JSON output.
        if response_format is not None:
            kwargs["response_format"] = {"type": "json_object"}

        completion = self._client.chat.completions.create(**kwargs)
        return completion.choices[0].message.content.strip()

    def generate(
        self,
        prompt: str,
        system: str = "",
        retries: int = 2,
        response_format: Optional[dict] = None,
    ) -> str:
        """Generate with retries on transient failures (rate limits, timeouts)."""
        last_err = None
        for attempt in range(retries + 1):
            try:
                return self._call(prompt, system, response_format)
            except Exception as e:
                last_err = e
                err_str = str(e).lower()
                # Rate limit — back off
                if "rate_limit" in err_str or "429" in err_str:
                    wait = 10 * (attempt + 1)
                    print(f"   ⚠️  Rate limit hit. Waiting {wait}s before retry {attempt+1}...")
                    time.sleep(wait)
                elif attempt < retries:
                    time.sleep(2)
        raise RuntimeError(f"Groq call failed after {retries+1} attempts: {last_err}")

    def check_available(self) -> bool:
        """Check if the API key is valid and model is accessible."""
        try:
            models = self.list_models()
            model_base = self.model.split("/")[-1] if "/" in self.model else self.model
            # Groq model IDs contain the model name, do a loose match
            return any(model_base.split("-")[0] in m for m in models)
        except Exception:
            return False

    def list_models(self) -> list:
        """List all models available on Groq."""
        try:
            models = self._client.models.list()
            return [m.id for m in models.data]
        except Exception:
            return []
