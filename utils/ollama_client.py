"""
Ollama API wrapper for local LLM inference.
Supports any model installed via: ollama pull <model_name>

Recommended free models (in order of quality for this task):
  1. llama3.1:8b     → Best quality, ~5GB VRAM
  2. mistral:7b      → Excellent, ~4GB VRAM
  3. llama3.2:3b     → Fast, ~2GB VRAM (less accurate)
  4. phi3:mini       → Very fast, ~2GB VRAM (least accurate)
  5. gemma2:9b       → Good alternative, ~6GB VRAM

Install a model: ollama pull llama3.1:8b
Start Ollama:    ollama serve
"""

import json
import urllib.request
import urllib.error
import time
from typing import Optional


class OllamaClient:
    def __init__(
        self,
        model: str = "llama3.1:8b",
        base_url: str = "http://localhost:11434",
        timeout: int = 120,
        temperature: float = 0.1,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature

    def _call(self, prompt: str, system: str = "", response_format: Optional[dict] = None) -> str:
        """Make a single call to Ollama generate endpoint."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "top_p": 0.9,
                "num_predict": 1024,
            },
        }
        if response_format:
            payload["format"] = response_format

        payload_bytes = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result["message"]["content"].strip()
        except urllib.error.URLError as e:
            raise ConnectionError(
                f"\n❌ Cannot connect to Ollama at {self.base_url}\n"
                f"   → Make sure Ollama is running: `ollama serve`\n"
                f"   → Pull a model first: `ollama pull {self.model}`\n"
                f"   Original error: {e}"
            )

    def generate(
        self,
        prompt: str,
        system: str = "",
        retries: int = 2,
        response_format: Optional[dict] = None,
    ) -> str:
        """Generate with retries on transient failures."""
        last_err = None
        for attempt in range(retries + 1):
            try:
                return self._call(prompt, system, response_format)
            except ConnectionError:
                raise
            except Exception as e:
                last_err = e
                if attempt < retries:
                    time.sleep(2)
        raise RuntimeError(f"Ollama call failed after {retries+1} attempts: {last_err}")

    def check_available(self) -> bool:
        """Check if Ollama is running and model is available."""
        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/tags", method="GET"
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m["name"].split(":")[0] for m in data.get("models", [])]
                model_base = self.model.split(":")[0]
                return model_base in models
        except Exception:
            return False

    def list_models(self) -> list:
        """List all available Ollama models."""
        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/tags", method="GET"
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [m["name"] for m in data.get("models", [])]
        except Exception:
            return []
