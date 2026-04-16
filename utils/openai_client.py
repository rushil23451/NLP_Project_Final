import json
import logging
import time
import os
from typing import Dict, Optional

logger = logging.getLogger(__name__)

class OpenAIClient:
    """Wrapper for OpenAI API allowing drop-in replacement for Ollama/Groq."""
    
    def __init__(self, api_key: str = None, model: str = "gpt-4o-mini", temperature: float = 0.05):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "\n\u274c The 'openai' package is not installed.\n"
                "   \u2192 pip install openai"
            )
            
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "\n\u274c OPENAI_API_KEY is not set!\n"
                "   \u2192 export OPENAI_API_KEY='sk-...'\n"
                "   \u2192 Or pass it via: OpenAIClient(api_key='sk-...')"
            )
        self._client = OpenAI(api_key=self.api_key)
        self.model = model
        self.temperature = temperature

    def _call(self, prompt: str, system: str = "", response_format: Optional[Dict] = None, temperature: float = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        # Fallback to self.temperature if not explicitly specified
        temp = temperature if temperature is not None else self.temperature

        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temp,
        }
        
        # In OpenAI, if response_format is JSON, we must include "json" in the prompt.
        if response_format and response_format.get("type") == "object":
            kwargs["response_format"] = {"type": "json_object"}
            
            # OpenAI requires the word 'json' to appear in the message when using json_object mode
            if "json" not in prompt.lower() and "json" not in system.lower():
                messages[0]["content"] += "\nEnsure the output is in JSON format."

        completion = self._client.chat.completions.create(**kwargs)
        return completion.choices[0].message.content

    def generate(self, prompt: str, system: str = "", response_format: Optional[Dict] = None, temperature: float = None) -> str:
        """
        Generates text. Retries on rate limits since OpenAI can sometimes hit free-tier caps.
        """
        max_retries = 3
        backoff = [10, 20, 30] 
        
        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    logger.debug(f"   \u26a0\ufe0f Retrying OpenAI generation (Attempt {attempt+1}/{max_retries})...")
                res = self._call(prompt, system, response_format, temperature)
                return res
            except Exception as e:
                # Naive rate limit detection
                if "429" in str(e):
                    wait = backoff[min(attempt, len(backoff)-1)]
                    print(f"   \u26a0\ufe0f  Rate limit hit. Waiting {wait}s before retry {attempt+1}...")
                    time.sleep(wait)
                else:
                    raise e
        
        # Final attempt
        return self._call(prompt, system, response_format, temperature)
