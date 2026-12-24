"""Local-only transport for Ollama. No proxy, redirect, cloud model or retry."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import (HTTPRedirectHandler, ProxyHandler, Request, build_opener)

from . import config as c
from .schemas import strict_loads


class LocalLLMError(RuntimeError):
    """A local model/transport failure; caller must not fabricate output."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@dataclass(frozen=True)
class GenerationResult:
    content: dict
    raw_response: str
    wall_seconds: float
    timing: dict


class OllamaClient:
    def __init__(self):
        self._opener = build_opener(ProxyHandler({}), NoRedirect())

    def _request(self, path, payload=None):
        if path not in ("/api/tags", "/api/version", "/api/generate"):
            raise LocalLLMError("Unsupported local endpoint.")
        if c.OLLAMA_BASE_URL != "http://127.0.0.1:11435":
            raise LocalLLMError("Only the pinned loopback research server is allowed.")
        try:
            data = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
            request = Request(c.OLLAMA_BASE_URL + path, data=data,
                              headers={"Content-Type": "application/json"})
            with self._opener.open(request, timeout=c.REQUEST_TIMEOUT_SECONDS) as response:
                if response.status != 200:
                    raise LocalLLMError("Non-200 local API response.")
                raw = response.read(c.MAX_RESPONSE_BYTES + 1)
            if len(raw) > c.MAX_RESPONSE_BYTES:
                raise LocalLLMError("Local API response exceeded size limit.")
            obj = strict_loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise LocalLLMError("Local API returned invalid JSON structure.")
            return obj
        except LocalLLMError:
            raise
        except HTTPError as exc:
            raise LocalLLMError(f"Local API HTTP error {exc.code}.") from None
        except (URLError, TimeoutError, OSError, ValueError, UnicodeError, TypeError):
            raise LocalLLMError("Local Ollama transport or JSON decoding failed.") from None

    def verify_model(self):
        tags = self._request("/api/tags")
        rows = tags.get("models")
        if not isinstance(rows, list):
            raise LocalLLMError("Invalid local model list.")
        matching = [r for r in rows if isinstance(r, dict) and r.get("name") == c.OLLAMA_MODEL]
        if len(matching) != 1:
            raise LocalLLMError("Pinned model not found on dedicated local server.")
        row = matching[0]
        if row.get("digest") != c.OLLAMA_MODEL_DIGEST:
            raise LocalLLMError("Pinned model digest mismatch; do not switch models mid-experiment.")
        return {"model": c.OLLAMA_MODEL, "digest": c.OLLAMA_MODEL_DIGEST}

    def version(self):
        info = self._request("/api/version")
        version = info.get("version")
        if not isinstance(version, str) or not version:
            raise LocalLLMError("Could not establish server version.")
        return version

    def generate_json(self, prompt):
        """No automatic retry; caller handles failure explicitly.

        In phase 10.9.2 invoke only with synthetic text. Live study configuration
        and report-generation prompt are frozen later.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise LocalLLMError("A nonempty text prompt is required.")
        payload = {
            "model": c.OLLAMA_MODEL, "prompt": prompt, "stream": False,
            "format": "json", "keep_alive": "10m",
            "options": {"temperature": c.TEMPERATURE, "seed": c.SEED,
                        "num_ctx": c.CONTEXT_LENGTH, "num_predict": c.MAX_OUTPUT_TOKENS},
        }
        started = time.perf_counter()
        reply = self._request("/api/generate", payload)
        seconds = time.perf_counter() - started
        if reply.get("done") is not True or reply.get("done_reason") not in (None, "stop"):
            raise LocalLLMError("Local generation incomplete or truncated.")
        if reply.get("model") != c.OLLAMA_MODEL:
            raise LocalLLMError("Unexpected responding model.")
        raw = reply.get("response")
        if not isinstance(raw, str):
            raise LocalLLMError("Missing local generated response.")
        try:
            content = strict_loads(raw)
        except (ValueError, TypeError):
            raise LocalLLMError("Model output was not strict JSON.") from None
        if not isinstance(content, dict):
            raise LocalLLMError("Model output was not a JSON object.")
        timing = {}
        for field in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration",
                      "prompt_eval_count", "eval_count"):
            value = reply.get(field)
            if type(value) is int and value >= 0:
                timing[field] = value  # durations are nanoseconds
        return GenerationResult(content, raw, seconds, timing)


def verify_cloud_disabled_log():
    """Check observed startup marker; not proof of end-to-end DUA compliance."""
    temp = os.environ.get("TEMP")
    if not temp:
        raise LocalLLMError("Windows TEMP is unavailable.")
    path = Path(temp) / "ollama-research.log"
    try:
        last = None
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if "ollama cloud disabled:" in line.lower():
                    last = line.lower()
    except OSError:
        raise LocalLLMError("Cannot read dedicated server startup log.") from None
    if not last or "ollama cloud disabled: true" not in last:
        raise LocalLLMError("Dedicated server cloud-disabled marker not confirmed.")
    return True
