"""LLM access.

Every call goes through a content-addressed disk cache. That is not a nicety:
the evaluation runs ~200 generations plus ~200 judge calls, and without the
cache the README's "reproduce in under 15 minutes" promise is false on a cold
run. With it, `make evaluate` is a few seconds. Delete outputs/cache/ or pass
fresh=True to actually hit the API again.

Provider is agentrouter.org behind an Anthropic-compatible surface.
"""

import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

CACHE_DIR = Path("outputs/cache")
DEFAULT_BASE_URL = "https://agentrouter.org"
DEFAULT_MODEL = "deepseek-v4-flash"

FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, model: str | None = None, cache: bool = True):
        load_dotenv()
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill it in."
            )
        self.model = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
        self.client = Anthropic(
            api_key=key,
            base_url=os.environ.get("ANTHROPIC_BASE_URL", DEFAULT_BASE_URL),
        )
        self.cache = cache
        self.calls = 0
        self.hits = 0

    def _cache_path(self, payload: dict) -> Path:
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:32]
        return CACHE_DIR / f"{digest}.json"

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        retries: int = 3,
        fresh: bool = False,
    ) -> str:
        payload = {
            "model": self.model,
            "system": system,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        path = self._cache_path(payload)

        if self.cache and not fresh and path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["text"]

        last = None
        for attempt in range(retries):
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system or "",
                    messages=[{"role": "user", "content": prompt}],
                )
                text = "".join(
                    block.text for block in response.content if block.type == "text"
                )
                break
            except Exception as exc:  # noqa: BLE001 - provider errors are opaque
                last = exc
                if attempt == retries - 1:
                    raise LLMError(f"{type(exc).__name__}: {exc}") from exc
                time.sleep(2**attempt)
        else:  # pragma: no cover
            raise LLMError(str(last))

        self.calls += 1
        if self.cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({**payload, "text": text}), encoding="utf-8")
        return text

    def json(self, prompt: str, system: str | None = None, **kwargs) -> dict:
        """complete() then parse. Models here like to wrap JSON in fences."""
        raw = self.complete(prompt, system=system, **kwargs)
        fenced = FENCE.search(raw)
        candidate = fenced.group(1) if fenced else raw
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            start, end = candidate.find("{"), candidate.rfind("}")
            if start >= 0 and end > start:
                try:
                    return json.loads(candidate[start : end + 1])
                except json.JSONDecodeError:
                    pass
        raise LLMError(f"could not parse JSON from response: {raw[:300]!r}")

    def complete_many(self, jobs: list[dict], workers: int = 8) -> list[str | None]:
        """Run many prompts concurrently, preserving order.

        Kept modest because the box is small and the provider rate-limits.
        Failures come back as None rather than killing the batch — the caller
        decides whether a partial result is acceptable.
        """
        def one(job: dict):
            try:
                return self.complete(**job)
            except LLMError:
                return None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, jobs))

    def stats(self) -> str:
        return f"{self.calls} api calls, {self.hits} cache hits"
