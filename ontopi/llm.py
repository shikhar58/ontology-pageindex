"""LLM gateway: the only way any stage talks to a model.

Every call goes through `LLMGateway.complete`, which
  * serves repeated prompts from a disk cache keyed by a hash of (provider, model, messages, params),
  * logs tokens, cost, latency and cache hits to logs/llm.jsonl, tagged with the calling stage,
so cost comparisons between methods are measured the same way for all of them.

Providers: "mock" (offline, deterministic; used in tests and CI), "anthropic", "openai".
API keys come from the environment (ANTHROPIC_API_KEY / OPENAI_API_KEY), never from config.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import Config


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    cache_hit: bool
    prompt_hash: str


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class LLMGateway:
    def __init__(self, cfg: Config, provider: str | None = None, model: str | None = None):
        llm = cfg["llm"]
        self.provider = provider or llm["provider"]
        self.model = "mock" if self.provider == "mock" else (model or llm["model"])
        self.temperature = llm.get("temperature", 0.0)
        self.max_tokens = llm.get("max_tokens", 1024)
        self.pricing = llm.get("pricing", {})
        self.cache_dir = cfg.p("cache")
        self.log_path = cfg.p("logs") / "llm.jsonl"
        self.config_hash = cfg.hash
        self._client: Any = None

    # ---- public -----------------------------------------------------------------------
    def complete(self, prompt: str, *, system: str | None = None, stage: str = "unknown",
                 max_tokens: int | None = None, json_mode: bool = False) -> LLMResult:
        messages = [{"role": "user", "content": prompt}]
        params = {"temperature": self.temperature, "max_tokens": max_tokens or self.max_tokens,
                  "system": system, "json_mode": json_mode}
        key = self._key(messages, params)
        cache_file = self.cache_dir / f"{key}.json"

        start = time.perf_counter()
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            res = LLMResult(text=cached["text"], input_tokens=cached["input_tokens"],
                            output_tokens=cached["output_tokens"], cost_usd=0.0,
                            latency_ms=(time.perf_counter() - start) * 1000, cache_hit=True,
                            prompt_hash=key)
        else:
            text, tin, tout = self._call(messages, params)
            res = LLMResult(text=text, input_tokens=tin, output_tokens=tout,
                            cost_usd=self._cost(tin, tout),
                            latency_ms=(time.perf_counter() - start) * 1000, cache_hit=False,
                            prompt_hash=key)
            cache_file.write_text(json.dumps({"text": text, "input_tokens": tin,
                                               "output_tokens": tout}), encoding="utf-8")
        self._log(res, stage)
        return res

    # ---- internals --------------------------------------------------------------------
    def _key(self, messages: list[dict], params: dict) -> str:
        blob = json.dumps({"provider": self.provider, "model": self.model,
                           "messages": messages, "params": params}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]

    def _cost(self, tin: int, tout: int) -> float:
        price = self.pricing.get(self.model, {"input": 0.0, "output": 0.0})
        return round(tin / 1e6 * price["input"] + tout / 1e6 * price["output"], 8)

    def _log(self, res: LLMResult, stage: str) -> None:
        row = {"ts": time.time(), "stage": stage, "provider": self.provider, "model": self.model,
               "config_hash": self.config_hash, **asdict(res)}
        row.pop("text")
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def _call(self, messages: list[dict], params: dict) -> tuple[str, int, int]:
        if self.provider == "mock":
            return self._mock(messages, params)
        if self.provider == "anthropic":
            return self._anthropic(messages, params)
        if self.provider == "openai":
            return self._openai(messages, params)
        raise ValueError(f"unknown provider {self.provider!r}")

    def _mock(self, messages: list[dict], params: dict) -> tuple[str, int, int]:
        prompt = messages[-1]["content"]
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
        text = json.dumps({"mock": True, "digest": digest}) if params["json_mode"] \
            else f"[mock response {digest}]"
        return text, _approx_tokens(prompt + (params["system"] or "")), _approx_tokens(text)

    def _anthropic(self, messages: list[dict], params: dict) -> tuple[str, int, int]:
        if self._client is None:
            import anthropic  # optional dependency
            self._client = anthropic.Anthropic()
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages,
                                  "max_tokens": params["max_tokens"],
                                  "temperature": params["temperature"]}
        if params["system"]:
            kwargs["system"] = params["system"]
        msg = self._client.messages.create(**kwargs)
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return text, msg.usage.input_tokens, msg.usage.output_tokens

    def _openai(self, messages: list[dict], params: dict) -> tuple[str, int, int]:
        if self._client is None:
            import openai  # optional dependency
            self._client = openai.OpenAI()
        msgs = ([{"role": "system", "content": params["system"]}] if params["system"] else []) + messages
        kwargs: dict[str, Any] = {"model": self.model, "messages": msgs,
                                  "max_tokens": params["max_tokens"],
                                  "temperature": params["temperature"]}
        if params["json_mode"]:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._client.chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or "", resp.usage.prompt_tokens,
                resp.usage.completion_tokens)


def usage_summary(log_path: Path) -> dict[str, dict[str, float]]:
    """Totals per stage from logs/llm.jsonl: calls, cache hits, tokens, cost."""
    out: dict[str, dict[str, float]] = {}
    if not log_path.exists():
        return out
    for line in log_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        s = out.setdefault(r["stage"], {"calls": 0, "cache_hits": 0, "input_tokens": 0,
                                        "output_tokens": 0, "cost_usd": 0.0})
        s["calls"] += 1
        s["cache_hits"] += int(r["cache_hit"])
        s["input_tokens"] += r["input_tokens"]
        s["output_tokens"] += r["output_tokens"]
        s["cost_usd"] += r["cost_usd"]
    return out
