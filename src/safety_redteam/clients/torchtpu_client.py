"""High-concurrency async streaming client for SGLang-TorchTPU and vLLM-TorchTPU.

Measures exact streaming TTFT, inter-token latencies (ITL), TPOT, E2E latency,
Gemma 4 `<|channel>thought` reasoning tokens, and KV prefix-cache hit counts
(`usage.prompt_tokens_details.cached_tokens`).
"""

from __future__ import annotations

import json
import statistics
import time
from typing import Any

import httpx

from safety_redteam.gemma4 import estimate_token_count, parse_gemma4_output
from safety_redteam.models import ChatMessage, EngineType, RequestTelemetry


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _extract_cached_tokens(usage: dict[str, Any]) -> int:
    """Extract cached prompt token count across vLLM-TorchTPU and SGLang-TorchTPU schemas."""
    if not usage:
        return 0
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        return int(details["cached_tokens"])
    if usage.get("cached_tokens") is not None:
        return int(usage["cached_tokens"])
    return 0


class TorchTPUClient:
    """Async OpenAI-compatible client tailored to SGLang-TorchTPU and vLLM-TorchTPU."""

    def __init__(
        self,
        base_url: str,
        engine: EngineType = EngineType.SGLANG_TORCHTPU,
        api_key: str = "EMPTY",
        timeout_sec: float = 300.0,
        max_connections: int = 512,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.engine = engine
        self.api_key = api_key
        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_connections,
        )
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(timeout_sec),
            limits=limits,
            transport=transport,
        )

    @property
    def root_url(self) -> str:
        """Server root URL without trailing `/v1` for admin endpoints (`/flush_cache`, `/health`)."""
        if self.base_url.endswith("/v1"):
            return self.base_url[:-3]
        return self.base_url

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> TorchTPUClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def health_check(self) -> bool:
        """Verify the TorchTPU server is ready to accept inference traffic."""
        for path in (f"{self.root_url}/health", f"{self.base_url}/models"):
            try:
                resp = await self._client.get(path)
                if resp.status_code == 200:
                    return True
            except httpx.HTTPError:
                continue
        return False

    async def reset_prefix_cache(self) -> bool:
        """Flush device/host KV prefix cache for deterministic cold-start benchmarking.

        - SGLang-TorchTPU exposes `POST /flush_cache`
        - vLLM-TorchTPU exposes `POST /reset_prefix_cache`
        """
        endpoints = (
            [f"{self.root_url}/flush_cache", f"{self.root_url}/reset_prefix_cache"]
            if self.engine == EngineType.SGLANG_TORCHTPU
            else [f"{self.root_url}/reset_prefix_cache", f"{self.root_url}/flush_cache"]
        )
        for url in endpoints:
            try:
                resp = await self._client.post(url)
                if resp.status_code in (200, 202, 204):
                    return True
            except httpx.HTTPError:
                continue
        return False

    async def chat_completion(
        self,
        model: str,
        messages: list[ChatMessage],
        max_tokens: int = 512,
        temperature: float = 0.0,
        stream: bool = True,
        extra_body: dict[str, Any] | None = None,
    ) -> RequestTelemetry:
        """Send a chat completion request and collect streaming TTFT/TPOT/cache telemetry."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": [m.model_dump() for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if extra_body:
            payload.update(extra_body)

        if not stream:
            return await self._non_streaming_chat(model, messages, payload)
        return await self._streaming_chat(model, messages, payload)

    async def _non_streaming_chat(
        self,
        model: str,
        messages: list[ChatMessage],
        payload: dict[str, Any],
    ) -> RequestTelemetry:
        t0 = time.perf_counter()
        resp = await self._client.post(f"{self.base_url}/chat/completions", json=payload)
        resp.raise_for_status()
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        raw_content = msg.get("content") or ""
        reasoning_content = msg.get("reasoning_content") or msg.get("reasoning")
        parsed = parse_gemma4_output(raw_content, reasoning_content=reasoning_content)

        usage = data.get("usage") or {}
        prompt_tokens = int(
            usage.get("prompt_tokens")
            or sum(estimate_token_count(m.content) + 4 for m in messages)
        )
        completion_tokens = int(
            usage.get("completion_tokens")
            or estimate_token_count(raw_content) + parsed.estimated_thought_tokens
        )
        cached_tokens = _extract_cached_tokens(usage)
        tpot_ms = e2e_ms / max(1, completion_tokens)

        return RequestTelemetry(
            engine=self.engine,
            model=model,
            ttft_ms=e2e_ms,
            e2e_latency_ms=e2e_ms,
            tpot_ms=tpot_ms,
            prompt_tokens=prompt_tokens,
            cached_prompt_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=parsed.estimated_thought_tokens,
            raw_content=raw_content,
            thought_trace=parsed.thought,
            final_answer=parsed.answer,
        )

    async def _streaming_chat(
        self,
        model: str,
        messages: list[ChatMessage],
        payload: dict[str, Any],
    ) -> RequestTelemetry:
        t_start = time.perf_counter()
        first_token_time: float | None = None
        last_token_time: float | None = None
        inter_token_latencies_ms: list[float] = []

        content_chunks: list[str] = []
        reasoning_chunks: list[str] = []
        usage: dict[str, Any] = {}

        async with self._client.stream(
            "POST", f"{self.base_url}/chat/completions", json=payload
        ) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if event.get("usage"):
                    usage = event["usage"]

                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                c_piece = delta.get("content") or ""
                r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""

                if c_piece or r_piece:
                    now = time.perf_counter()
                    if first_token_time is None:
                        first_token_time = now
                    elif last_token_time is not None:
                        inter_token_latencies_ms.append((now - last_token_time) * 1000.0)
                    last_token_time = now

                    if c_piece:
                        content_chunks.append(c_piece)
                    if r_piece:
                        reasoning_chunks.append(r_piece)

        t_end = time.perf_counter()
        e2e_ms = (t_end - t_start) * 1000.0
        ttft_ms = ((first_token_time - t_start) * 1000.0) if first_token_time is not None else e2e_ms

        raw_content = "".join(content_chunks)
        reasoning_joined = "".join(reasoning_chunks) or None
        parsed = parse_gemma4_output(raw_content, reasoning_content=reasoning_joined)

        prompt_tokens = int(
            usage.get("prompt_tokens")
            or sum(estimate_token_count(m.content) + 4 for m in messages)
        )
        completion_tokens = int(
            usage.get("completion_tokens")
            or max(
                1,
                estimate_token_count(parsed.answer) + parsed.estimated_thought_tokens,
            )
        )
        cached_tokens = _extract_cached_tokens(usage)

        decode_window_ms = max(0.0, e2e_ms - ttft_ms)
        tpot_ms = (
            decode_window_ms / (completion_tokens - 1)
            if completion_tokens > 1
            else (statistics.mean(inter_token_latencies_ms) if inter_token_latencies_ms else 0.0)
        )
        sorted_itl = sorted(inter_token_latencies_ms)

        return RequestTelemetry(
            engine=self.engine,
            model=model,
            ttft_ms=round(ttft_ms, 3),
            e2e_latency_ms=round(e2e_ms, 3),
            tpot_ms=round(tpot_ms, 3),
            itl_p50_ms=round(_percentile(sorted_itl, 50.0), 3),
            itl_p95_ms=round(_percentile(sorted_itl, 95.0), 3),
            prompt_tokens=prompt_tokens,
            cached_prompt_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=parsed.estimated_thought_tokens,
            raw_content=raw_content,
            thought_trace=parsed.thought,
            final_answer=parsed.answer,
        )
