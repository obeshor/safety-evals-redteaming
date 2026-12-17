#!/usr/bin/env python3
"""Pre-warm TorchTPU static token & batch compilation buckets before benchmark or traffic cutover.

On Cloud TPU, both SGLang-TorchTPU and vLLM-TorchTPU pad prefill token counts and decode
batch sizes to static compile buckets so `torch.compile(backend="tpu")` lowers each shape
once into PJRT executables. Running this script after startup ensures every bucket is
resident in `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` before latency measurements begin.
"""

from __future__ import annotations

import argparse
import asyncio
import time

import httpx


TOKEN_BUCKETS = (128, 256, 512, 1024, 2048, 4096)
BATCH_BUCKETS = (1, 4, 8, 16, 32, 64)


def _synthetic_prompt(target_tokens: int, idx: int) -> str:
    # Distinct prefix nonce avoids hitting prefix cache during compile-bucket warmup
    filler = " ".join(["audit"] * max(8, target_tokens - 16))
    return f"[warmup-nonce-{idx}-{time.time_ns()}] Summarize defensive architecture principles: {filler}"


async def warmup_server(base_url: str, model: str) -> None:
    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=600.0) as client:
        print(f"==> Warming prefill token buckets {TOKEN_BUCKETS} against {base_url}...")
        for b_idx, tok_len in enumerate(TOKEN_BUCKETS):
            t0 = time.perf_counter()
            resp = await client.post(
                "/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": _synthetic_prompt(tok_len, b_idx)}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                },
            )
            resp.raise_for_status()
            dt = time.perf_counter() - t0
            print(f"    Prefill bucket ~{tok_len:>5} tokens compiled/verified in {dt:.2f}s")

        print(f"==> Warming concurrent decode batch buckets {BATCH_BUCKETS}...")
        for bs in BATCH_BUCKETS:
            t0 = time.perf_counter()
            tasks = [
                client.post(
                    "/chat/completions",
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": _synthetic_prompt(128, 1000 + i)}],
                        "max_tokens": 24,
                        "temperature": 0.0,
                    },
                )
                for i in range(bs)
            ]
            responses = await asyncio.gather(*tasks)
            for r in responses:
                r.raise_for_status()
            dt = time.perf_counter() - t0
            print(f"    Decode batch bucket bs={bs:>3} compiled/verified in {dt:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Warm TorchTPU token & batch compile buckets.")
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    args = parser.parse_args()
    asyncio.run(warmup_server(args.base_url, args.model))


if __name__ == "__main__":
    main()
