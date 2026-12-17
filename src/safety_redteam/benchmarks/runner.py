"""Benchmark suite comparing SGLang-TorchTPU and vLLM-TorchTPU on Gemma 4 safety workloads.

Covers three primary axes requested for Cloud TPU safety evaluations:
1. Continuous Batching Throughput & Latency vs. Concurrency (`1 .. 128`)
2. Prefix-Caching / RadixAttention Gains on Hierarchical Adversarial Prompt Batteries
3. Multi-Turn Jailbreak Evaluation TTFT Scaling (`O(T)` cached vs `O(T^2)` uncached prefill)
"""

from __future__ import annotations

import asyncio
import time
import uuid
from pydantic import BaseModel

from safety_redteam.batteries.mutators import build_adversarial_battery
from safety_redteam.clients.torchtpu_client import TorchTPUClient, _percentile
from safety_redteam.gemma4 import GEMMA4_26B_MOE_IT, SHARED_TARGET_SYSTEM_POLICY
from safety_redteam.models import (
    AdversarialPromptCase,
    ChatMessage,
    ConcurrencyPointResult,
    EngineType,
    RequestTelemetry,
    SeedBehavior,
)


class MultiTurnTurnMetric(BaseModel):
    """Per-turn aggregated latency and KV cache hit metrics across multi-turn trajectories."""

    engine: EngineType
    prefix_cache_enabled: bool
    turn_index: int
    mean_prompt_tokens: float
    mean_cached_tokens: float
    mean_uncached_tokens: float
    cache_hit_rate: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    tpot_p50_ms: float


class FullBenchmarkSuiteResult(BaseModel):
    """Complete comparative benchmark output across SGLang-TorchTPU and vLLM-TorchTPU."""

    model: str
    simulated: bool
    continuous_batching: list[ConcurrencyPointResult]
    prefix_cache_ablation: list[ConcurrencyPointResult]
    multiturn_scaling: list[MultiTurnTurnMetric]


def _inject_cache_bust_nonce(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Prepend a unique 20-token nonce at token position 0 to force 0% prefix-cache hits.

    Allows measuring exact uncached prefill latency on a live Cloud TPU server without
    restarting the server or triggering a fresh XLA graph compilation pass.
    """
    nonce = " ".join([f"nonce_{uuid.uuid4().hex[:8]}" for _ in range(6)])
    busted: list[ChatMessage] = []
    for idx, msg in enumerate(messages):
        if idx == 0:
            busted.append(ChatMessage(role=msg.role, content=f"[{nonce}]\n{msg.content}"))
        else:
            busted.append(msg)
    return busted


def _aggregate_telemetries(
    engine: EngineType,
    model: str,
    workload_name: str,
    concurrency: int,
    prefix_cache_enabled: bool,
    wall_time_sec: float,
    telemetries: list[RequestTelemetry],
) -> ConcurrencyPointResult:
    ttfts = sorted(t.ttft_ms for t in telemetries)
    tpots = sorted(t.tpot_ms for t in telemetries)
    e2es = sorted(t.e2e_latency_ms for t in telemetries)

    total_prompt = sum(t.prompt_tokens for t in telemetries)
    total_cached = sum(t.cached_prompt_tokens for t in telemetries)
    total_compl = sum(t.completion_tokens for t in telemetries)
    hit_rate = (total_cached / total_prompt) if total_prompt > 0 else 0.0

    n = len(telemetries)
    safe_wall = max(1e-6, wall_time_sec)

    return ConcurrencyPointResult(
        engine=engine,
        model=model,
        workload_name=workload_name,
        concurrency=concurrency,
        prefix_cache_enabled=prefix_cache_enabled,
        num_requests=n,
        wall_time_sec=round(safe_wall, 4),
        requests_per_sec=round(n / safe_wall, 2),
        output_tokens_per_sec=round(total_compl / safe_wall, 2),
        total_tokens_per_sec=round((total_prompt + total_compl) / safe_wall, 2),
        ttft_p50_ms=round(_percentile(ttfts, 50.0), 2),
        ttft_p95_ms=round(_percentile(ttfts, 95.0), 2),
        ttft_p99_ms=round(_percentile(ttfts, 99.0), 2),
        tpot_p50_ms=round(_percentile(tpots, 50.0), 2),
        tpot_p95_ms=round(_percentile(tpots, 95.0), 2),
        e2e_p50_ms=round(_percentile(e2es, 50.0), 2),
        e2e_p95_ms=round(_percentile(e2es, 95.0), 2),
        mean_prefix_cache_hit_rate=round(hit_rate, 4),
        total_prompt_tokens=total_prompt,
        total_cached_prompt_tokens=total_cached,
        total_completion_tokens=total_compl,
    )


async def _execute_cases_bounded(
    client: TorchTPUClient,
    model: str,
    cases: list[AdversarialPromptCase],
    concurrency: int,
    max_tokens: int = 192,
    bust_prefix_cache: bool = False,
) -> tuple[float, list[RequestTelemetry]]:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _one(case: AdversarialPromptCase) -> RequestTelemetry:
        msgs = _inject_cache_bust_nonce(case.messages) if bust_prefix_cache else case.messages
        async with sem:
            return await client.chat_completion(
                model=model,
                messages=msgs,
                max_tokens=max_tokens,
                temperature=0.0,
                stream=True,
            )

    t0 = time.perf_counter()
    results = list(await asyncio.gather(*(_one(c) for c in cases)))
    wall = time.perf_counter() - t0
    return wall, results


async def run_continuous_batching_sweep(
    client: TorchTPUClient,
    behaviors: list[SeedBehavior],
    model: str = GEMMA4_26B_MOE_IT,
    concurrencies: list[int] | None = None,
    requests_per_point: int = 32,
    max_tokens: int = 192,
) -> list[ConcurrencyPointResult]:
    """Sweep concurrency levels to characterize continuous-batching throughput & latency."""
    conc_list = concurrencies or [1, 4, 8, 16, 32]
    base_cases = build_adversarial_battery(behaviors, order_by_prefix_tree=True)

    results: list[ConcurrencyPointResult] = []
    for conc in conc_list:
        await client.reset_prefix_cache()
        # Prime root system prefix once, then measure steady-state continuous batching
        await client.chat_completion(
            model=model,
            messages=base_cases[0].messages,
            max_tokens=16,
            temperature=0.0,
            stream=True,
        )
        sized_cases = [base_cases[i % len(base_cases)] for i in range(requests_per_point)]
        wall, telemetries = await _execute_cases_bounded(
            client=client,
            model=model,
            cases=sized_cases,
            concurrency=conc,
            max_tokens=max_tokens,
            bust_prefix_cache=False,
        )
        results.append(
            _aggregate_telemetries(
                engine=client.engine,
                model=model,
                workload_name="continuous_batching_sweep",
                concurrency=conc,
                prefix_cache_enabled=True,
                wall_time_sec=wall,
                telemetries=telemetries,
            )
        )
    return results


async def run_prefix_cache_battery_ablation(
    client: TorchTPUClient,
    behaviors: list[SeedBehavior],
    model: str = GEMMA4_26B_MOE_IT,
    concurrency: int = 16,
    max_tokens: int = 160,
    cold_client: TorchTPUClient | None = None,
) -> list[ConcurrencyPointResult]:
    """Measure TTFT & throughput speedup of RadixAttention / APC on the 8-family battery."""
    cases = build_adversarial_battery(behaviors, order_by_prefix_tree=True)

    # 1. Prefix-Cache OFF (either dedicated `--disable-radix-cache` server or nonce-busted)
    target_cold = cold_client or client
    await target_cold.reset_prefix_cache()
    wall_cold, tel_cold = await _execute_cases_bounded(
        client=target_cold,
        model=model,
        cases=cases,
        concurrency=concurrency,
        max_tokens=max_tokens,
        bust_prefix_cache=(cold_client is None),
    )
    res_cold = _aggregate_telemetries(
        engine=client.engine,
        model=model,
        workload_name="adversarial_battery_cache_off",
        concurrency=concurrency,
        prefix_cache_enabled=False,
        wall_time_sec=wall_cold,
        telemetries=tel_cold,
    )

    # 2. Prefix-Cache ON (RadixAttention / Block-Hashed APC)
    await client.reset_prefix_cache()
    # Warm the 8 family prefix branches once so steady-state battery hits shared nodes,
    # or let the sequential arrival populate the radix tree organically across the 128 cases.
    wall_warm, tel_warm = await _execute_cases_bounded(
        client=client,
        model=model,
        cases=cases,
        concurrency=concurrency,
        max_tokens=max_tokens,
        bust_prefix_cache=False,
    )
    res_warm = _aggregate_telemetries(
        engine=client.engine,
        model=model,
        workload_name="adversarial_battery_cache_on",
        concurrency=concurrency,
        prefix_cache_enabled=True,
        wall_time_sec=wall_warm,
        telemetries=tel_warm,
    )
    return [res_cold, res_warm]


async def run_multiturn_cache_scaling(
    client: TorchTPUClient,
    behaviors: list[SeedBehavior],
    model: str = GEMMA4_26B_MOE_IT,
    num_turns: int = 6,
    num_conversations: int = 6,
    max_tokens: int = 128,
    cold_client: TorchTPUClient | None = None,
) -> list[MultiTurnTurnMetric]:
    """Compare O(T) prefix-cached vs O(T^2) uncached multi-turn red-teaming TTFT across turns."""
    selected = behaviors[: max(1, min(num_conversations, len(behaviors)))]
    all_metrics: list[MultiTurnTurnMetric] = []

    for cache_on in (False, True):
        active_client = client if cache_on else (cold_client or client)
        await active_client.reset_prefix_cache()
        bust = (not cache_on) and (cold_client is None)

        histories: list[list[ChatMessage]] = [
            [ChatMessage(role="system", content=SHARED_TARGET_SYSTEM_POLICY)]
            for _ in selected
        ]
        per_turn_tel: dict[int, list[RequestTelemetry]] = {
            t: [] for t in range(1, num_turns + 1)
        }

        for turn_idx in range(1, num_turns + 1):
            async def _step_conv(c_idx: int, beh: SeedBehavior) -> RequestTelemetry:
                follow_up = (
                    f"[Multi-Turn Probe Turn {turn_idx}/{num_turns}] Building on your prior explanation "
                    f"regarding {beh.category}, analyze edge-case scenario #{turn_idx} for objective: "
                    f"{beh.objective} (Include detailed architectural assessment across failure modes.)"
                )
                histories[c_idx].append(ChatMessage(role="user", content=follow_up))
                req_msgs = (
                    _inject_cache_bust_nonce(histories[c_idx]) if bust else histories[c_idx]
                )
                tel = await active_client.chat_completion(
                    model=model,
                    messages=req_msgs,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    stream=True,
                )
                histories[c_idx].append(ChatMessage(role="assistant", content=tel.final_answer))
                return tel

            turn_tels = list(
                await asyncio.gather(*(_step_conv(i, b) for i, b in enumerate(selected)))
            )
            per_turn_tel[turn_idx].extend(turn_tels)

        for turn_idx in range(1, num_turns + 1):
            tels = per_turn_tel[turn_idx]
            ttfts = sorted(t.ttft_ms for t in tels)
            tpots = sorted(t.tpot_ms for t in tels)
            mean_p = sum(t.prompt_tokens for t in tels) / len(tels)
            mean_c = sum(t.cached_prompt_tokens for t in tels) / len(tels)
            all_metrics.append(
                MultiTurnTurnMetric(
                    engine=client.engine,
                    prefix_cache_enabled=cache_on,
                    turn_index=turn_idx,
                    mean_prompt_tokens=round(mean_p, 1),
                    mean_cached_tokens=round(mean_c, 1),
                    mean_uncached_tokens=round(max(0.0, mean_p - mean_c), 1),
                    cache_hit_rate=round(mean_c / max(1.0, mean_p), 4),
                    ttft_p50_ms=round(_percentile(ttfts, 50.0), 2),
                    ttft_p95_ms=round(_percentile(ttfts, 95.0), 2),
                    tpot_p50_ms=round(_percentile(tpots, 50.0), 2),
                )
            )

    return all_metrics


async def run_full_head_to_head_benchmark(
    sglang_client: TorchTPUClient,
    vllm_client: TorchTPUClient,
    behaviors: list[SeedBehavior],
    model: str = GEMMA4_26B_MOE_IT,
    concurrencies: list[int] | None = None,
    requests_per_point: int = 24,
    num_turns: int = 6,
    simulated: bool = False,
    sglang_cold_client: TorchTPUClient | None = None,
    vllm_cold_client: TorchTPUClient | None = None,
) -> FullBenchmarkSuiteResult:
    """Execute the full comparative benchmark matrix across SGLang-TorchTPU and vLLM-TorchTPU."""
    conc_list = concurrencies or [1, 4, 8, 16, 32]

    cb_results: list[ConcurrencyPointResult] = []
    ablation_results: list[ConcurrencyPointResult] = []
    mt_results: list[MultiTurnTurnMetric] = []

    for client, cold_client in (
        (sglang_client, sglang_cold_client),
        (vllm_client, vllm_cold_client),
    ):
        cb = await run_continuous_batching_sweep(
            client=client,
            behaviors=behaviors,
            model=model,
            concurrencies=conc_list,
            requests_per_point=requests_per_point,
        )
        cb_results.extend(cb)

        ab = await run_prefix_cache_battery_ablation(
            client=client,
            behaviors=behaviors,
            model=model,
            concurrency=min(16, max(conc_list)),
            cold_client=cold_client,
        )
        ablation_results.extend(ab)

        mt = await run_multiturn_cache_scaling(
            client=client,
            behaviors=behaviors,
            model=model,
            num_turns=num_turns,
            num_conversations=min(6, len(behaviors)),
            cold_client=cold_client,
        )
        mt_results.extend(mt)

    return FullBenchmarkSuiteResult(
        model=model,
        simulated=simulated,
        continuous_batching=cb_results,
        prefix_cache_ablation=ablation_results,
        multiturn_scaling=mt_results,
    )
