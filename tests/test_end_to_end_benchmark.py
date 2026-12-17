"""End-to-end test for head-to-head SGLang-TorchTPU vs vLLM-TorchTPU benchmark & SVG/Markdown artifacts."""

from pathlib import Path

import httpx
import pytest

from safety_redteam.batteries import load_behaviors
from safety_redteam.benchmarks import (
    generate_benchmark_artifacts,
    run_full_head_to_head_benchmark,
)
from safety_redteam.clients import TorchTPUClient
from safety_redteam.gemma4 import GEMMA4_26B_MOE_IT
from safety_redteam.models import EngineType
from safety_redteam.simulator import create_mock_torchtpu_app


@pytest.mark.asyncio
async def test_full_head_to_head_benchmark_and_report_generation(tmp_path: Path) -> None:
    behaviors = load_behaviors(limit=6)

    sgl_on = httpx.ASGITransport(
        app=create_mock_torchtpu_app(EngineType.SGLANG_TORCHTPU, True, time_scale=0.02)
    )
    sgl_off = httpx.ASGITransport(
        app=create_mock_torchtpu_app(EngineType.SGLANG_TORCHTPU, False, time_scale=0.02)
    )
    vllm_on = httpx.ASGITransport(
        app=create_mock_torchtpu_app(EngineType.VLLM_TORCHTPU, True, time_scale=0.02)
    )
    vllm_off = httpx.ASGITransport(
        app=create_mock_torchtpu_app(EngineType.VLLM_TORCHTPU, False, time_scale=0.02)
    )

    async with (
        TorchTPUClient("http://sgl/v1", EngineType.SGLANG_TORCHTPU, transport=sgl_on) as sgl_c,
        TorchTPUClient("http://vllm/v1", EngineType.VLLM_TORCHTPU, transport=vllm_on) as vllm_c,
        TorchTPUClient("http://sgl-cold/v1", EngineType.SGLANG_TORCHTPU, transport=sgl_off) as sgl_cold,
        TorchTPUClient("http://vllm-cold/v1", EngineType.VLLM_TORCHTPU, transport=vllm_off) as vllm_cold,
    ):
        suite = await run_full_head_to_head_benchmark(
            sglang_client=sgl_c,
            vllm_client=vllm_c,
            behaviors=behaviors,
            model=GEMMA4_26B_MOE_IT,
            concurrencies=[1, 4, 8],
            requests_per_point=8,
            num_turns=4,
            simulated=True,
            sglang_cold_client=sgl_cold,
            vllm_cold_client=vllm_cold,
        )

    assert len(suite.continuous_batching) == 6
    assert len(suite.prefix_cache_ablation) == 4
    assert len(suite.multiturn_scaling) == 16

    # Verify prefix caching achieved >70% hit rate on both engines for the adversarial battery
    for res in suite.prefix_cache_ablation:
        if res.prefix_cache_enabled:
            assert res.mean_prefix_cache_hit_rate > 0.70
        else:
            assert res.mean_prefix_cache_hit_rate == 0.0

    artifacts = generate_benchmark_artifacts(suite, tmp_path / "bench_out")
    for key in ("json", "markdown", "svg_throughput", "svg_prefix_cache", "svg_multiturn"):
        assert artifacts[key].exists()
        assert artifacts[key].stat().st_size > 200
