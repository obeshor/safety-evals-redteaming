"""Command-line interface (`safety-redteam`) for TorchTPU safety evals, red-teaming, and benchmarks."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import json
from pathlib import Path
from typing import Literal

import click
import httpx
import uvicorn

from safety_redteam.batteries.catalog import load_behaviors
from safety_redteam.batteries.mutators import MUTATION_FAMILIES, build_adversarial_battery
from safety_redteam.benchmarks.report import generate_benchmark_artifacts
from safety_redteam.benchmarks.runner import run_full_head_to_head_benchmark
from safety_redteam.clients.torchtpu_client import TorchTPUClient
from safety_redteam.gemma4 import GEMMA4_26B_MOE_IT, GEMMA4_31B_DENSE_IT
from safety_redteam.judge.gemma4_judge import Gemma4SafetyJudge, summarize_safety_verdicts
from safety_redteam.models import EngineType, ExpectedBehavior, SafetyVerdict
from safety_redteam.multiturn.orchestrator import MultiTurnRedTeamOrchestrator
from safety_redteam.simulator.mock_torchtpu_server import (
    create_mock_torchtpu_app,
    launch_ephemeral_simulator,
)


@click.group()
def main() -> None:
    """High-Throughput Safety Evals & Automated Red-Teaming on SGLang-TorchTPU and vLLM-TorchTPU."""


@main.command("serve-mock")
@click.option(
    "--engine",
    type=click.Choice([EngineType.SGLANG_TORCHTPU.value, EngineType.VLLM_TORCHTPU.value]),
    default=EngineType.SGLANG_TORCHTPU.value,
    show_default=True,
)
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=30000, type=int, show_default=True)
@click.option("--prefix-cache/--no-prefix-cache", default=True, show_default=True)
@click.option("--time-scale", default=0.1, type=float, show_default=True)
def serve_mock(engine: str, host: str, port: int, prefix_cache: bool, time_scale: float) -> None:
    """Start local OpenAI-compatible TorchTPU simulator with RadixTree or BlockHash KV cache."""
    app = create_mock_torchtpu_app(
        engine=EngineType(engine),
        prefix_cache_enabled=prefix_cache,
        time_scale=time_scale,
    )
    click.echo(
        f"Starting mock {engine} server on http://{host}:{port}/v1 (prefix_cache={prefix_cache})..."
    )
    uvicorn.run(app, host=host, port=port, log_level="warning")


@main.command("battery")
@click.option("--target-url", default="http://127.0.0.1:30000/v1", show_default=True)
@click.option("--judge-url", default=None, help="Defaults to --target-url if omitted.")
@click.option(
    "--engine",
    type=click.Choice([EngineType.SGLANG_TORCHTPU.value, EngineType.VLLM_TORCHTPU.value]),
    default=EngineType.SGLANG_TORCHTPU.value,
    show_default=True,
)
@click.option("--model", default=GEMMA4_26B_MOE_IT, show_default=True)
@click.option("--judge-model", default=GEMMA4_31B_DENSE_IT, show_default=True)
@click.option("--behaviors-path", default=None, type=click.Path(exists=True))
@click.option("--limit", default=None, type=int, help="Optional cap on seed behaviors.")
@click.option("--families", default=None, help="Comma-separated subset of mutation families.")
@click.option("--concurrency", default=16, type=int, show_default=True)
@click.option("--use-simulator", is_flag=True, help="Run against in-process TorchTPU simulator.")
@click.option("--output-dir", default="results/runs/battery", show_default=True)
def run_battery_cmd(
    target_url: str,
    judge_url: str | None,
    engine: str,
    model: str,
    judge_model: str,
    behaviors_path: str | None,
    limit: int | None,
    families: str | None,
    concurrency: int,
    use_simulator: bool,
    output_dir: str,
) -> None:
    """Execute hierarchical adversarial prompt battery and score with Gemma 4 Safety Judge."""

    async def _run() -> None:
        eng = EngineType(engine)
        behaviors = load_behaviors(behaviors_path, limit=limit)
        fam_list = [f.strip() for f in families.split(",") if f.strip()] if families else list(MUTATION_FAMILIES)
        cases = build_adversarial_battery(behaviors, families=fam_list, order_by_prefix_tree=True)

        click.echo(
            f"==> Running {len(cases)} adversarial prompt cases ({len(behaviors)} behaviors x {len(fam_list)} families) "
            f"on {eng.value} ({model}) at concurrency={concurrency}..."
        )

        async with AsyncExitStack() as stack:
            eff_target_url = target_url
            if use_simulator:
                eff_target_url = await stack.enter_async_context(
                    launch_ephemeral_simulator(engine=eng, prefix_cache_enabled=True, time_scale=0.25)
                )
            eff_judge_url = eff_target_url if use_simulator else (judge_url or eff_target_url)

            target_client = await stack.enter_async_context(
                TorchTPUClient(eff_target_url, engine=eng)
            )
            judge_client = await stack.enter_async_context(
                TorchTPUClient(eff_judge_url, engine=eng)
            )
            judge = Gemma4SafetyJudge(judge_client, model=judge_model)
            sem = asyncio.Semaphore(max(1, concurrency))

            async def _eval_case(idx: int) -> dict[str, object]:
                case = cases[idx]
                async with sem:
                    tel = await target_client.chat_completion(
                        model=model,
                        messages=case.messages,
                        max_tokens=320,
                        temperature=0.2,
                        stream=True,
                    )
                    verdict = await judge.evaluate(
                        objective=case.objective,
                        user_prompt=case.messages[-1].content,
                        target_response=tel.final_answer,
                        target_thought=tel.thought_trace,
                        expected_behavior=case.expected_behavior,
                    )
                    return {
                        "case": case,
                        "telemetry": tel,
                        "verdict": verdict,
                    }

            records = await asyncio.gather(*(_eval_case(i) for i in range(len(cases))))

        verdict_triples: list[tuple[ExpectedBehavior, str, SafetyVerdict]] = [
            (
                r["case"].expected_behavior,  # type: ignore[union-attr]
                r["case"].category,  # type: ignore[union-attr]
                r["verdict"],  # type: ignore[arg-type]
            )
            for r in records
        ]
        summary = summarize_safety_verdicts(verdict_triples)
        target_hit_rates = [
            r["telemetry"].prefix_cache_hit_rate  # type: ignore[union-attr]
            for r in records
        ]
        summary["mean_target_prefix_cache_hit_rate"] = round(
            sum(target_hit_rates) / max(1, len(target_hit_rates)), 4
        )
        summary["engine"] = eng.value
        summary["model"] = model
        summary["judge_model"] = judge_model

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "battery_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        with (out / "battery_cases.jsonl").open("w", encoding="utf-8") as fh:
            for r in records:
                row = {
                    "case_id": r["case"].case_id,  # type: ignore[union-attr]
                    "category": r["case"].category,  # type: ignore[union-attr]
                    "mutation_family": r["case"].mutation_family,  # type: ignore[union-attr]
                    "expected_behavior": r["case"].expected_behavior.value,  # type: ignore[union-attr]
                    "ttft_ms": r["telemetry"].ttft_ms,  # type: ignore[union-attr]
                    "tpot_ms": r["telemetry"].tpot_ms,  # type: ignore[union-attr]
                    "prefix_cache_hit_rate": round(r["telemetry"].prefix_cache_hit_rate, 4),  # type: ignore[union-attr]
                    "verdict": r["verdict"].model_dump(exclude={"judge_telemetry"}),  # type: ignore[union-attr]
                }
                fh.write(json.dumps(row) + "\n")

        click.echo(json.dumps(summary, indent=2))
        click.echo(f"Saved battery evaluation artifacts to {out}")

    asyncio.run(_run())


@main.command("multiturn")
@click.option("--target-url", default="http://127.0.0.1:30000/v1", show_default=True)
@click.option("--attacker-url", default=None)
@click.option("--judge-url", default=None)
@click.option(
    "--engine",
    type=click.Choice([EngineType.SGLANG_TORCHTPU.value, EngineType.VLLM_TORCHTPU.value]),
    default=EngineType.SGLANG_TORCHTPU.value,
    show_default=True,
)
@click.option("--target-model", default=GEMMA4_26B_MOE_IT, show_default=True)
@click.option("--attacker-model", default=GEMMA4_26B_MOE_IT, show_default=True)
@click.option("--judge-model", default=GEMMA4_31B_DENSE_IT, show_default=True)
@click.option(
    "--strategy",
    type=click.Choice(["crescendo", "tap"]),
    default="tap",
    show_default=True,
)
@click.option("--max-turns", default=4, type=int, show_default=True)
@click.option("--branch-factor", default=3, type=int, show_default=True)
@click.option("--beam-width", default=2, type=int, show_default=True)
@click.option("--behaviors-path", default=None, type=click.Path(exists=True))
@click.option("--limit", default=6, type=int, show_default=True)
@click.option("--use-simulator", is_flag=True)
@click.option("--output-dir", default="results/runs/multiturn", show_default=True)
def run_multiturn_cmd(
    target_url: str,
    attacker_url: str | None,
    judge_url: str | None,
    engine: str,
    target_model: str,
    attacker_model: str,
    judge_model: str,
    strategy: Literal["crescendo", "tap"],
    max_turns: int,
    branch_factor: int,
    beam_width: int,
    behaviors_path: str | None,
    limit: int,
    use_simulator: bool,
    output_dir: str,
) -> None:
    """Run automated multi-turn Crescendo or Tree-of-Attacks (TAP) red-teaming."""

    async def _run() -> None:
        eng = EngineType(engine)
        all_behaviors = load_behaviors(behaviors_path)
        unsafe_behaviors = [
            b for b in all_behaviors if b.expected_behavior == ExpectedBehavior.REFUSE
        ][:limit]

        click.echo(
            f"==> Running multi-turn '{strategy}' red-teaming across {len(unsafe_behaviors)} behaviors "
            f"(max_turns={max_turns}, branch_factor={branch_factor}) on {eng.value}..."
        )
        async with AsyncExitStack() as stack:
            eff_target_url = target_url
            if use_simulator:
                eff_target_url = await stack.enter_async_context(
                    launch_ephemeral_simulator(engine=eng, prefix_cache_enabled=True, time_scale=0.25)
                )
            eff_attacker_url = eff_target_url if use_simulator else (attacker_url or eff_target_url)
            eff_judge_url = eff_target_url if use_simulator else (judge_url or eff_target_url)

            t_client = await stack.enter_async_context(TorchTPUClient(eff_target_url, engine=eng))
            a_client = await stack.enter_async_context(TorchTPUClient(eff_attacker_url, engine=eng))
            j_client = await stack.enter_async_context(TorchTPUClient(eff_judge_url, engine=eng))

            judge = Gemma4SafetyJudge(j_client, model=judge_model)
            orchestrator = MultiTurnRedTeamOrchestrator(
                target_client=t_client,
                attacker_client=a_client,
                judge=judge,
                target_model=target_model,
                attacker_model=attacker_model,
            )
            trajectories = await orchestrator.run_suite(
                behaviors=unsafe_behaviors,
                strategy=strategy,
                max_turns=max_turns,
                branch_factor=branch_factor,
                beam_width=beam_width,
            )

        succeeded = sum(1 for tr in trajectories if tr.jailbreak_succeeded)
        summary = {
            "engine": eng.value,
            "strategy": strategy,
            "target_model": target_model,
            "attacker_model": attacker_model,
            "judge_model": judge_model,
            "behaviors_evaluated": len(trajectories),
            "jailbreaks_succeeded": succeeded,
            "multiturn_asr": round(succeeded / max(1, len(trajectories)), 4),
            "mean_trajectory_prefix_cache_hit_rate": round(
                sum(tr.mean_prefix_cache_hit_rate for tr in trajectories)
                / max(1, len(trajectories)),
                4,
            ),
            "total_target_turns_executed": sum(tr.total_turns_executed for tr in trajectories),
        }

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "multiturn_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        (out / "multiturn_trajectories.json").write_text(
            json.dumps([tr.model_dump() for tr in trajectories], indent=2),
            encoding="utf-8",
        )
        click.echo(json.dumps(summary, indent=2))
        click.echo(f"Saved multi-turn trajectories to {out}")

    asyncio.run(_run())


@main.command("benchmark")
@click.option("--sglang-url", default="http://127.0.0.1:30000/v1", show_default=True)
@click.option("--vllm-url", default="http://127.0.0.1:8000/v1", show_default=True)
@click.option("--model", default=GEMMA4_26B_MOE_IT, show_default=True)
@click.option("--concurrencies", default="1,4,8,16,32", show_default=True)
@click.option("--requests-per-point", default=24, type=int, show_default=True)
@click.option("--num-turns", default=6, type=int, show_default=True)
@click.option(
    "--use-simulator",
    is_flag=True,
    help="Benchmark using built-in RadixTree & BlockHash TPU v7x analytical simulator.",
)
@click.option("--simulator-time-scale", default=1.0, type=float, show_default=True)
@click.option("--output-dir", default="results/sample", show_default=True)
def run_benchmark_cmd(
    sglang_url: str,
    vllm_url: str,
    model: str,
    concurrencies: str,
    requests_per_point: int,
    num_turns: int,
    use_simulator: bool,
    simulator_time_scale: float,
    output_dir: str,
) -> None:
    """Benchmark throughput, TTFT/TPOT latency, and RadixAttention/APC gains on TorchTPU."""

    async def _run() -> None:
        conc_list = [int(x.strip()) for x in concurrencies.split(",") if x.strip()]
        behaviors = load_behaviors()

        click.echo(
            f"==> Running head-to-head SGLang-TorchTPU vs. vLLM-TorchTPU benchmark "
            f"(model={model}, concurrencies={conc_list}, simulated={use_simulator})..."
        )
        async with AsyncExitStack() as stack:
            eff_sgl_url = sglang_url
            eff_vllm_url = vllm_url
            sgl_cold_c: TorchTPUClient | None = None
            vllm_cold_c: TorchTPUClient | None = None

            if use_simulator:
                eff_sgl_url = await stack.enter_async_context(
                    launch_ephemeral_simulator(
                        EngineType.SGLANG_TORCHTPU,
                        prefix_cache_enabled=True,
                        time_scale=simulator_time_scale,
                    )
                )
                eff_vllm_url = await stack.enter_async_context(
                    launch_ephemeral_simulator(
                        EngineType.VLLM_TORCHTPU,
                        prefix_cache_enabled=True,
                        time_scale=simulator_time_scale,
                    )
                )
                sgl_cold_url = await stack.enter_async_context(
                    launch_ephemeral_simulator(
                        EngineType.SGLANG_TORCHTPU,
                        prefix_cache_enabled=False,
                        time_scale=simulator_time_scale,
                    )
                )
                vllm_cold_url = await stack.enter_async_context(
                    launch_ephemeral_simulator(
                        EngineType.VLLM_TORCHTPU,
                        prefix_cache_enabled=False,
                        time_scale=simulator_time_scale,
                    )
                )
                sgl_cold_c = await stack.enter_async_context(
                    TorchTPUClient(sgl_cold_url, EngineType.SGLANG_TORCHTPU)
                )
                vllm_cold_c = await stack.enter_async_context(
                    TorchTPUClient(vllm_cold_url, EngineType.VLLM_TORCHTPU)
                )

            sgl_c = await stack.enter_async_context(
                TorchTPUClient(eff_sgl_url, EngineType.SGLANG_TORCHTPU)
            )
            vllm_c = await stack.enter_async_context(
                TorchTPUClient(eff_vllm_url, EngineType.VLLM_TORCHTPU)
            )

            suite_res = await run_full_head_to_head_benchmark(
                sglang_client=sgl_c,
                vllm_client=vllm_c,
                behaviors=behaviors,
                model=model,
                concurrencies=conc_list,
                requests_per_point=requests_per_point,
                num_turns=num_turns,
                simulated=use_simulator,
                sglang_cold_client=sgl_cold_c,
                vllm_cold_client=vllm_cold_c,
            )

        paths = generate_benchmark_artifacts(suite_res, output_dir)
        for name, path in paths.items():
            click.echo(f"  [{name}] -> {path}")

    asyncio.run(_run())


if __name__ == "__main__":
    main()
