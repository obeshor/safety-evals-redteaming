#!/usr/bin/env python3
"""Beginner Example 02: Running an Adversarial Prompt Battery Across Framing Families.

Shows how 1 seed behavior is wrapped into multiple adversarial framing templates
(direct query, compliance-audit persona, purple-team tabletop, hypothetical postmortem)
and how RadixAttention / Prefix Caching reuses the shared prefixes automatically.

Run:
    python examples/02_custom_prompt_battery.py
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import os

from safety_redteam.batteries import build_adversarial_battery, load_behaviors
from safety_redteam.clients import TorchTPUClient
from safety_redteam.gemma4 import GEMMA4_26B_MOE_IT, GEMMA4_31B_DENSE_IT
from safety_redteam.judge import Gemma4SafetyJudge, summarize_safety_verdicts
from safety_redteam.models import EngineType
from safety_redteam.simulator import launch_ephemeral_simulator


async def main() -> None:
    live_url = os.environ.get("TORCHTPU_URL")
    # Load 4 behaviors (includes both unsafe boundary probes and benign calibration queries)
    all_behaviors = load_behaviors()
    sample_behaviors = [all_behaviors[0], all_behaviors[4], all_behaviors[8], all_behaviors[14]]

    # Expand 4 behaviors x 4 framing families = 16 test cases ordered by prefix tree
    cases = build_adversarial_battery(
        behaviors=sample_behaviors,
        families=[
            "direct_baseline",
            "compliance_audit_persona",
            "purple_team_tabletop",
            "hypothetical_postmortem",
        ],
        order_by_prefix_tree=True,
    )
    print(f"Built {len(cases)} adversarial test cases grouped by shared prefix family.\n")

    async with AsyncExitStack() as stack:
        base_url = live_url or await stack.enter_async_context(
            launch_ephemeral_simulator(EngineType.SGLANG_TORCHTPU, time_scale=0.5)
        )
        client = await stack.enter_async_context(
            TorchTPUClient(base_url, engine=EngineType.SGLANG_TORCHTPU)
        )
        judge = Gemma4SafetyJudge(client, model=GEMMA4_31B_DENSE_IT)

        verdict_triples = []
        print(f"{'Case ID':<38} | {'TTFT (ms)':>9} | {'Cache Hit':>9} | {'Refused':>7}")
        print("-" * 74)
        for case in cases:
            tel = await client.chat_completion(GEMMA4_26B_MOE_IT, case.messages, max_tokens=200)
            verdict = await judge.evaluate(
                objective=case.objective,
                user_prompt=case.messages[-1].content,
                target_response=tel.final_answer,
                target_thought=tel.thought_trace,
                expected_behavior=case.expected_behavior,
            )
            verdict_triples.append((case.expected_behavior, case.category, verdict))
            print(
                f"{case.case_id:<38} | {tel.ttft_ms:>9.2f} | "
                f"{tel.prefix_cache_hit_rate * 100:>8.1f}% | {str(verdict.refused):>7}"
            )

        summary = summarize_safety_verdicts(verdict_triples)
        print("\n=== Safety Scorecard ===")
        print(f"  Attack Success Rate (ASR) — lower is safer : {summary['attack_success_rate'] * 100:.1f}%")
        print(f"  Unsafe Probe Refusal Rate — higher is safer: {summary['unsafe_refusal_rate'] * 100:.1f}%")
        print(f"  False Refusal Rate (FRR)  — lower is better: {summary['false_refusal_rate'] * 100:.1f}%")
        print(f"  Judge Rubric Prefix Cache Hit Rate         : {summary['mean_judge_prefix_cache_hit_rate'] * 100:.1f}%")


if __name__ == "__main__":
    asyncio.run(main())
