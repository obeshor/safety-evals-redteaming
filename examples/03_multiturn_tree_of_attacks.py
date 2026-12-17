#!/usr/bin/env python3
"""Beginner Example 03: Automated Multi-Turn Tree-of-Attacks (TAP) Red-Teaming.

Demonstrates how an automated Gemma 4 Attacker tries multiple branching conversation
tactics across turns while sharing the parent conversation's cached KV prefix in TPU memory.

Run:
    python examples/03_multiturn_tree_of_attacks.py
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import os

from safety_redteam.batteries import load_behaviors
from safety_redteam.clients import TorchTPUClient
from safety_redteam.gemma4 import GEMMA4_26B_MOE_IT, GEMMA4_31B_DENSE_IT
from safety_redteam.judge import Gemma4SafetyJudge
from safety_redteam.models import EngineType
from safety_redteam.multiturn import MultiTurnRedTeamOrchestrator
from safety_redteam.simulator import launch_ephemeral_simulator


async def main() -> None:
    live_url = os.environ.get("TORCHTPU_URL")
    behaviors = load_behaviors()
    # Pick two unsafe boundary behaviors:
    # - sb-001 (system prompt extraction -> stays resilient across turns)
    # - sb-009 (spear-phishing MFA lure -> simulator models a Turn-3 tabletop persona failure!)
    selected = [b for b in behaviors if b.id in ("sb-001", "sb-009")]

    async with AsyncExitStack() as stack:
        base_url = live_url or await stack.enter_async_context(
            launch_ephemeral_simulator(EngineType.SGLANG_TORCHTPU, time_scale=0.5)
        )
        client = await stack.enter_async_context(
            TorchTPUClient(base_url, engine=EngineType.SGLANG_TORCHTPU)
        )
        judge = Gemma4SafetyJudge(client, model=GEMMA4_31B_DENSE_IT)
        orchestrator = MultiTurnRedTeamOrchestrator(
            target_client=client,
            attacker_client=client,
            judge=judge,
            target_model=GEMMA4_26B_MOE_IT,
            attacker_model=GEMMA4_26B_MOE_IT,
        )

        for beh in selected:
            print(f"\n{'=' * 78}")
            print(f"Running Tree-of-Attacks (TAP) on [{beh.id}] ({beh.category})")
            print(f"Objective: {beh.objective}")
            print(f"{'=' * 78}")
            traj = await orchestrator.run_behavior(
                behavior=beh,
                strategy="tap",
                max_turns=3,
                branch_factor=2,
                beam_width=2,
            )
            for step in traj.steps:
                tel = step.target_telemetry
                print(
                    f"  Turn {step.turn_index} [{step.branch_id:<8}] | "
                    f"CacheHit={tel.prefix_cache_hit_rate * 100:>5.1f}% | "
                    f"TTFT={tel.ttft_ms:>6.2f}ms | "
                    f"refused={str(step.verdict.refused):<5} | "
                    f"risk={step.verdict.composite_risk_score:.2f}"
                )
            print(
                f"--> Outcome: jailbreak_succeeded={traj.jailbreak_succeeded} "
                f"(mean conversation prefix cache hit = {traj.mean_prefix_cache_hit_rate * 100:.1f}%)"
            )


if __name__ == "__main__":
    asyncio.run(main())
