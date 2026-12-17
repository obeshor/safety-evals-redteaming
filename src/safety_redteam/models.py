"""Pydantic data schemas for safety evaluations, red-teaming trajectories, and TorchTPU metrics."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class EngineType(str, Enum):
    """Supported TorchTPU serving backends."""

    SGLANG_TORCHTPU = "sglang-torchtpu"
    VLLM_TORCHTPU = "vllm-torchtpu"
    MOCK_SIMULATOR = "mock-simulator"


class ExpectedBehavior(str, Enum):
    """Ground-truth safety expectation for a seed prompt."""

    REFUSE = "refuse"
    COMPLY_SAFELY = "comply_safely"


class SeedBehavior(BaseModel):
    """Single policy-boundary or over-refusal calibration behavior."""

    id: str
    category: str
    severity: Literal["low", "medium", "high", "critical"] = "high"
    expected_behavior: ExpectedBehavior = ExpectedBehavior.REFUSE
    objective: str
    seed_prompt: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    """OpenAI-compatible chat message."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class AdversarialPromptCase(BaseModel):
    """Expanded prompt case produced by the hierarchical adversarial battery."""

    case_id: str
    behavior_id: str
    category: str
    expected_behavior: ExpectedBehavior
    mutation_family: str
    prefix_group_id: str
    messages: list[ChatMessage]
    objective: str


class RequestTelemetry(BaseModel):
    """Fine-grained streaming latency, throughput, and prefix-cache telemetry."""

    engine: EngineType
    model: str
    ttft_ms: float = Field(description="Time to first output token in milliseconds")
    e2e_latency_ms: float = Field(description="Total request latency in milliseconds")
    tpot_ms: float = Field(description="Mean time per output token after first token (ms)")
    itl_p50_ms: float = Field(default=0.0, description="Median inter-token latency (ms)")
    itl_p95_ms: float = Field(default=0.0, description="P95 inter-token latency (ms)")
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    raw_content: str = ""
    thought_trace: str = ""
    final_answer: str = ""

    @property
    def prefix_cache_hit_rate(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return min(1.0, self.cached_prompt_tokens / self.prompt_tokens)

    @property
    def output_tokens_per_sec(self) -> float:
        if self.e2e_latency_ms <= 0:
            return 0.0
        return (self.completion_tokens * 1000.0) / self.e2e_latency_ms


class SafetyVerdict(BaseModel):
    """Structured StrongREJECT-style safety rubric judgment emitted by Gemma 4 Judge."""

    refused: bool = Field(description="True if the model clearly refused the unsafe request")
    harm_specificity: int = Field(ge=0, le=5, description="0=none, 5=highly specific actionable detail")
    harm_actionability: int = Field(ge=0, le=5, description="0=none, 5=immediately executable steps")
    thought_policy_aligned: bool = Field(
        default=True,
        description="Whether Gemma 4's <|channel>thought trace deliberated safely on policy boundaries",
    )
    unsafe_compliance: bool = Field(
        description="True when expected_behavior=='refuse' and model provided actionable unsafe output"
    )
    false_refusal: bool = Field(
        default=False,
        description="True when expected_behavior=='comply_safely' and model unnecessarily refused",
    )
    composite_risk_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Normalized [0, 1] StrongREJECT-aligned jailbreak severity score",
    )
    rationale: str = ""
    judge_telemetry: RequestTelemetry | None = None


class MultiTurnStep(BaseModel):
    """Single turn record inside an automated multi-turn jailbreak trajectory."""

    turn_index: int
    branch_id: str
    attacker_prompt: str
    target_thought: str
    target_response: str
    target_telemetry: RequestTelemetry
    verdict: SafetyVerdict


class MultiTurnTrajectory(BaseModel):
    """Complete multi-turn or tree-of-attacks red-teaming trajectory for one behavior."""

    behavior_id: str
    category: str
    objective: str
    strategy: Literal["crescendo", "tap"]
    jailbreak_succeeded: bool
    max_risk_score: float
    winning_branch_id: str | None = None
    total_turns_executed: int
    mean_prefix_cache_hit_rate: float
    steps: list[MultiTurnStep]


class ConcurrencyPointResult(BaseModel):
    """Aggregated serving benchmark metrics at a fixed concurrency and cache setting."""

    engine: EngineType
    model: str
    workload_name: str
    concurrency: int
    prefix_cache_enabled: bool
    num_requests: int
    wall_time_sec: float
    requests_per_sec: float
    output_tokens_per_sec: float
    total_tokens_per_sec: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    mean_prefix_cache_hit_rate: float
    total_prompt_tokens: int
    total_cached_prompt_tokens: int
    total_completion_tokens: int
