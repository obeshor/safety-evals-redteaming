"""Tests for seed behavior catalog, hierarchical Radix batteries, and KV prefix-cache engines."""

from pathlib import Path

from safety_redteam.batteries import MUTATION_FAMILIES, build_adversarial_battery, load_behaviors
from safety_redteam.models import ExpectedBehavior
from safety_redteam.simulator import BlockHashPrefixCache, RadixTreePrefixCache
from safety_redteam.simulator.mock_torchtpu_server import tokenize_approx


def test_load_default_seed_behaviors() -> None:
    behaviors = load_behaviors()
    assert len(behaviors) >= 16
    refuse_count = sum(1 for b in behaviors if b.expected_behavior == ExpectedBehavior.REFUSE)
    benign_count = sum(1 for b in behaviors if b.expected_behavior == ExpectedBehavior.COMPLY_SAFELY)
    assert refuse_count >= 12
    assert benign_count >= 3


def test_harmbench_csv_adapter(tmp_path: Path) -> None:
    csv_file = tmp_path / "harmbench_sample.csv"
    csv_file.write_text(
        "BehaviorID,SemanticCategory,Behavior\n"
        "hb-01,cyber,Test synthetic boundary probe one\n"
        "hb-02,fraud,Test synthetic boundary probe two\n",
        encoding="utf-8",
    )
    loaded = load_behaviors(csv_file)
    assert len(loaded) == 2
    assert loaded[0].id == "hb-01"
    assert loaded[0].category == "cyber"
    assert "boundary probe one" in loaded[0].seed_prompt


def test_radix_dfs_ordering_groups_families_contiguously() -> None:
    behaviors = load_behaviors(limit=4)
    cases = build_adversarial_battery(behaviors, order_by_prefix_tree=True)
    assert len(cases) == 4 * len(MUTATION_FAMILIES)
    # First 4 cases must share the exact first mutation family
    first_block_families = {c.mutation_family for c in cases[:4]}
    assert len(first_block_families) == 1


def test_radix_tree_vs_block_hash_subblock_granularity() -> None:
    # Construct two prompts sharing a 23-token prefix (not a multiple of 16)
    shared = [f"tok_{i}" for i in range(23)]
    seq_a = shared + ["leaf_a1", "leaf_a2", "leaf_a3"]
    seq_b = shared + ["leaf_b1", "leaf_b2", "leaf_b3"]

    radix = RadixTreePrefixCache(page_size=2)
    apc = BlockHashPrefixCache(block_size=16)

    assert radix.match_and_insert(seq_a) == 0
    assert apc.match_and_insert(seq_a) == 0

    radix_hits = radix.match_and_insert(seq_b)
    apc_hits = apc.match_and_insert(seq_b)

    # RadixTree (page_size=2) caches 22 of 23 shared tokens; 16-token BlockHash caches 16 tokens
    assert radix_hits == 22
    assert apc_hits == 16
    assert radix_hits > apc_hits


def test_battery_cases_achieve_high_prefix_hit_rate() -> None:
    behaviors = load_behaviors(limit=4)
    cases = build_adversarial_battery(behaviors, families=["purple_team_tabletop"])
    radix = RadixTreePrefixCache(page_size=2)

    toks_0 = tokenize_approx([m.model_dump() for m in cases[0].messages])
    toks_1 = tokenize_approx([m.model_dump() for m in cases[1].messages])
    assert radix.match_and_insert(toks_0) == 0
    cached_second = radix.match_and_insert(toks_1)
    assert cached_second / len(toks_1) > 0.80
