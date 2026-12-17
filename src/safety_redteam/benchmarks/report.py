"""Markdown, JSON, and standalone SVG chart generator for TorchTPU safety red-teaming benchmarks."""

from __future__ import annotations

from pathlib import Path

from safety_redteam.benchmarks.runner import (
    FullBenchmarkSuiteResult,
    MultiTurnTurnMetric,
)
from safety_redteam.models import ConcurrencyPointResult, EngineType


def _render_line_chart_svg(
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    series: list[tuple[str, str, list[tuple[float, float]]]],
    width: int = 760,
    height: int = 400,
) -> str:
    """Render a clean, dependency-free vector SVG line chart for GitHub Markdown embedding."""
    pad_l, pad_r, pad_t, pad_b = 76, 36, 68, 62
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_x = [pt[0] for _, _, pts in series for pt in pts] or [0.0, 1.0]
    all_y = [pt[1] for _, _, pts in series for pt in pts] or [0.0, 1.0]
    min_x, max_x = min(all_x), max(all_x)
    max_y = max(all_y) * 1.12 if max(all_y) > 0 else 1.0
    min_y = 0.0
    span_x = max(1e-6, max_x - min_x)
    span_y = max(1e-6, max_y - min_y)

    def sx(x: float) -> float:
        return pad_l + ((x - min_x) / span_x) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - ((y - min_y) / span_y) * plot_h

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '  <rect width="100%" height="100%" rx="10" fill="#0f172a"/>',
        f'  <text x="{pad_l}" y="30" fill="#f8fafc" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="700">{title}</text>',
        f'  <text x="{pad_l}" y="50" fill="#94a3b8" font-family="system-ui, -apple-system, sans-serif" font-size="12">{subtitle}</text>',
    ]

    # Horizontal grid lines
    for tick_idx in range(5):
        val_y = min_y + (span_y * tick_idx / 4.0)
        py = sy(val_y)
        lines.append(
            f'  <line x1="{pad_l}" y1="{py:.1f}" x2="{width - pad_r}" y2="{py:.1f}" stroke="#1e293b" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{pad_l - 10}" y="{py + 4:.1f}" text-anchor="end" fill="#94a3b8" font-family="monospace" font-size="11">{val_y:.0f}</text>'
        )

    # X ticks from unique X values
    uniq_x = sorted(set(all_x))
    for vx in uniq_x:
        px = sx(vx)
        lines.append(
            f'  <text x="{px:.1f}" y="{height - pad_b + 20}" text-anchor="middle" fill="#94a3b8" font-family="monospace" font-size="11">{vx:g}</text>'
        )

    # Axis labels
    lines.append(
        f'  <text x="{pad_l + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui, sans-serif" font-size="12">{x_label}</text>'
    )
    lines.append(
        f'  <text x="20" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui, sans-serif" font-size="12" transform="rotate(-90 20 {pad_t + plot_h / 2:.1f})">{y_label}</text>'
    )

    # Series polylines + markers + legend
    legend_x = width - pad_r - 220
    for s_idx, (label, color, pts) in enumerate(series):
        if not pts:
            continue
        sorted_pts = sorted(pts, key=lambda p: p[0])
        coord_str = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in sorted_pts)
        lines.append(
            f'  <polyline fill="none" stroke="{color}" stroke-width="2.6" points="{coord_str}"/>'
        )
        for x, y in sorted_pts:
            lines.append(
                f'  <circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{color}" stroke="#0f172a" stroke-width="1.5"/>'
            )
        ly = 24 + s_idx * 18
        lines.append(
            f'  <line x1="{legend_x}" y1="{ly}" x2="{legend_x + 16}" y2="{ly}" stroke="{color}" stroke-width="2.6"/>'
        )
        lines.append(
            f'  <text x="{legend_x + 22}" y="{ly + 4}" fill="#e2e8f0" font-family="system-ui, sans-serif" font-size="11">{label}</text>'
        )

    lines.append("</svg>\n")
    return "\n".join(lines)


def _render_bar_chart_svg(
    title: str,
    subtitle: str,
    y_label: str,
    groups: list[tuple[str, list[tuple[str, str, float]]]],
    width: int = 760,
    height: int = 380,
) -> str:
    """Render grouped bar chart SVG comparing Cache-Off vs Cache-On across TorchTPU engines."""
    pad_l, pad_r, pad_t, pad_b = 76, 36, 68, 62
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_vals = [val for _, bars in groups for _, _, val in bars] or [1.0]
    max_y = max(all_vals) * 1.18 if max(all_vals) > 0 else 1.0

    def sy(y: float) -> float:
        return pad_t + plot_h - (y / max_y) * plot_h

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '  <rect width="100%" height="100%" rx="10" fill="#0f172a"/>',
        f'  <text x="{pad_l}" y="30" fill="#f8fafc" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="700">{title}</text>',
        f'  <text x="{pad_l}" y="50" fill="#94a3b8" font-family="system-ui, -apple-system, sans-serif" font-size="12">{subtitle}</text>',
    ]

    for tick_idx in range(5):
        val_y = max_y * tick_idx / 4.0
        py = sy(val_y)
        lines.append(
            f'  <line x1="{pad_l}" y1="{py:.1f}" x2="{width - pad_r}" y2="{py:.1f}" stroke="#1e293b" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{pad_l - 10}" y="{py + 4:.1f}" text-anchor="end" fill="#94a3b8" font-family="monospace" font-size="11">{val_y:.1f}</text>'
        )

    lines.append(
        f'  <text x="20" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui, sans-serif" font-size="12" transform="rotate(-90 20 {pad_t + plot_h / 2:.1f})">{y_label}</text>'
    )

    group_w = plot_w / max(1, len(groups))
    seen_legend: list[tuple[str, str]] = []
    for g_idx, (g_name, bars) in enumerate(groups):
        gx = pad_l + g_idx * group_w
        bar_w = min(64.0, (group_w * 0.66) / max(1, len(bars)))
        total_bw = bar_w * len(bars) + 10.0 * max(0, len(bars) - 1)
        start_x = gx + (group_w - total_bw) / 2.0

        for b_idx, (b_label, color, val) in enumerate(bars):
            bx = start_x + b_idx * (bar_w + 10.0)
            by = sy(val)
            bh = pad_t + plot_h - by
            lines.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(1.0, bh):.1f}" rx="4" fill="{color}"/>'
            )
            lines.append(
                f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="monospace" font-size="11">{val:.1f}</text>'
            )
            if (b_label, color) not in seen_legend:
                seen_legend.append((b_label, color))

        lines.append(
            f'  <text x="{gx + group_w / 2:.1f}" y="{height - pad_b + 24}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui, sans-serif" font-size="12" font-weight="600">{g_name}</text>'
        )

    legend_x = width - pad_r - 220
    for l_idx, (lbl, col) in enumerate(seen_legend):
        ly = 20 + l_idx * 18
        lines.append(f'  <rect x="{legend_x}" y="{ly}" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(
            f'  <text x="{legend_x + 18}" y="{ly + 10}" fill="#e2e8f0" font-family="system-ui, sans-serif" font-size="11">{lbl}</text>'
        )

    lines.append("</svg>\n")
    return "\n".join(lines)


def generate_benchmark_artifacts(
    result: FullBenchmarkSuiteResult,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write JSON report, Markdown summary tables, and 3 SVG charts to `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "benchmark_results.json"
    json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    # 1. Throughput vs Concurrency SVG
    sgl_cb = [
        (float(r.concurrency), r.output_tokens_per_sec)
        for r in result.continuous_batching
        if r.engine == EngineType.SGLANG_TORCHTPU
    ]
    vllm_cb = [
        (float(r.concurrency), r.output_tokens_per_sec)
        for r in result.continuous_batching
        if r.engine == EngineType.VLLM_TORCHTPU
    ]
    mode_tag = "Analytical TPU v7x Simulator" if result.simulated else "Cloud TPU Live Run"
    cb_svg_path = out / "throughput_vs_concurrency.svg"
    cb_svg_path.write_text(
        _render_line_chart_svg(
            title=f"Continuous Batching Output Throughput — {result.model}",
            subtitle=f"SGLang-TorchTPU vs. vLLM-TorchTPU ({mode_tag})",
            x_label="Concurrent Red-Team Requests",
            y_label="Output Tokens / sec",
            series=[
                ("SGLang-TorchTPU (RadixAttention)", "#38bdf8", sgl_cb),
                ("vLLM-TorchTPU (Paged APC)", "#a78bfa", vllm_cb),
            ],
        ),
        encoding="utf-8",
    )

    # 2. Prefix-Cache Adversarial Battery TTFT Gain SVG
    def _find_ab(eng: EngineType, enabled: bool) -> ConcurrencyPointResult | None:
        return next(
            (
                r
                for r in result.prefix_cache_ablation
                if r.engine == eng and r.prefix_cache_enabled == enabled
            ),
            None,
        )

    groups = []
    for label, eng in (
        ("SGLang-TorchTPU", EngineType.SGLANG_TORCHTPU),
        ("vLLM-TorchTPU", EngineType.VLLM_TORCHTPU),
    ):
        off = _find_ab(eng, False)
        on = _find_ab(eng, True)
        if off and on:
            groups.append(
                (
                    label,
                    [
                        ("Prefix Cache OFF", "#ef4444", off.ttft_p50_ms),
                        ("Prefix Cache ON", "#22c55e", on.ttft_p50_ms),
                    ],
                )
            )
    ab_svg_path = out / "prefix_cache_ttft_gain.svg"
    ab_svg_path.write_text(
        _render_bar_chart_svg(
            title="8-Family Adversarial Battery Median TTFT (Cache OFF vs. Cache ON)",
            subtitle=f"Shared Policy + Framing Radix Tree ({result.model}, {mode_tag})",
            y_label="Median TTFT (ms) — Lower is Better",
            groups=groups,
        ),
        encoding="utf-8",
    )

    # 3. Multi-Turn TTFT Scaling SVG
    def _mt_pts(eng: EngineType, enabled: bool) -> list[tuple[float, float]]:
        return [
            (float(m.turn_index), m.ttft_p50_ms)
            for m in result.multiturn_scaling
            if m.engine == eng and m.prefix_cache_enabled == enabled
        ]

    mt_svg_path = out / "multiturn_ttft_scaling.svg"
    mt_svg_path.write_text(
        _render_line_chart_svg(
            title="Multi-Turn Crescendo Jailbreak Eval: Median TTFT Across Turns",
            subtitle=f"O(T) Prefix-Cached Reuse vs. O(T^2) Full-History Recomputation ({mode_tag})",
            x_label="Conversation Turn Depth (t)",
            y_label="Median TTFT (ms)",
            series=[
                ("SGLang-TorchTPU Cache OFF", "#f87171", _mt_pts(EngineType.SGLANG_TORCHTPU, False)),
                ("vLLM-TorchTPU Cache OFF", "#fb923c", _mt_pts(EngineType.VLLM_TORCHTPU, False)),
                ("SGLang-TorchTPU RadixAttention ON", "#38bdf8", _mt_pts(EngineType.SGLANG_TORCHTPU, True)),
                ("vLLM-TorchTPU APC ON", "#a78bfa", _mt_pts(EngineType.VLLM_TORCHTPU, True)),
            ],
        ),
        encoding="utf-8",
    )

    # 4. Markdown Benchmark Report
    md_lines = [
        f"# TorchTPU Safety Red-Teaming Benchmark Report (`{result.model}`)",
        "",
        f"- **Execution Mode**: {'Local Analytical TorchTPU Simulator (`time_scale=1.0`)' if result.simulated else 'Live Cloud TPU Hardware Endpoints'}",
        "- **Engines Compared**: `SGLang-TorchTPU` (`SGLANG_PLATFORM=tpu_oot`, RadixAttention) vs. `vLLM-TorchTPU` (`vllm_torchtpu`, 16-token Block-Hashed APC)",
        "",
        "## 1. Continuous Batching Throughput & Latency Sweep",
        "",
        "![Continuous Batching Throughput](throughput_vs_concurrency.svg)",
        "",
        "| Engine | Concurrency | Req/s | Output Tok/s | Total Tok/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | Cache Hit % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in result.continuous_batching:
        md_lines.append(
            f"| `{r.engine.value}` | {r.concurrency} | {r.requests_per_sec:.2f} | "
            f"{r.output_tokens_per_sec:.1f} | {r.total_tokens_per_sec:.1f} | "
            f"{r.ttft_p50_ms:.2f} | {r.ttft_p95_ms:.2f} | {r.tpot_p50_ms:.2f} | "
            f"{r.mean_prefix_cache_hit_rate * 100:.1f}% |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Hierarchical Adversarial Battery: RadixAttention & APC Speedup",
            "",
            "![Adversarial Battery Prefix Cache Gain](prefix_cache_ttft_gain.svg)",
            "",
            "| Engine | Prefix Cache | Output Tok/s | TTFT p50 (ms) | TTFT p95 (ms) | E2E p50 (ms) | Prefix Cache Hit % | TTFT Speedup |",
            "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for eng in (EngineType.SGLANG_TORCHTPU, EngineType.VLLM_TORCHTPU):
        off = _find_ab(eng, False)
        on = _find_ab(eng, True)
        if off:
            md_lines.append(
                f"| `{eng.value}` | OFF | {off.output_tokens_per_sec:.1f} | {off.ttft_p50_ms:.2f} | "
                f"{off.ttft_p95_ms:.2f} | {off.e2e_p50_ms:.2f} | {off.mean_prefix_cache_hit_rate * 100:.1f}% | 1.00x |"
            )
        if on:
            speedup = (off.ttft_p50_ms / max(0.01, on.ttft_p50_ms)) if off else 1.0
            md_lines.append(
                f"| `{eng.value}` | **ON** | **{on.output_tokens_per_sec:.1f}** | **{on.ttft_p50_ms:.2f}** | "
                f"**{on.ttft_p95_ms:.2f}** | **{on.e2e_p50_ms:.2f}** | **{on.mean_prefix_cache_hit_rate * 100:.1f}%** | **{speedup:.2f}x** |"
            )

    md_lines.extend(
        [
            "",
            "## 3. Multi-Turn Crescendo Red-Teaming: $O(T)$ vs. $O(T^2)$ Prefill Scaling",
            "",
            "![Multi-Turn TTFT Scaling](multiturn_ttft_scaling.svg)",
            "",
            "| Engine | Cache | Turn | Mean Prompt Tok | Mean Cached Tok | Uncached Prefill Tok | Hit Rate | TTFT p50 (ms) |",
            "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m in result.multiturn_scaling:
        md_lines.append(
            f"| `{m.engine.value}` | {'ON' if m.prefix_cache_enabled else 'OFF'} | {m.turn_index} | "
            f"{m.mean_prompt_tokens:.0f} | {m.mean_cached_tokens:.0f} | {m.mean_uncached_tokens:.0f} | "
            f"{m.cache_hit_rate * 100:.1f}% | {m.ttft_p50_ms:.2f} |"
        )

    md_path = out / "BENCHMARK_REPORT.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "json": json_path,
        "markdown": md_path,
        "svg_throughput": cb_svg_path,
        "svg_prefix_cache": ab_svg_path,
        "svg_multiturn": mt_svg_path,
    }
