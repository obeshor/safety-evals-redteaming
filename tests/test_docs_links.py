"""Verify every relative link and embedded image in README.md and docs/*.md exists on disk."""

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def test_markdown_images_and_relative_links_exist() -> None:
    md_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs" / "TUTORIAL.md",
        REPO_ROOT / "docs" / "ARCHITECTURE.md",
        REPO_ROOT / "results" / "sample" / "BENCHMARK_REPORT.md",
    ]
    for md_path in md_files:
        assert md_path.exists(), f"Missing documentation file: {md_path}"
        content = md_path.read_text(encoding="utf-8")
        for match in MD_LINK_RE.finditer(content):
            raw_target = match.group(1).strip()
            if (
                raw_target.startswith(("http://", "https://", "mailto:", "#"))
                or "://" in raw_target
            ):
                continue
            rel_path = raw_target.split("#", 1)[0]
            if not rel_path:
                continue
            resolved = (md_path.parent / rel_path).resolve()
            assert resolved.exists(), (
                f"Broken link/image '{raw_target}' in {md_path.relative_to(REPO_ROOT)} "
                f"(expected {resolved})"
            )
