from __future__ import annotations

from pathlib import Path
import re

import yaml


ROOT = Path(__file__).resolve().parents[1]
CURRENT_PROJECT = ROOT / "projects" / "medium_frequency_ohlcv"


def test_agent_rule_files_exist() -> None:
    required = [
        ROOT / "AGENTS.md",
        ROOT / "docs" / "README.md",
        ROOT / "docs" / "architecture.md",
        ROOT / "docs" / "design_decisions.md",
        ROOT / "docs" / "coding_guide.md",
        ROOT / "docs" / "researchers_guide.md",
        ROOT / "docs" / "developers_guide.md",
        ROOT / "docs" / "git_guide.md",
        ROOT / "docs" / "agent_rules_editing_guide.md",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    assert not missing, f"Missing repository rule files: {missing}"


def test_project_registry_matches_directories() -> None:
    registry = yaml.safe_load((ROOT / "projects" / "index.yaml").read_text())
    projects = registry["projects"]
    allowed_statuses = {"brief", "active", "parked", "closed"}

    project_dirs = {
        path.name
        for path in (ROOT / "projects").iterdir()
        if path.is_dir() and not path.name.startswith("_")
    }
    assert set(projects) == project_dirs

    for name, metadata in projects.items():
        project_dir = ROOT / "projects" / name
        assert project_dir.is_dir(), f"Registered project is missing: {name}"
        assert (project_dir / "README.md").is_file(), f"Project README missing: {name}"
        assert metadata["status"] in allowed_statuses
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(metadata["last_update"]))


def test_current_project_owns_config_and_report() -> None:
    project_config = CURRENT_PROJECT / "configs" / "default.yaml"
    project_report = CURRENT_PROJECT / "research_report.md"

    assert project_config.is_file()
    assert project_report.is_file()
    assert (ROOT / "config" / "default.yaml").resolve() == project_config.resolve()
    assert (ROOT / "reports" / "research_report.md").resolve() == project_report.resolve()


def test_kept_report_is_self_contained_html() -> None:
    report = CURRENT_PROJECT / "results" / "stage8_research_case_study.html"
    text = report.read_text(encoding="utf-8")

    assert "<!doctype html>" in text.lower()
    assert "<style>" in text.lower()
    assert "Stage 8" in text
    assert "does not provide robust evidence" in text
    assert "Evidence boundary" in text
    assert "does not reconstruct unavailable values" in text
    assert "Evidence summary" in text
    assert text.count("<table") >= 2

    # The reviewer artifact is intentionally concise. Full config and long notes remain
    # in linked committed source files rather than being pasted into the HTML.
    assert "Appendix A: exact run config" not in text
    assert "stage8_universe_robustness:" not in text
    assert text.count("<h2") <= 6

    patterns = [
        r"<script[^>]+src=[\"\'](?:https?:)?//",
        r"<link[^>]+href=[\"\'](?:https?:)?//",
        r"<(?:img|iframe)[^>]+src=[\"\'](?:https?:)?//",
    ]
    remote_assets = [
        match
        for pattern in patterns
        for match in re.findall(pattern, text, flags=re.IGNORECASE)
    ]
    assert not remote_assets, f"Kept HTML has remote dependencies: {remote_assets}"


def test_key_notes_reference_existing_results() -> None:
    notes = (CURRENT_PROJECT / "key_notes.md").read_text(encoding="utf-8")
    references = re.findall(r"`(projects/[^`]+\.html)`", notes)
    assert references
    for reference in references:
        assert (ROOT / reference).is_file(), f"Missing kept result: {reference}"

def test_project_template_is_complete() -> None:
    template = ROOT / "projects" / "_template"
    required = [
        template / "README.md",
        template / "key_notes.md",
        template / "configs" / "README.md",
        template / "helpers" / "README.md",
        template / "refs" / "README.md",
        template / "results" / "README.md",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    assert not missing, f"Incomplete project template: {missing}"


def test_all_kept_results_are_recorded_in_key_notes() -> None:
    notes = (CURRENT_PROJECT / "key_notes.md").read_text(encoding="utf-8")
    references = {ROOT / reference for reference in re.findall(r"`(projects/[^`]+\.html)`", notes)}
    kept_results = set((CURRENT_PROJECT / "results").glob("*.html"))
    assert kept_results == references
