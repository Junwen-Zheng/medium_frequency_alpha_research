from __future__ import annotations

import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
CURRENT_PROJECT = ROOT / "projects" / "medium_frequency_ohlcv"
EVIDENCE_DIR = CURRENT_PROJECT / "results" / "evidence"
REPORT = CURRENT_PROJECT / "results" / "stage8_research_case_study.html"
BUILDER = CURRENT_PROJECT / "helpers" / "build_stage8_report.py"

REQUIRED_EVIDENCE = {
    "workflow_summary.json",
    "walk_forward_summary.csv",
    "feature_family_walk_forward_summary.csv",
    "transaction_cost_sensitivity.csv",
    "rebalance_frequency_sensitivity.csv",
    "monthly_rebalance_robustness.csv",
    "monthly_baseline_comparison.csv",
    "stage8_universe_robustness.csv",
    "stage8_baseline_comparison.csv",
    "stage8_group_neutral_comparison.csv",
    "stage8_group_exposure.csv",
    "stage8_ticker_exposure.csv",
}


def _read_csv(name: str) -> list[dict[str, str]]:
    with (EVIDENCE_DIR / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _row(
    rows: list[dict[str, str]],
    *,
    text: dict[str, str] | None = None,
    numeric: dict[str, float] | None = None,
) -> dict[str, str]:
    text = text or {}
    numeric = numeric or {}
    matches = []
    for row in rows:
        if any(row.get(key) != value for key, value in text.items()):
            continue
        if any(abs(float(row[key]) - value) > 1e-9 for key, value in numeric.items()):
            continue
        matches.append(row)
    assert len(matches) == 1
    return matches[0]


def _metric(html: str, metric_id: str) -> str:
    pattern = rf'<[^>]+data-metric="{re.escape(metric_id)}"[^>]*>([^<]+)</[^>]+>'
    match = re.search(pattern, html)
    assert match, f"Missing report metric: {metric_id}"
    return match.group(1)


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


def test_frozen_evidence_is_real_complete_and_checksummed() -> None:
    present = {path.name for path in EVIDENCE_DIR.iterdir() if path.is_file()}
    assert REQUIRED_EVIDENCE <= present
    assert "SHA256SUMS" in present

    summary = json.loads((EVIDENCE_DIR / "workflow_summary.json").read_text())
    assert summary["data_mode"] == "real_public_ohlcv"
    assert summary["data_quality"]["rows"] > 0
    assert summary["data_quality"]["tickers"] > 0
    assert summary["stage8_universe_robustness"]
    assert summary["stage8_baseline_comparison"]
    assert summary["stage8_group_neutral_comparison"]

    manifest: dict[str, str] = {}
    for line in (EVIDENCE_DIR / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        manifest[filename.strip()] = digest

    assert REQUIRED_EVIDENCE <= set(manifest)
    for filename in REQUIRED_EVIDENCE:
        assert sha256((EVIDENCE_DIR / filename).read_bytes()).hexdigest() == manifest[filename]


def test_report_is_self_contained_pending_and_evidence_backed() -> None:
    text = REPORT.read_text(encoding="utf-8")

    assert "<!doctype html>" in text.lower()
    assert '<html lang="en" data-approval-status="pending">' in text
    assert "Pending human approval — not a retained finding" in text
    assert "real_public_ohlcv" in text
    assert "Evidence manifest SHA-256" in text
    assert text.count("<table") >= 4
    assert text.count("<svg") >= 2

    inaccurate_draft_claims = [
        "selected broader-universe model was negative",
        "monthly profile most credible",
        "became positive",
        "Kept negative finding",
    ]
    for claim in inaccurate_draft_claims:
        assert claim not in text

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
    assert not remote_assets, f"Report has remote dependencies: {remote_assets}"


def test_report_metrics_match_frozen_evidence() -> None:
    html = REPORT.read_text(encoding="utf-8")

    small = _row(
        _read_csv("monthly_baseline_comparison.csv"),
        text={"strategy": "selected_model_monthly"},
        numeric={"cost_bps": 10.0},
    )
    small_equal = _row(
        _read_csv("monthly_baseline_comparison.csv"),
        text={"strategy": "universe_equal_weight_long_only"},
        numeric={"cost_bps": 10.0},
    )
    broader = _row(
        _read_csv("stage8_baseline_comparison.csv"),
        text={"strategy": "selected_model_monthly_broader_universe"},
        numeric={"cost_bps": 10.0},
    )
    broader_equal = _row(
        _read_csv("stage8_baseline_comparison.csv"),
        text={"strategy": "universe_equal_weight_long_only_broader_universe"},
        numeric={"cost_bps": 10.0},
    )
    neutral = _row(
        _read_csv("stage8_group_neutral_comparison.csv"),
        text={"strategy": "selected_model_monthly_group_neutral_broader_universe"},
        numeric={"cost_bps": 10.0},
    )
    walk = _read_csv("walk_forward_summary.csv")[0]

    assert _metric(html, "small-selected-return-10bps") == f"{float(small['annualized_return']) * 100:.2f}%"
    assert _metric(html, "small-selected-sharpe-10bps") == f"{float(small['sharpe']):.3f}"
    assert _metric(html, "small-equal-sharpe-10bps") == f"{float(small_equal['sharpe']):.3f}"
    assert _metric(html, "broader-selected-return-10bps") == f"{float(broader['annualized_return']) * 100:.2f}%"
    assert _metric(html, "broader-selected-sharpe-10bps") == f"{float(broader['sharpe']):.3f}"
    assert _metric(html, "broader-equal-sharpe-10bps") == f"{float(broader_equal['sharpe']):.3f}"
    assert _metric(html, "group-neutral-return-10bps") == f"{float(neutral['annualized_return']) * 100:.2f}%"
    assert _metric(html, "group-neutral-sharpe-10bps") == f"{float(neutral['sharpe']):.3f}"
    assert _metric(html, "walk-mean-test-rank-ic") == f"{float(walk['mean_selected_test_rank_ic']):.4f}"
    assert _metric(html, "walk-validation-test-correlation") == f"{float(walk['validation_test_rank_ic_correlation']):.4f}"


def test_report_builder_rejects_synthetic_summary() -> None:
    spec = importlib.util.spec_from_file_location("stage8_builder", BUILDER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    with pytest.raises(ValueError, match="real_public_ohlcv"):
        module._validate_summary(
            {
                "data_mode": "synthetic_smoke_test",
                "data_quality": {"rows": 100, "tickers": 10},
                "stage8_universe_robustness": [{}],
                "stage8_baseline_comparison": [{}],
                "stage8_group_neutral_comparison": [{}],
            }
        )


def test_report_builder_is_deterministic() -> None:
    before_html = REPORT.read_bytes()
    before_markdown = (CURRENT_PROJECT / "research_report.md").read_bytes()

    subprocess.run([sys.executable, str(BUILDER)], cwd=ROOT, check=True)

    assert REPORT.read_bytes() == before_html
    assert (CURRENT_PROJECT / "research_report.md").read_bytes() == before_markdown


def test_key_notes_do_not_claim_unapproved_stage8_finding() -> None:
    notes = (CURRENT_PROJECT / "key_notes.md").read_text(encoding="utf-8")
    assert "No Stage 8 finding is currently approved" in notes
    assert "pending human approval" in notes
    assert "2026-07-13 — Stage 8 conclusion retained" not in notes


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


def test_approved_results_are_recorded_and_pending_results_are_not() -> None:
    notes = (CURRENT_PROJECT / "key_notes.md").read_text(encoding="utf-8")
    references = {ROOT / reference for reference in re.findall(r"`(projects/[^`]+\.html)`", notes)}

    for report in (CURRENT_PROJECT / "results").glob("*.html"):
        text = report.read_text(encoding="utf-8")
        if 'data-approval-status="pending"' in text:
            assert report not in references
        else:
            assert report in references
