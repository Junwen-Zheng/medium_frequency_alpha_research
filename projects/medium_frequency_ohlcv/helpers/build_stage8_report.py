#!/usr/bin/env python3
"""Build the Stage 8 evidence review from a frozen real-data snapshot.

The builder uses only the Python standard library. It verifies the committed evidence
manifest, rejects synthetic evidence, derives every displayed metric from the frozen
CSV/JSON files, and writes deterministic Markdown and self-contained HTML artifacts.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"
EVIDENCE_DIR = RESULTS_DIR / "evidence"
MANIFEST_PATH = EVIDENCE_DIR / "SHA256SUMS"
CONFIG_PATH = PROJECT_DIR / "configs" / "default.yaml"
KEY_NOTES_PATH = PROJECT_DIR / "key_notes.md"
MARKDOWN_PATH = PROJECT_DIR / "research_report.md"
HTML_PATH = RESULTS_DIR / "stage8_research_case_study.html"

REQUIRED_EVIDENCE = (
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
)


@dataclass(frozen=True)
class Metric:
    label: str
    value: float


@dataclass(frozen=True)
class Evidence:
    summary: Mapping[str, object]
    walk_forward: Mapping[str, str]
    feature_families: Sequence[Mapping[str, str]]
    transaction_costs: Sequence[Mapping[str, str]]
    rebalance: Sequence[Mapping[str, str]]
    subperiods: Sequence[Mapping[str, str]]
    small_baselines: Sequence[Mapping[str, str]]
    broader_universe: Sequence[Mapping[str, str]]
    broader_baselines: Sequence[Mapping[str, str]]
    group_neutral: Sequence[Mapping[str, str]]
    group_exposure: Sequence[Mapping[str, str]]
    manifest_hash: str


def _read_csv(name: str) -> list[dict[str, str]]:
    path = EVIDENCE_DIR / name
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Evidence file is empty: {path}")
    return rows


def _float(row: Mapping[str, str], key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric field {key!r} in row: {row}") from exc


def _one(
    rows: Iterable[Mapping[str, str]],
    *,
    text: Mapping[str, str] | None = None,
    numeric: Mapping[str, float] | None = None,
) -> Mapping[str, str]:
    text = text or {}
    numeric = numeric or {}
    matches: list[Mapping[str, str]] = []
    for row in rows:
        if any(row.get(key) != value for key, value in text.items()):
            continue
        if any(abs(_float(row, key) - value) > 1e-9 for key, value in numeric.items()):
            continue
        matches.append(row)
    if len(matches) != 1:
        raise ValueError(
            f"Expected one evidence row for text={text}, numeric={numeric}; found {len(matches)}"
        )
    return matches[0]


def _validate_summary(summary: Mapping[str, object]) -> None:
    mode = summary.get("data_mode")
    if mode != "real_public_ohlcv":
        raise ValueError(
            "Stage 8 report requires real_public_ohlcv evidence; "
            f"found {mode!r}. Synthetic smoke output is not research evidence."
        )

    quality = summary.get("data_quality")
    if not isinstance(quality, Mapping):
        raise ValueError("workflow_summary.json is missing data_quality")
    if int(quality.get("rows", 0)) <= 0 or int(quality.get("tickers", 0)) <= 0:
        raise ValueError("workflow_summary.json has invalid row/ticker counts")

    for key in (
        "stage8_universe_robustness",
        "stage8_baseline_comparison",
        "stage8_group_neutral_comparison",
    ):
        value = summary.get(key)
        if not isinstance(value, list) or not value:
            raise ValueError(f"workflow_summary.json has missing or empty {key}")


def _verify_manifest() -> str:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing evidence manifest: {MANIFEST_PATH}")

    manifest: dict[str, str] = {}
    for raw_line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"Malformed SHA256SUMS line: {raw_line!r}")
        digest, filename = parts
        manifest[filename.strip()] = digest.lower()

    missing = sorted(set(REQUIRED_EVIDENCE) - set(manifest))
    if missing:
        raise ValueError(f"Evidence manifest is missing required files: {missing}")

    for filename in REQUIRED_EVIDENCE:
        path = EVIDENCE_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen evidence file: {path}")
        actual = sha256(path.read_bytes()).hexdigest()
        expected = manifest[filename]
        if actual != expected:
            raise ValueError(
                f"Evidence checksum mismatch for {filename}: expected {expected}, found {actual}"
            )

    return sha256(MANIFEST_PATH.read_bytes()).hexdigest()


def _load_evidence() -> Evidence:
    manifest_hash = _verify_manifest()
    summary = json.loads((EVIDENCE_DIR / "workflow_summary.json").read_text(encoding="utf-8"))
    if not isinstance(summary, Mapping):
        raise ValueError("workflow_summary.json must contain a JSON object")
    _validate_summary(summary)

    walk_forward_rows = _read_csv("walk_forward_summary.csv")
    if len(walk_forward_rows) != 1:
        raise ValueError("walk_forward_summary.csv must contain exactly one summary row")

    return Evidence(
        summary=summary,
        walk_forward=walk_forward_rows[0],
        feature_families=_read_csv("feature_family_walk_forward_summary.csv"),
        transaction_costs=_read_csv("transaction_cost_sensitivity.csv"),
        rebalance=_read_csv("rebalance_frequency_sensitivity.csv"),
        subperiods=_read_csv("monthly_rebalance_robustness.csv"),
        small_baselines=_read_csv("monthly_baseline_comparison.csv"),
        broader_universe=_read_csv("stage8_universe_robustness.csv"),
        broader_baselines=_read_csv("stage8_baseline_comparison.csv"),
        group_neutral=_read_csv("stage8_group_neutral_comparison.csv"),
        group_exposure=_read_csv("stage8_group_exposure.csv"),
        manifest_hash=manifest_hash,
    )


def _pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def _num(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _ratio_count(numerator: float, denominator: float) -> str:
    return f"{int(round(numerator))}/{int(round(denominator))}"


def _metric_cell(text: str, metric_id: str | None = None) -> str:
    attr = f' data-metric="{escape(metric_id)}"' if metric_id else ""
    return f"<td{attr}>{escape(text)}</td>"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str | tuple[str, str]]]) -> str:
    parts = ['<div class="table-wrap"><table><thead><tr>']
    parts.extend(f"<th>{escape(header)}</th>" for header in headers)
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        for cell in row:
            if isinstance(cell, tuple):
                parts.append(_metric_cell(cell[0], cell[1]))
            else:
                parts.append(_metric_cell(cell))
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


def _svg_bar_chart(
    title: str,
    metrics: Sequence[Metric],
    *,
    formatter,
    description: str,
) -> str:
    width = 820
    left = 220
    right = 790
    top = 54
    row_height = 48
    height = top + len(metrics) * row_height + 28
    values = [metric.value for metric in metrics]
    minimum = min(0.0, min(values))
    maximum = max(0.0, max(values))
    if abs(maximum - minimum) < 1e-12:
        maximum = minimum + 1.0

    def x_for(value: float) -> float:
        return left + (value - minimum) / (maximum - minimum) * (right - left)

    zero_x = x_for(0.0)
    parts = [
        f'<figure class="chart"><svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-labelledby="{escape(title.lower().replace(" ", "-"))}-title '
        f'{escape(title.lower().replace(" ", "-"))}-desc">',
        f'<title id="{escape(title.lower().replace(" ", "-"))}-title">{escape(title)}</title>',
        f'<desc id="{escape(title.lower().replace(" ", "-"))}-desc">{escape(description)}</desc>',
        f'<line x1="{zero_x:.1f}" y1="36" x2="{zero_x:.1f}" y2="{height - 18}" class="zero"/>',
    ]
    for index, metric in enumerate(metrics):
        y = top + index * row_height
        value_x = x_for(metric.value)
        x = min(zero_x, value_x)
        bar_width = max(2.0, abs(value_x - zero_x))
        css_class = "bar positive" if metric.value >= 0 else "bar negative"
        value_anchor = "start" if metric.value >= 0 else "end"
        value_label_x = value_x + (8 if metric.value >= 0 else -8)
        parts.extend(
            [
                f'<text x="8" y="{y + 16}" class="label">{escape(metric.label)}</text>',
                f'<rect x="{x:.1f}" y="{y}" width="{bar_width:.1f}" height="24" rx="4" class="{css_class}"/>',
                f'<text x="{value_label_x:.1f}" y="{y + 16}" text-anchor="{value_anchor}" class="value">{escape(formatter(metric.value))}</text>',
            ]
        )
    parts.append("</svg>")
    parts.append(f"<figcaption>{escape(description)}</figcaption></figure>")
    return "".join(parts)


def _selected_rows(evidence: Evidence) -> dict[str, object]:
    small_selected = _one(
        evidence.small_baselines,
        text={"strategy": "selected_model_monthly"},
        numeric={"cost_bps": 10.0},
    )
    small_equal = _one(
        evidence.small_baselines,
        text={"strategy": "universe_equal_weight_long_only"},
        numeric={"cost_bps": 10.0},
    )
    small_momentum = _one(
        evidence.small_baselines,
        text={"strategy": "simple_20d_momentum_monthly"},
        numeric={"cost_bps": 10.0},
    )

    broader_selected = _one(
        evidence.broader_baselines,
        text={"strategy": "selected_model_monthly_broader_universe"},
        numeric={"cost_bps": 10.0},
    )
    broader_equal = _one(
        evidence.broader_baselines,
        text={"strategy": "universe_equal_weight_long_only_broader_universe"},
        numeric={"cost_bps": 10.0},
    )
    broader_momentum = _one(
        evidence.broader_baselines,
        text={"strategy": "simple_20d_momentum_monthly_broader_universe"},
        numeric={"cost_bps": 10.0},
    )
    broader_neutral = _one(
        evidence.group_neutral,
        text={"strategy": "selected_model_monthly_group_neutral_broader_universe"},
        numeric={"cost_bps": 10.0},
    )

    universe_10 = _one(evidence.broader_universe, numeric={"cost_bps": 10.0})
    mega_cap = _one(evidence.group_exposure, text={"group": "mega_cap_tech"})

    rebalance_10 = {
        name: _one(
            evidence.rebalance,
            text={"rebalance_frequency": name},
            numeric={"cost_bps": 10.0},
        )
        for name in ("daily", "weekly", "biweekly", "monthly")
    }
    subperiod_10 = {
        "2024": _one(
            evidence.subperiods,
            text={"period_type": "calendar_year", "period": "2024"},
            numeric={"cost_bps": 10.0},
        ),
        "2025": _one(
            evidence.subperiods,
            text={"period_type": "calendar_year", "period": "2025"},
            numeric={"cost_bps": 10.0},
        ),
        "first_half": _one(
            evidence.subperiods,
            text={"period_type": "split_half", "period": "first_half"},
            numeric={"cost_bps": 10.0},
        ),
        "second_half": _one(
            evidence.subperiods,
            text={"period_type": "split_half", "period": "second_half"},
            numeric={"cost_bps": 10.0},
        ),
    }

    feature_adjusted = _one(
        evidence.feature_families,
        text={"family": "volatility_adjusted_price_action"},
    )
    feature_raw = _one(evidence.feature_families, text={"family": "raw_price_volume"})

    return {
        "small_selected": small_selected,
        "small_equal": small_equal,
        "small_momentum": small_momentum,
        "broader_selected": broader_selected,
        "broader_equal": broader_equal,
        "broader_momentum": broader_momentum,
        "broader_neutral": broader_neutral,
        "universe_10": universe_10,
        "mega_cap": mega_cap,
        "rebalance_10": rebalance_10,
        "subperiod_10": subperiod_10,
        "feature_adjusted": feature_adjusted,
        "feature_raw": feature_raw,
    }


def _working_interpretation(rows: Mapping[str, object], walk_forward: Mapping[str, str]) -> str:
    broader = rows["broader_selected"]
    neutral = rows["broader_neutral"]
    equal = rows["broader_equal"]
    subperiods = rows["subperiod_10"]
    assert isinstance(broader, Mapping)
    assert isinstance(neutral, Mapping)
    assert isinstance(equal, Mapping)
    assert isinstance(subperiods, Mapping)

    return (
        "The strategy produced positive after-cost performance in this frozen sample, "
        f"including the 61-stock broader universe "
        f"({_pct(_float(broader, 'annualized_return'))} annualized, Sharpe "
        f"{_num(_float(broader, 'sharpe'))} at 10 bps) and the group-neutral variant "
        f"({_pct(_float(neutral, 'annualized_return'))}, Sharpe "
        f"{_num(_float(neutral, 'sharpe'))}). However, the current evidence is "
        "insufficient to claim robust or generalizable alpha. In the four-fold "
        "walk-forward exercise, model-selection diagnostics were unfavorable; the "
        f"long-only equal-weight reference had higher risk-adjusted performance "
        f"(Sharpe {_num(_float(equal, 'sharpe'))}); monthly performance deteriorated "
        f"sharply between 2024 ({_num(_float(subperiods['2024'], 'sharpe'))} Sharpe) "
        f"and 2025 ({_num(_float(subperiods['2025'], 'sharpe'))} Sharpe); and "
        "neutralization materially reduced both return and Sharpe, consistent with "
        "material exposure sensitivity."
    )


def _build_markdown(evidence: Evidence, rows: Mapping[str, object]) -> str:
    broader = rows["broader_selected"]
    broader_equal = rows["broader_equal"]
    broader_momentum = rows["broader_momentum"]
    neutral = rows["broader_neutral"]
    small = rows["small_selected"]
    small_equal = rows["small_equal"]
    rebalance = rows["rebalance_10"]
    subperiods = rows["subperiod_10"]
    universe = rows["universe_10"]
    assert all(isinstance(item, Mapping) for item in (broader, broader_equal, broader_momentum, neutral, small, small_equal, universe))
    assert isinstance(rebalance, Mapping)
    assert isinstance(subperiods, Mapping)

    interpretation = _working_interpretation(rows, evidence.walk_forward)
    quality = evidence.summary["data_quality"]
    assert isinstance(quality, Mapping)

    return f"""# Medium-Frequency Equity Signal Research — Stage 8

> **Draft evidence review — pending human approval.** This is not yet a retained finding in `key_notes.md`.

## Working interpretation

{interpretation}

## Decisive statistics

| Test | Annualized return | Sharpe | Key comparison |
|---|---:|---:|---|
| Original 15-stock monthly model, 10 bps | {_pct(_float(small, 'annualized_return'))} | {_num(_float(small, 'sharpe'))} | Equal-weight Sharpe {_num(_float(small_equal, 'sharpe'))} |
| Broader 61-stock monthly model, 10 bps | {_pct(_float(broader, 'annualized_return'))} | {_num(_float(broader, 'sharpe'))} | Equal-weight Sharpe {_num(_float(broader_equal, 'sharpe'))}; momentum Sharpe {_num(_float(broader_momentum, 'sharpe'))} |
| Group-neutral broader model, 10 bps | {_pct(_float(neutral, 'annualized_return'))} | {_num(_float(neutral, 'sharpe'))} | Return and Sharpe both lower than the unneutralized model |

| Walk-forward selection diagnostic | Value |
|---|---:|
| Mean selected test Rank IC | {_num(_float(evidence.walk_forward, 'mean_selected_test_rank_ic'), 4)} |
| Positive test folds | {_ratio_count(_float(evidence.walk_forward, 'positive_test_folds'), _float(evidence.walk_forward, 'n_folds'))} |
| Validation/test Rank-IC correlation | {_num(_float(evidence.walk_forward, 'validation_test_rank_ic_correlation'), 4)} |
| Selected model best or tied | {_ratio_count(_float(evidence.walk_forward, 'selected_model_best_or_tied_folds'), _float(evidence.walk_forward, 'n_folds'))} |

## Implementation and subperiod sensitivity

At 10 bps, the strongest tested rebalance schedule was biweekly ({_pct(_float(rebalance['biweekly'], 'net_annual_return'))}, Sharpe {_num(_float(rebalance['biweekly'], 'net_sharpe'))}), not monthly ({_pct(_float(rebalance['monthly'], 'net_annual_return'))}, Sharpe {_num(_float(rebalance['monthly'], 'net_sharpe'))}). This is an ex-post sensitivity result, not a fresh-holdout selection decision.

The monthly result was concentrated in the earlier sample: 2024 Sharpe {_num(_float(subperiods['2024'], 'sharpe'))} versus 2025 Sharpe {_num(_float(subperiods['2025'], 'sharpe'))}; first-half Sharpe {_num(_float(subperiods['first_half'], 'sharpe'))} versus second-half Sharpe {_num(_float(subperiods['second_half'], 'sharpe'))}.

## Exposure and decision gate

At 10 bps, the broader model had beta {_num(_float(universe, 'beta_to_universe_equal_weight'))} and correlation {_num(_float(universe, 'correlation_to_universe_equal_weight'))} to equal weight. Mega-cap technology accounted for {_pct(_float(rows['mega_cap'], 'average_abs_weight'))} average absolute group weight. Group neutralization reduced annualized return from {_pct(_float(broader, 'annualized_return'))} to {_pct(_float(neutral, 'annualized_return'))}.

- **Do not claim:** robust, general, production-ready alpha.
- **Keep investigating only if:** a fresh holdout, stronger point-in-time data, and cleaner factor/industry controls confirm the signal.
- **Approval status:** pending explicit human review; no durable finding is recorded yet.

## Evidence boundary and limitations

- Frozen source: `real_public_ohlcv`, {int(quality['rows']):,} rows and {int(quality['tickers'])} primary-universe tickers; all 61 Stage 8 requested tickers were available.
- Public OHLCV is not an institutional point-in-time database; the hand-defined universe is not survivorship-free.
- Group labels are coarse proxies rather than a complete risk model.
- Costs omit market impact, borrow, and capacity; portfolio construction is diagnostic.
- Rebalance-frequency and neutralization comparisons are in-sample robustness diagnostics, not independent confirmation.
- Every displayed number is derived from the committed evidence snapshot under `results/evidence/` and verified against `SHA256SUMS`.
"""


def _build_html(evidence: Evidence, rows: Mapping[str, object], markdown: str) -> str:
    quality = evidence.summary["data_quality"]
    assert isinstance(quality, Mapping)
    broader = rows["broader_selected"]
    broader_equal = rows["broader_equal"]
    broader_momentum = rows["broader_momentum"]
    neutral = rows["broader_neutral"]
    small = rows["small_selected"]
    small_equal = rows["small_equal"]
    rebalance = rows["rebalance_10"]
    subperiods = rows["subperiod_10"]
    universe = rows["universe_10"]
    mega_cap = rows["mega_cap"]
    feature_adjusted = rows["feature_adjusted"]
    feature_raw = rows["feature_raw"]
    assert all(isinstance(item, Mapping) for item in (broader, broader_equal, broader_momentum, neutral, small, small_equal, universe, mega_cap, feature_adjusted, feature_raw))
    assert isinstance(rebalance, Mapping)
    assert isinstance(subperiods, Mapping)

    interpretation = _working_interpretation(rows, evidence.walk_forward)

    implementation_chart = _svg_bar_chart(
        "Net annualized return by rebalance frequency at 10 bps",
        [
            Metric("Daily", _float(rebalance["daily"], "net_annual_return")),
            Metric("Weekly", _float(rebalance["weekly"], "net_annual_return")),
            Metric("Biweekly", _float(rebalance["biweekly"], "net_annual_return")),
            Metric("Monthly", _float(rebalance["monthly"], "net_annual_return")),
        ],
        formatter=_pct,
        description=(
            "Biweekly was the strongest tested schedule ex post; daily was negative after costs. "
            "This comparison does not constitute fresh-holdout selection."
        ),
    )

    subperiod_chart = _svg_bar_chart(
        "Monthly strategy Sharpe by subperiod at 10 bps",
        [
            Metric("2024", _float(subperiods["2024"], "sharpe")),
            Metric("2025", _float(subperiods["2025"], "sharpe")),
            Metric("First half", _float(subperiods["first_half"], "sharpe")),
            Metric("Second half", _float(subperiods["second_half"], "sharpe")),
        ],
        formatter=lambda value: _num(value),
        description=(
            "Risk-adjusted performance was concentrated in the earlier subperiod and was near zero "
            "in the later subperiod."
        ),
    )

    comparison_table = _table(
        ("Strategy at 10 bps", "Annualized return", "Sharpe", "Max drawdown"),
        (
            (
                "15-stock monthly model",
                (_pct(_float(small, "annualized_return")), "small-selected-return-10bps"),
                (_num(_float(small, "sharpe")), "small-selected-sharpe-10bps"),
                _pct(_float(small, "max_drawdown")),
            ),
            (
                "15-stock equal weight",
                _pct(_float(small_equal, "annualized_return")),
                (_num(_float(small_equal, "sharpe")), "small-equal-sharpe-10bps"),
                _pct(_float(small_equal, "max_drawdown")),
            ),
            (
                "61-stock monthly model",
                (_pct(_float(broader, "annualized_return")), "broader-selected-return-10bps"),
                (_num(_float(broader, "sharpe")), "broader-selected-sharpe-10bps"),
                _pct(_float(broader, "max_drawdown")),
            ),
            (
                "61-stock simple momentum",
                _pct(_float(broader_momentum, "annualized_return")),
                (_num(_float(broader_momentum, "sharpe")), "broader-momentum-sharpe-10bps"),
                _pct(_float(broader_momentum, "max_drawdown")),
            ),
            (
                "61-stock equal weight",
                _pct(_float(broader_equal, "annualized_return")),
                (_num(_float(broader_equal, "sharpe")), "broader-equal-sharpe-10bps"),
                _pct(_float(broader_equal, "max_drawdown")),
            ),
        ),
    )

    neutral_table = _table(
        ("Broader-universe construction at 10 bps", "Return", "Sharpe", "Beta to equal weight", "Mega-cap-tech abs. weight"),
        (
            (
                "Selected model",
                _pct(_float(broader, "annualized_return")),
                _num(_float(broader, "sharpe")),
                (_num(_float(universe, "beta_to_universe_equal_weight")), "broader-beta-10bps"),
                (_pct(_float(mega_cap, "average_abs_weight")), "mega-cap-abs-weight"),
            ),
            (
                "Group-neutral selected model",
                (_pct(_float(neutral, "annualized_return")), "group-neutral-return-10bps"),
                (_num(_float(neutral, "sharpe")), "group-neutral-sharpe-10bps"),
                _num(_float(neutral, "beta_to_universe_equal_weight")),
                _pct(_float(neutral, "mega_cap_tech_average_abs_weight")),
            ),
            (
                "Equal weight",
                _pct(_float(broader_equal, "annualized_return")),
                _num(_float(broader_equal, "sharpe")),
                _num(_float(broader_equal, "beta_to_universe_equal_weight")),
                "0.00%",
            ),
        ),
    )

    walk_table = _table(
        ("Walk-forward diagnostic", "Value", "Interpretation"),
        (
            (
                "Mean selected test Rank IC",
                (_num(_float(evidence.walk_forward, "mean_selected_test_rank_ic"), 4), "walk-mean-test-rank-ic"),
                "Small positive average",
            ),
            (
                "Positive test folds",
                (_ratio_count(_float(evidence.walk_forward, "positive_test_folds"), _float(evidence.walk_forward, "n_folds")), "walk-positive-folds"),
                "One fold remained negative",
            ),
            (
                "Validation/test Rank-IC correlation",
                (_num(_float(evidence.walk_forward, "validation_test_rank_ic_correlation"), 4), "walk-validation-test-correlation"),
                "Adverse four-fold diagnostic; too few folds for a stable correlation estimate",
            ),
            (
                "Selected model best or tied",
                (_ratio_count(_float(evidence.walk_forward, "selected_model_best_or_tied_folds"), _float(evidence.walk_forward, "n_folds")), "walk-selected-best-rate"),
                "Selection rule rarely chose the ex-post best model",
            ),
        ),
    )

    feature_table = _table(
        ("Feature family", "Mean test Rank IC", "Positive folds", "Validation/test correlation"),
        (
            (
                "Volatility-adjusted price action",
                _num(_float(feature_adjusted, "mean_test_rank_ic"), 4),
                _ratio_count(_float(feature_adjusted, "positive_test_folds"), _float(feature_adjusted, "n_folds")),
                _num(_float(feature_adjusted, "validation_test_rank_ic_correlation"), 3),
            ),
            (
                "Raw price/volume",
                _num(_float(feature_raw, "mean_test_rank_ic"), 4),
                _ratio_count(_float(feature_raw, "positive_test_folds"), _float(feature_raw, "n_folds")),
                _num(_float(feature_raw, "validation_test_rank_ic_correlation"), 3),
            ),
        ),
    )

    config_hash = sha256(CONFIG_PATH.read_bytes()).hexdigest()
    notes_hash = sha256(KEY_NOTES_PATH.read_bytes()).hexdigest()
    markdown_hash = sha256(markdown.encode("utf-8")).hexdigest()
    builder_hash = sha256(Path(__file__).read_bytes()).hexdigest()

    return f"""<!doctype html>
<html lang="en" data-approval-status="pending">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Draft Stage 8 evidence review generated from frozen real-data outputs">
<title>Medium-Frequency Equity Signal Research — Stage 8 Evidence Review</title>
<style>
:root {{ color-scheme: light; --ink:#172033; --muted:#5e6a7d; --line:#d9e0ea; --paper:#fff; --canvas:#f3f6fa; --accent:#174ea6; --accent2:#3977d5; --warn:#8a4b08; --warn-soft:#fff4df; --bad:#a33a3a; --good:#1f6f4a; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--canvas); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; line-height:1.52; }}
.shell {{ max-width:1040px; margin:0 auto; padding:24px 18px 54px; }}
.hero {{ background:linear-gradient(135deg,#132a4f,#174ea6); color:#fff; border-radius:16px; padding:28px 32px; box-shadow:0 16px 44px rgba(19,42,79,.16); }}
.eyebrow {{ text-transform:uppercase; letter-spacing:.13em; font-size:.74rem; opacity:.85; }}
.hero h1 {{ margin:7px 0 9px; font-size:clamp(1.9rem,5vw,3rem); line-height:1.08; }}
.hero p {{ margin:0; max-width:850px; }}
.badge {{ display:inline-block; margin-top:16px; padding:7px 11px; border-radius:999px; background:var(--warn-soft); color:#6d3b06; font-weight:700; font-size:.88rem; }}
.cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-top:18px; }}
.card {{ border:1px solid rgba(255,255,255,.25); background:rgba(255,255,255,.1); border-radius:10px; padding:12px 13px; }}
.card b {{ display:block; font-size:1.15rem; }} .card span {{ font-size:.82rem; opacity:.9; }}
.report {{ margin-top:22px; background:var(--paper); border:1px solid var(--line); border-radius:14px; padding:30px clamp(20px,5vw,48px); box-shadow:0 8px 26px rgba(23,32,51,.05); }}
h2 {{ margin:1.75em 0 .65em; border-top:1px solid var(--line); padding-top:1.05em; font-size:1.38rem; }} h2:first-child {{ margin-top:0; border-top:0; padding-top:0; }}
p {{ margin:.65em 0; }} ul {{ padding-left:1.25em; }} li {{ margin:.3em 0; }}
.callout {{ border-left:5px solid var(--warn); background:var(--warn-soft); padding:14px 16px; font-weight:620; color:#563006; }}
.table-wrap {{ overflow-x:auto; margin:.85em 0 1.15em; }} table {{ border-collapse:collapse; width:100%; font-size:.91rem; }} th,td {{ border:1px solid var(--line); padding:8px 10px; text-align:left; vertical-align:top; }} th {{ background:#eef3fa; }}
.chart {{ margin:18px 0 22px; border:1px solid var(--line); border-radius:12px; padding:14px; background:#fbfcfe; }} .chart svg {{ display:block; width:100%; height:auto; }} .chart .zero {{ stroke:#8b95a5; stroke-width:1; stroke-dasharray:4 4; }} .chart .bar.positive {{ fill:var(--accent2); }} .chart .bar.negative {{ fill:var(--bad); }} .chart .label {{ font-size:14px; fill:var(--ink); }} .chart .value {{ font-size:13px; font-weight:700; fill:var(--ink); }} figcaption {{ color:var(--muted); font-size:.86rem; margin-top:8px; }}
.provenance {{ margin-top:24px; border-top:1px solid var(--line); padding-top:16px; color:var(--muted); font-size:.82rem; }} .hashes {{ display:grid; gap:4px; margin-top:8px; }} code {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; background:#eef2f7; border-radius:5px; padding:.1em .32em; overflow-wrap:anywhere; }}
@media(max-width:760px) {{ .cards {{ grid-template-columns:1fr 1fr; }} .shell {{ padding:12px 8px 36px; }} .hero {{ padding:22px 18px; }} .report {{ padding:22px 16px; }} }}
@media print {{ body {{ background:#fff; }} .shell {{ max-width:none; padding:0; }} .hero {{ background:#fff; color:#000; box-shadow:none; border:1px solid #bbb; }} .report {{ border:0; box-shadow:none; padding:0; }} }}
</style>
</head>
<body>
<div class="shell">
<header class="hero">
  <div class="eyebrow">Stage 8 · frozen real-data evidence</div>
  <h1>Medium-Frequency Equity Signal Research</h1>
  <p>A concise evidence review built directly from committed CSV/JSON outputs. It is deliberately marked pending until the human approves or amends the interpretation.</p>
  <div class="badge">Pending human approval — not a retained finding</div>
  <div class="cards" aria-label="Key evidence">
    <div class="card"><b data-metric="broader-selected-return-card">{_pct(_float(broader, 'annualized_return'))}</b><span>Broader model return · 10 bps</span></div>
    <div class="card"><b data-metric="broader-selected-sharpe-card">{_num(_float(broader, 'sharpe'))}</b><span>Broader model Sharpe · 10 bps</span></div>
    <div class="card"><b data-metric="group-neutral-return-card">{_pct(_float(neutral, 'annualized_return'))}</b><span>Group-neutral return · 10 bps</span></div>
    <div class="card"><b data-metric="walk-selected-best-card">{_ratio_count(_float(evidence.walk_forward, 'selected_model_best_or_tied_folds'), _float(evidence.walk_forward, 'n_folds'))}</b><span>Selected model best/tied folds</span></div>
  </div>
</header>
<main class="report">
<h2>Working interpretation</h2>
<p class="callout">{escape(interpretation)}</p>

<h2>After-cost performance and benchmarks</h2>
{comparison_table}
<p>The broader model had higher annualized return than equal weight and simple momentum, but equal weight had the highest Sharpe and simple momentum had a nearly identical Sharpe. Benchmark-relative evidence is therefore mixed rather than uniformly strong or weak.</p>\n<p><em>Equal weight is a long-only reference rather than a like-for-like long-short benchmark.</em></p>
{neutral_table}
<p>Neutralization reduced beta and mega-cap-technology weight, but it also reduced annualized return and Sharpe. The reduction is consistent with material exposure sensitivity; the table does not prove that all performance is exposure-driven.</p>

<h2>Implementation sensitivity</h2>
{implementation_chart}
<p>Biweekly was the strongest tested schedule at 10 bps, while daily trading was negative after costs. Because the frequency comparison uses the same sample, the biweekly result should be treated as a hypothesis for a fresh holdout—not as a validated implementation choice.</p>

<h2>Selection and temporal stability</h2>
{walk_table}
{feature_table}
{subperiod_chart}
<p>The adverse validation/test diagnostics and sharp deterioration from 2024 to 2025 are the main reasons not to promote the sampled positive backtest into a robust or generalizable alpha claim.</p>

<h2>Decision gate and limitations</h2>
<ul>
  <li><strong>Do not claim:</strong> robust, general, or production-ready alpha.</li>
  <li><strong>Approval status:</strong> no durable Stage 8 finding is recorded in <code>key_notes.md</code>.</li>
  <li><strong>Next acceptable gate:</strong> fresh holdout evidence, stronger point-in-time data, and cleaner factor/industry controls.</li>
  <li>Public OHLCV is not an institutional point-in-time source; the hand-defined universe is not survivorship-free.</li>
  <li>Group mapping is coarse, and costs omit market impact, borrow, and capacity.</li>
  <li>Rebalance and neutralization comparisons are in-sample robustness diagnostics.</li>
</ul>

<footer class="provenance">
  <p><strong>Evidence contract.</strong> The builder verifies <code>SHA256SUMS</code>, requires <code>data_mode=real_public_ohlcv</code>, and fails if any required evidence file is missing, empty, synthetic, or modified.</p>
  <p>Snapshot: {int(quality['rows']):,} rows, {int(quality['tickers'])} primary-universe tickers, and {int(round(_float(universe, 'num_available_tickers')))} available Stage 8 tickers. Displayed statistics are generated from <code>projects/medium_frequency_ohlcv/results/evidence/</code>.</p>
  <div class="hashes">
    <div>Evidence manifest SHA-256: <code>{evidence.manifest_hash}</code></div>
    <div>Config SHA-256: <code>{config_hash}</code></div>
    <div>Generated Markdown SHA-256: <code>{markdown_hash}</code></div>
    <div>Key-notes SHA-256: <code>{notes_hash}</code></div>
    <div>Builder SHA-256: <code>{builder_hash}</code></div>
  </div>
</footer>
</main>
</div>
</body>
</html>
"""


def main() -> None:
    evidence = _load_evidence()
    rows = _selected_rows(evidence)
    markdown = _build_markdown(evidence, rows)
    document = _build_html(evidence, rows, markdown)

    MARKDOWN_PATH.write_text(markdown, encoding="utf-8")
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(document, encoding="utf-8")
    print(f"Wrote {MARKDOWN_PATH.relative_to(PROJECT_DIR.parents[1])}")
    print(f"Wrote {HTML_PATH.relative_to(PROJECT_DIR.parents[1])}")


if __name__ == "__main__":
    main()
