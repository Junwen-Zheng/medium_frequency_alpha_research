#!/usr/bin/env python3
"""Build the committed Stage 8 case study as one self-contained HTML file.

The builder intentionally uses only the Python standard library. It reads the committed
Markdown source next to this project and writes a deterministic reviewer artifact with
inline CSS and no remote assets.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from hashlib import sha256
from pathlib import Path
import re
from typing import Iterable


PROJECT_DIR = Path(__file__).resolve().parents[1]
SOURCE_PATH = PROJECT_DIR / "research_report.md"
CONFIG_PATH = PROJECT_DIR / "configs" / "default.yaml"
KEY_NOTES_PATH = PROJECT_DIR / "key_notes.md"
OUTPUT_PATH = PROJECT_DIR / "results" / "stage8_research_case_study.html"


@dataclass(frozen=True)
class Heading:
    level: int
    text: str
    anchor: str


def _slugify(value: str, used: set[str]) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "section"
    candidate = slug
    suffix = 2
    while candidate in used:
        candidate = f"{slug}-{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _inline(text: str) -> str:
    """Render the small inline-Markdown subset used by the committed report."""
    code_tokens: list[str] = []

    def hold_code(match: re.Match[str]) -> str:
        token = f"\x00CODE{len(code_tokens)}\x00"
        code_tokens.append(f"<code>{escape(match.group(1))}</code>")
        return token

    held = re.sub(r"`([^`]+)`", hold_code, text)
    rendered = escape(held)
    rendered = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", rendered)
    rendered = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", rendered)

    for index, code in enumerate(code_tokens):
        rendered = rendered.replace(escape(f"\x00CODE{index}\x00"), code)
    return rendered


def _is_table_separator(line: str) -> bool:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def _table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _collect_headings(lines: Iterable[str]) -> list[Heading]:
    headings: list[Heading] = []
    used: set[str] = set()
    for line in lines:
        match = re.match(r"^(#{1,4})\s+(.+?)\s*$", line)
        if match:
            text = match.group(2)
            headings.append(Heading(len(match.group(1)), text, _slugify(text, used)))
    return headings


def _render_markdown(markdown: str, headings: list[Heading]) -> str:
    lines = markdown.splitlines()
    output: list[str] = []
    heading_index = 0
    index = 0

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        if stripped.startswith("```"):
            language = stripped[3:].strip()
            code_lines: list[str] = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            index += 1
            language_attr = f' data-language="{escape(language)}"' if language else ""
            output.append(
                f"<pre{language_attr}><code>{escape(chr(10).join(code_lines))}</code></pre>"
            )
            continue

        heading_match = re.match(r"^(#{1,4})\s+(.+?)\s*$", line)
        if heading_match:
            heading = headings[heading_index]
            heading_index += 1
            level = heading.level
            output.append(
                f'<h{level} id="{heading.anchor}">{_inline(heading.text)}'
                f'<a class="anchor" href="#{heading.anchor}" aria-label="Link to section">#</a>'
                f"</h{level}>"
            )
            index += 1
            continue

        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote_lines.append(lines[index].strip()[1:].strip())
                index += 1
            output.append(f"<blockquote>{_inline(' '.join(quote_lines))}</blockquote>")
            continue

        if re.match(r"^[-*]\s+", stripped):
            items: list[str] = []
            while index < len(lines) and re.match(r"^\s*[-*]\s+", lines[index]):
                item = re.sub(r"^\s*[-*]\s+", "", lines[index]).strip()
                items.append(f"<li>{_inline(item)}</li>")
                index += 1
            output.append("<ul>" + "".join(items) + "</ul>")
            continue

        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while index < len(lines) and re.match(r"^\s*\d+\.\s+", lines[index]):
                item = re.sub(r"^\s*\d+\.\s+", "", lines[index]).strip()
                items.append(f"<li>{_inline(item)}</li>")
                index += 1
            output.append("<ol>" + "".join(items) + "</ol>")
            continue

        if "|" in line and index + 1 < len(lines) and _is_table_separator(lines[index + 1]):
            headers = _table_cells(line)
            index += 2
            rows: list[list[str]] = []
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                rows.append(_table_cells(lines[index]))
                index += 1
            table = ["<div class=\"table-wrap\"><table><thead><tr>"]
            table.extend(f"<th>{_inline(cell)}</th>" for cell in headers)
            table.append("</tr></thead><tbody>")
            for row in rows:
                table.append("<tr>")
                padded = row + [""] * max(0, len(headers) - len(row))
                table.extend(f"<td>{_inline(cell)}</td>" for cell in padded[: len(headers)])
                table.append("</tr>")
            table.append("</tbody></table></div>")
            output.append("".join(table))
            continue

        paragraph_lines = [stripped]
        index += 1
        while index < len(lines):
            candidate = lines[index].strip()
            if not candidate:
                break
            if (
                candidate.startswith("#")
                or candidate.startswith(">")
                or candidate.startswith("```")
                or re.match(r"^[-*]\s+", candidate)
                or re.match(r"^\d+\.\s+", candidate)
                or ("|" in candidate and index + 1 < len(lines) and _is_table_separator(lines[index + 1]))
            ):
                break
            paragraph_lines.append(candidate)
            index += 1
        output.append(f"<p>{_inline(' '.join(paragraph_lines))}</p>")

    return "\n".join(output)


def _build_document(markdown: str, config: str, key_notes: str) -> str:
    headings = _collect_headings(markdown.splitlines())
    body = _render_markdown(markdown, headings)
    source_hash = sha256(markdown.encode("utf-8")).hexdigest()
    config_hash = sha256(config.encode("utf-8")).hexdigest()
    notes_hash = sha256(key_notes.encode("utf-8")).hexdigest()

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Concise Stage 8 medium-frequency equity signal research finding">
<title>Medium-Frequency Equity Signal Research — Stage 8</title>
<style>
:root {{
  color-scheme: light;
  --ink: #172033;
  --muted: #5e6a7d;
  --line: #d9e0ea;
  --paper: #ffffff;
  --canvas: #f3f6fa;
  --accent: #174ea6;
  --warning: #8a4b08;
  --warning-soft: #fff4df;
  --good: #17623b;
  --good-soft: #e6f4ea;
  --weak: #8a4b08;
  --weak-soft: #fff4df;
  --bad: #9c2f2f;
  --bad-soft: #fdecec;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--canvas);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.55;
}}
a {{ color: var(--accent); }}
.shell {{ max-width: 980px; margin: 0 auto; padding: 28px 20px 56px; }}
.hero {{
  background: linear-gradient(135deg, #132a4f, #174ea6);
  color: white;
  border-radius: 16px;
  padding: 28px 32px;
  box-shadow: 0 16px 44px rgba(19, 42, 79, .16);
}}
.hero .eyebrow {{ text-transform: uppercase; letter-spacing: .13em; font-size: .74rem; opacity: .82; }}
.hero h1 {{ margin: 7px 0 9px; font-size: clamp(1.9rem, 5vw, 3rem); line-height: 1.08; }}
.hero p {{ margin: 0; max-width: 760px; opacity: .94; }}
.evidence-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 18px; }}
.evidence-step {{ border-radius: 10px; padding: 12px 13px; border: 1px solid rgba(255,255,255,.25); background: rgba(255,255,255,.1); }}
.evidence-step b {{ display: block; margin-bottom: 2px; }}
.evidence-step span {{ font-size: .86rem; opacity: .9; }}
.report {{ margin-top: 22px; background: var(--paper); border: 1px solid var(--line); border-radius: 14px; padding: 30px clamp(20px, 5vw, 48px); box-shadow: 0 8px 26px rgba(23,32,51,.05); }}
.report > h1:first-child {{ display: none; }}
h1, h2, h3 {{ line-height: 1.24; }}
h2 {{ margin: 1.8em 0 .55em; padding-top: .25em; border-top: 1px solid var(--line); font-size: 1.38rem; }}
h2:first-of-type {{ margin-top: 0; border-top: 0; padding-top: 0; }}
.anchor {{ opacity: 0; margin-left: .35em; text-decoration: none; font-weight: 400; }}
h2:hover .anchor, h3:hover .anchor {{ opacity: .5; }}
p {{ margin: .65em 0; }}
ul, ol {{ padding-left: 1.25em; }}
li {{ margin: .3em 0; }}
blockquote {{ margin: .9em 0; padding: 14px 16px; border-left: 5px solid var(--bad); background: var(--bad-soft); color: #612323; font-size: 1.05rem; font-weight: 650; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: #eef2f7; border-radius: 5px; padding: .1em .32em; font-size: .9em; }}
.table-wrap {{ overflow-x: auto; margin: .85em 0 1.15em; }}
table {{ border-collapse: collapse; width: 100%; font-size: .92rem; }}
th, td {{ border: 1px solid var(--line); padding: 8px 10px; text-align: left; vertical-align: top; }}
th {{ background: #eef3fa; }}
.provenance {{ margin-top: 24px; border-top: 1px solid var(--line); padding-top: 16px; color: var(--muted); font-size: .84rem; }}
.provenance p {{ margin: .35em 0; }}
.hashes {{ display: grid; gap: 4px; margin-top: 8px; }}
.hashes code {{ overflow-wrap: anywhere; }}
@media (max-width: 720px) {{
  .evidence-strip {{ grid-template-columns: 1fr 1fr; }}
  .shell {{ padding: 14px 10px 36px; }}
  .hero {{ padding: 23px 19px; }}
  .report {{ padding: 23px 18px; }}
}}
@media print {{
  body {{ background: white; }}
  .shell {{ max-width: none; padding: 0; }}
  .hero {{ background: white; color: black; box-shadow: none; border: 1px solid #bbb; }}
  .report {{ border: 0; box-shadow: none; padding: 0; }}
  a {{ color: black; text-decoration: none; }}
}}
</style>
</head>
<body>
<div class="shell">
  <header class="hero">
    <div class="eyebrow">Kept negative finding · Stage 8</div>
    <h1>Medium-Frequency Equity Signal Research</h1>
    <p>A compact reviewer record of the decisive tests, what weakened, and the research decision.</p>
    <div class="evidence-strip" aria-label="Research evidence progression">
      <div class="evidence-step"><b>Correctness</b><span>Leakage and data-mode controls passed</span></div>
      <div class="evidence-step"><b>Stability</b><span>Walk-forward evidence mixed</span></div>
      <div class="evidence-step"><b>Implementation</b><span>Monthly profile most credible</span></div>
      <div class="evidence-step"><b>Robustness</b><span>Broad alpha claim rejected</span></div>
    </div>
  </header>
  <main class="report">
    {body}
    <footer class="provenance">
      <p><strong>Artifact contract.</strong> Deterministically generated with inline CSS and no remote assets. Full config and durable decision notes remain in the committed project files rather than being duplicated here.</p>
      <p>Sources: <code>projects/medium_frequency_ohlcv/research_report.md</code>, <code>projects/medium_frequency_ohlcv/configs/default.yaml</code>, and <code>projects/medium_frequency_ohlcv/key_notes.md</code>.</p>
      <div class="hashes">
        <div>Report source SHA-256: <code>{source_hash}</code></div>
        <div>Config SHA-256: <code>{config_hash}</code></div>
        <div>Key notes SHA-256: <code>{notes_hash}</code></div>
      </div>
    </footer>
  </main>
</div>
</body>
</html>
"""


def main() -> None:
    markdown = SOURCE_PATH.read_text(encoding="utf-8")
    config = CONFIG_PATH.read_text(encoding="utf-8")
    key_notes = KEY_NOTES_PATH.read_text(encoding="utf-8")
    document = _build_document(markdown, config, key_notes)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(document, encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH.relative_to(PROJECT_DIR.parents[1])}")


if __name__ == "__main__":
    main()
