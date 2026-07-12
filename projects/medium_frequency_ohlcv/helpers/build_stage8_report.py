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
    notes_headings = _collect_headings(key_notes.splitlines())
    notes_body = _render_markdown(key_notes, notes_headings)
    source_hash = sha256(markdown.encode("utf-8")).hexdigest()
    config_hash = sha256(config.encode("utf-8")).hexdigest()
    notes_hash = sha256(key_notes.encode("utf-8")).hexdigest()
    toc_entries = [heading for heading in headings if heading.level in {2, 3}]
    toc = "\n".join(
        f'<li class="level-{heading.level}"><a href="#{heading.anchor}">{_inline(heading.text)}</a></li>'
        for heading in toc_entries
    )
    toc += (
        '<li class="level-2"><a href="#appendix-a-exact-run-config">Appendix A: exact run config</a></li>'
        '<li class="level-2"><a href="#appendix-b-approved-decisions">Appendix B: approved decisions</a></li>'
        '<li class="level-2"><a href="#appendix-c-artifact-provenance">Appendix C: artifact provenance</a></li>'
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Stage 8 medium-frequency equity signal research case study">
<title>Medium-Frequency Equity Signal Research — Stage 8 Case Study</title>
<style>
:root {{
  color-scheme: light;
  --ink: #172033;
  --muted: #5e6a7d;
  --line: #d9e0ea;
  --paper: #ffffff;
  --canvas: #f3f6fa;
  --accent: #174ea6;
  --accent-soft: #e8f0fe;
  --warning: #8a4b08;
  --warning-soft: #fff4df;
  --good: #17623b;
  --good-soft: #e6f4ea;
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{
  margin: 0;
  background: var(--canvas);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.62;
}}
a {{ color: var(--accent); }}
.shell {{ max-width: 1180px; margin: 0 auto; padding: 32px 24px 72px; }}
.hero {{
  background: linear-gradient(135deg, #132a4f, #174ea6);
  color: white;
  border-radius: 18px;
  padding: 34px 38px;
  box-shadow: 0 18px 50px rgba(19, 42, 79, .18);
}}
.hero .eyebrow {{ text-transform: uppercase; letter-spacing: .14em; font-size: .76rem; opacity: .82; }}
.hero h1 {{ margin: 8px 0 12px; font-size: clamp(2rem, 5vw, 3.4rem); line-height: 1.08; }}
.hero p {{ margin: 0; max-width: 850px; font-size: 1.06rem; opacity: .94; }}
.verdict-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 20px 0 0; }}
.verdict-card {{ border: 1px solid rgba(255,255,255,.28); background: rgba(255,255,255,.1); border-radius: 12px; padding: 14px 16px; }}
.verdict-card b {{ display: block; margin-bottom: 3px; }}
.layout {{ display: grid; grid-template-columns: 260px minmax(0, 1fr); gap: 28px; margin-top: 28px; align-items: start; }}
.toc {{ position: sticky; top: 20px; background: var(--paper); border: 1px solid var(--line); border-radius: 14px; padding: 18px; max-height: calc(100vh - 40px); overflow: auto; }}
.toc h2 {{ font-size: .82rem; text-transform: uppercase; letter-spacing: .1em; color: var(--muted); margin: 0 0 10px; }}
.toc ol {{ margin: 0; padding: 0; list-style: none; }}
.toc li {{ margin: 5px 0; line-height: 1.3; }}
.toc li.level-3 {{ padding-left: 13px; font-size: .9rem; }}
.toc a {{ color: var(--ink); text-decoration: none; }}
.toc a:hover {{ color: var(--accent); text-decoration: underline; }}
.report {{ background: var(--paper); border: 1px solid var(--line); border-radius: 14px; padding: 34px clamp(22px, 5vw, 58px); box-shadow: 0 10px 30px rgba(23,32,51,.05); min-width: 0; }}
h1, h2, h3, h4 {{ line-height: 1.24; scroll-margin-top: 20px; }}
.report > h1:first-child {{ display: none; }}
h2 {{ margin-top: 2.2em; padding-top: .35em; border-top: 1px solid var(--line); font-size: 1.55rem; }}
h3 {{ margin-top: 1.65em; font-size: 1.18rem; }}
h4 {{ margin-top: 1.4em; }}
.anchor {{ opacity: 0; margin-left: .4em; text-decoration: none; font-weight: 400; }}
h2:hover .anchor, h3:hover .anchor, h4:hover .anchor {{ opacity: .55; }}
p {{ margin: .75em 0; }}
ul, ol {{ padding-left: 1.35em; }}
li {{ margin: .35em 0; }}
blockquote {{
  margin: 1.25em 0;
  padding: 16px 18px;
  border-left: 5px solid var(--warning);
  background: var(--warning-soft);
  color: #4f3316;
  font-size: 1.04rem;
}}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: #eef2f7; border-radius: 5px; padding: .12em .35em; font-size: .9em; }}
pre {{ overflow-x: auto; background: #111827; color: #e5e7eb; padding: 18px; border-radius: 10px; }}
pre code {{ background: transparent; padding: 0; color: inherit; }}
.table-wrap {{ overflow-x: auto; margin: 1.2em 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: .94rem; }}
th, td {{ border: 1px solid var(--line); padding: 9px 11px; text-align: left; vertical-align: top; }}
th {{ background: #eef3fa; }}
.evidence-boundary {{ margin: 0 0 24px; border: 1px solid #e6bd77; border-radius: 12px; padding: 16px 18px; background: var(--warning-soft); color: #4f3316; }}
.evidence-boundary b {{ display: block; margin-bottom: 4px; }}
.appendix {{ margin-top: 2.2em; }}
.appendix .notes > h1 {{ font-size: 1.25rem; margin-top: 1.2em; }}
.provenance {{ margin-top: 26px; border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px; background: #fafbfd; color: var(--muted); font-size: .9rem; }}
.provenance b {{ color: var(--ink); }}
@media (max-width: 880px) {{
  .verdict-grid {{ grid-template-columns: 1fr; }}
  .layout {{ grid-template-columns: 1fr; }}
  .toc {{ position: static; max-height: none; }}
  .shell {{ padding: 18px 12px 44px; }}
  .hero {{ padding: 26px 22px; }}
  .report {{ padding: 24px 20px; }}
}}
@media print {{
  body {{ background: white; }}
  .shell {{ max-width: none; padding: 0; }}
  .hero {{ background: white; color: black; box-shadow: none; border: 1px solid #bbb; }}
  .toc {{ display: none; }}
  .layout {{ display: block; margin-top: 16px; }}
  .report {{ border: 0; box-shadow: none; padding: 0; }}
  a {{ color: black; text-decoration: none; }}
}}
</style>
</head>
<body>
<div class="shell">
  <header class="hero">
    <div class="eyebrow">Kept research finding · Stage 8</div>
    <h1>Medium-Frequency Equity Signal Research</h1>
    <p>A reviewer-ready record of the hypothesis, leakage controls, chronological tests,
    implementation stress, baseline comparisons, negative evidence, and the decision that
    follows.</p>
    <div class="verdict-grid">
      <div class="verdict-card"><b>Verdict</b>No robust evidence of a general OHLCV-only medium-frequency alpha.</div>
      <div class="verdict-card"><b>Why it is kept</b>The broader-universe and baseline tests falsified the stronger claim.</div>
      <div class="verdict-card"><b>Next gate</b>Better point-in-time data or a genuinely new economic mechanism.</div>
    </div>
  </header>
  <div class="layout">
    <nav class="toc" aria-label="Report contents">
      <h2>Contents</h2>
      <ol>{toc}</ol>
    </nav>
    <main class="report">
      <aside class="evidence-boundary">
        <b>Migration evidence boundary</b>
        The pre-adaptation repository committed the qualitative Stage 8 interpretation
        but not the generated Stage 8 metric tables in <code>outputs/</code>. This
        artifact preserves the committed narrative, exact config, and approved decisions;
        it does not reconstruct unavailable values.
      </aside>
      {body}
      <section class="appendix">
        <h2 id="appendix-a-exact-run-config">Appendix A: exact run config<a class="anchor" href="#appendix-a-exact-run-config">#</a></h2>
        <p>The committed canonical config is embedded verbatim below.</p>
        <pre data-language="yaml"><code>{escape(config)}</code></pre>
        <h2 id="appendix-b-approved-decisions">Appendix B: approved decisions<a class="anchor" href="#appendix-b-approved-decisions">#</a></h2>
        <div class="notes">{notes_body}</div>
        <h2 id="appendix-c-artifact-provenance">Appendix C: artifact provenance<a class="anchor" href="#appendix-c-artifact-provenance">#</a></h2>
        <div class="table-wrap"><table><thead><tr><th>Committed source</th><th>SHA-256</th></tr></thead><tbody>
          <tr><td><code>projects/medium_frequency_ohlcv/research_report.md</code></td><td><code>{source_hash}</code></td></tr>
          <tr><td><code>projects/medium_frequency_ohlcv/configs/default.yaml</code></td><td><code>{config_hash}</code></td></tr>
          <tr><td><code>projects/medium_frequency_ohlcv/key_notes.md</code></td><td><code>{notes_hash}</code></td></tr>
        </tbody></table></div>
      </section>
      <aside class="provenance">
        <b>Artifact contract.</b> This file is generated deterministically by
        <code>projects/medium_frequency_ohlcv/helpers/build_stage8_report.py</code>.
        It contains inline CSS and embedded committed evidence, with no remote scripts,
        fonts, stylesheets, images, or data dependencies.
      </aside>
    </main>
  </div>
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
