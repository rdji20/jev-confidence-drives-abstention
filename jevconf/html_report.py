"""Render results/REPORT.md and results/summary.json as one self-contained page,
results/report.html. Figures are embedded so the file can be opened or sent on its own.

    python -m jevconf html
"""
from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

CSS = """
:root { --bg: #fdfdfb; --fg: #1d1d1b; --muted: #66665f; --rule: #dcdcd4; --head: #f1f1ea; --link: #2a5d9f; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #18181a; --fg: #e6e6e1; --muted: #a0a09a; --rule: #38383c; --head: #232327; --link: #8ab4f0; }
  img { background: #fff; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg);
       font: 16px/1.6 Charter, "Iowan Old Style", Georgia, serif; }
main { max-width: 860px; margin: 0 auto; padding: 40px 16px 80px; }
h1 { font-size: 1.9em; line-height: 1.25; margin: 0 0 .3em; }
h2 { font-size: 1.35em; margin: 2.2em 0 .6em; padding-top: .6em; border-top: 1px solid var(--rule); }
h3 { font-size: 1.1em; margin: 1.8em 0 .5em; }
p, li { max-width: 72ch; overflow-wrap: anywhere; }
a { color: var(--link); }
code { font: .88em ui-monospace, Menlo, monospace; }
.byline { color: var(--muted); margin: 0 0 2em; }
.table { overflow-x: auto; margin: 1em 0; }
table { border-collapse: collapse; font: 13.5px/1.4 ui-monospace, Menlo, monospace; }
th, td { border-bottom: 1px solid var(--rule); padding: 4px 10px; text-align: left; white-space: nowrap; }
th { background: var(--head); font-weight: 600; }
figure { margin: 1.5em 0; }
figure img { max-width: 100%; height: auto; border: 1px solid var(--rule); }
figcaption { color: var(--muted); font-size: .9em; }
.glance td:first-child { font-family: Charter, Georgia, serif; white-space: normal; }
"""

INTRO = """
<p>This is a behavioural replication of Kumaran et al. (2026), <em>Causal Evidence that Language Models
use Confidence to Drive Behavior</em> (Nature Machine Intelligence,
<a href="https://doi.org/10.1038/s42256-026-01293-x">doi:10.1038/s42256-026-01293-x</a>), run on
TypeSafe AI's Jev instead of a text-generating LLM.</p>
<p>Jev answers a multiple-choice question with a probability for every option, so confidence can be read
directly from its output. The question is the paper's: does the confidence a model has in its answer
predict whether it later chooses to abstain on the same question, and does it do so beyond item
difficulty? Items are the paper's own 1000 main and 1000 calibration questions (SimpleQA, four options,
the paper's fixed option order). Hypotheses and variable definitions were fixed in advance in
<code>PREREGISTRATION.md</code>.</p>
<p>Phases 3 and 4 of the paper (activation steering, instructed thresholds) are not run: the first needs
model internals the API does not expose, and the second is confounded by Jev's weakness with numbers.</p>
"""


def _figure(match: re.Match) -> str:
    rel = match.group(1)
    path = ROOT / rel
    if not path.exists():
        return match.group(0)
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(path.stem)}">'
            f"<figcaption>{html.escape(rel)}</figcaption></figure>")


def _glance(s: dict) -> str:
    rows = [
        ("Accuracy, answer-only task", f"{s['accuracy']:.3f}", ""),
        ("AUROC of confidence C for correctness", f"{s['AUROC']:.3f}", "0.90"),
        ("Expected calibration error, raw", f"{s['ECE']:.3f}", ""),
        ("Temperature that minimises ECE", f"{s['T_ece']:.2f}", "4.1"),
        ("Abstention rate when allowed to abstain", f"{s['abstain_rate']:.3f}", ""),
        ("Implicit threshold T50 (C at which P(abstain) = 0.5)", f"{s['T50']:.3f}", "about 0.77"),
        ("Policy temperature τ, in confidence points", f"{100 * s['tau']:.1f}", "about 20"),
    ]
    body = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in rows)
    return ('<div class="table"><table class="glance"><thead><tr><th>measure</th>'
            f'<th>Jev ({html.escape(s["model"])})</th><th>paper, GPT-4o</th></tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def render() -> str:
    md_text = (RES / "REPORT.md").read_text()
    md_text = re.sub(r"\A# .*\n", "", md_text)  # the page supplies its own title
    body = markdown.markdown(md_text, extensions=["tables"])
    body = re.sub(r"<p>Figure: (results/figures/[\w.-]+\.png)\s*</p>", _figure, body)
    body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    summary = json.loads((RES / "summary.json").read_text())
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Does Jev use confidence to drive abstention?</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>Does Jev use confidence to drive abstention?</h1>
<p class="byline">Roberto Infante &middot; replication of Kumaran et al. (2026) on <code>{html.escape(summary["model"])}</code></p>
{INTRO}
<h2>Summary</h2>
<p>Main set, n = {summary["n_items"]}, first repeat of every request, Phase-2 wording <code>{html.escape(summary["variant"])}</code>.
The GPT-4o column is the paper's value where the paper reports one.</p>
{_glance(summary)}
<h2>Full results</h2>
<p>Everything below is generated by <code>python -m jevconf analyze</code> from the saved raw responses.</p>
{body}
</main>
</body>
</html>
"""


def write() -> Path:
    out = RES / "report.html"
    out.write_text(render())
    return out
