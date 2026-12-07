"""Markdown and static HTML reporting, run comparison, and regression gating."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from rag_evals.config import GateConfig, load_gate_config


def _load_run(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    scores = json.loads((run_dir / "scores.json").read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    items_path = run_dir / "items.jsonl"
    if items_path.exists():
        with items_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    items.append(json.loads(line))
    return manifest, scores, items


def _collect_all_runs(results_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not results_dir.exists():
        return runs
    for child in sorted(results_dir.iterdir()):
        if child.is_dir() and (child / "scores.json").exists():
            scores = json.loads((child / "scores.json").read_text(encoding="utf-8"))
            runs.append(scores)
    return runs


def generate_summary_md(
    manifest: dict[str, Any],
    scores: dict[str, Any],
    items: list[dict[str, Any]],
) -> str:
    """Build a Markdown summary for a single evaluation run."""
    overall = scores.get("overall", {})
    lines = [
        f"# Evaluation Summary: `{scores['run_id']}`",
        "",
        f"- **Date:** {manifest.get('date', '')}",
        f"- **Git commit:** `{manifest.get('git_commit', '')}`",
        f"- **Config hash:** `{manifest.get('config_hash', '')}`",
        f"- **Generator:** `{manifest.get('model_ids', {}).get('generator', '')}`",
        f"- **Judge:** `{manifest.get('model_ids', {}).get('judge', '')}`",
        f"- **Items evaluated:** {manifest.get('num_items_evaluated', 0)} / {manifest.get('num_items_total', 0)}",
        f"- **Estimated cost (USD):** ${manifest.get('estimated_cost_usd', 0.0):.4f}",
        "",
        "## Overall Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for k, v in overall.items():
        lines.append(f"| {k} | {v} |")

    for group_name, field in (("By Question Type", "by_type"), ("By Difficulty", "by_difficulty")):
        group = scores.get(field, {})
        if group:
            lines.extend(["", f"## {group_name}", "", "| Group | Items | Correct % | Faithfulness | Recall@5 |", "|---|---|---|---|---|"])
            for gkey, gval in group.items():
                lines.append(
                    f"| {gkey} | {int(gval.get('num_items', 0))} | "
                    f"{gval.get('correctness_pct', 0.0)} | "
                    f"{gval.get('faithfulness', 0.0)} | "
                    f"{gval.get('recall@5', 0.0)} |"
                )

    failures = [
        it
        for it in items
        if it.get("correctness_label") != "correct" or float(it.get("faithfulness_score", 1.0)) < 1.0
    ]
    lines.extend(["", "## Sample Failures (up to 5)", ""])
    if not failures:
        lines.append("No failures recorded in this run.")
    else:
        for it in failures[:5]:
            lines.extend(
                [
                    f"### `{it['id']}` ({it.get('type')}, {it.get('difficulty')})",
                    f"- **Question:** {it['question']}",
                    f"- **Reference:** {it['reference_answer']}",
                    f"- **Answer:** {it['answer']}",
                    f"- **Correctness:** `{it.get('correctness_label')}` — {it.get('correctness_reason')}",
                    f"- **Faithfulness:** `{it.get('faithfulness_score')}`",
                    "",
                ]
            )
    return "\n".join(lines) + "\n"


def generate_html_report(
    scores: dict[str, Any],
    items: list[dict[str, Any]],
    all_runs: list[dict[str, Any]],
) -> str:
    """Build a self-contained static HTML report with bar chart, cost-vs-correctness scatter, and filterable table."""
    runs_payload = [
        {
            "run_id": r["run_id"],
            "correctness_pct": r["overall"].get("correctness_pct", 0.0),
            "faithfulness_pct": round(r["overall"].get("faithfulness", 0.0) * 100.0, 2),
            "recall_5_pct": round(r["overall"].get("recall@5", 0.0) * 100.0, 2),
            "cost_usd": r["overall"].get("total_cost_usd", 0.0),
        }
        for r in all_runs
    ]
    items_payload = [
        {
            "id": it["id"],
            "type": it.get("type", ""),
            "difficulty": it.get("difficulty", ""),
            "question": it.get("question", ""),
            "answer": it.get("answer", ""),
            "correctness_label": it.get("correctness_label", ""),
            "faithfulness_score": it.get("faithfulness_score", 0.0),
            "refused": it.get("refused", False),
            "cost_usd": it.get("cost_usd", 0.0),
        }
        for it in items
    ]

    title = html.escape(f"RAG Evals Report — {scores['run_id']}")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #1f2937; background: #f9fafb; }}
  h1, h2 {{ color: #111827; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 20px; margin-bottom: 24px; }}
  .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 16px; }}
  .controls {{ display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }}
  select, input {{ padding: 6px 10px; border: 1px solid #d1d5db; border-radius: 6px; font-size: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; background: #fff; }}
  th, td {{ border-bottom: 1px solid #e5e7eb; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f3f4f6; font-weight: 600; }}
  .badge {{ padding: 2px 6px; border-radius: 4px; font-size: 12px; font-weight: 600; }}
  .correct {{ background: #dcfce7; color: #166534; }}
  .partially_correct {{ background: #fef9c3; color: #854d0e; }}
  .incorrect {{ background: #fee2e2; color: #991b1b; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="grid">
  <div class="card">
    <h2>Main Metrics per Run (%)</h2>
    <svg id="barChart" width="520" height="260" viewBox="0 0 520 260"></svg>
  </div>
  <div class="card">
    <h2>Cost (USD) vs Correctness (%)</h2>
    <svg id="scatterChart" width="520" height="260" viewBox="0 0 520 260"></svg>
  </div>
</div>

<div class="card">
  <h2>Per-Item Results</h2>
  <div class="controls">
    <select id="typeFilter"><option value="">All types</option><option value="factual">factual</option><option value="multi_hop">multi_hop</option><option value="numeric">numeric</option><option value="unanswerable">unanswerable</option></select>
    <select id="diffFilter"><option value="">All difficulties</option><option value="easy">easy</option><option value="medium">medium</option><option value="hard">hard</option></select>
    <select id="labelFilter"><option value="">All labels</option><option value="correct">correct</option><option value="partially_correct">partially_correct</option><option value="incorrect">incorrect</option></select>
    <input id="searchBox" type="text" placeholder="Filter question or answer...">
  </div>
  <table>
    <thead>
      <tr><th>ID</th><th>Type</th><th>Diff</th><th>Question</th><th>Answer</th><th>Label</th><th>Faith.</th><th>Cost</th></tr>
    </thead>
    <tbody id="itemsBody"></tbody>
  </table>
</div>

<script>
const RUNS = {json.dumps(runs_payload)};
const ITEMS = {json.dumps(items_payload)};

function renderBarChart() {{
  const svg = document.getElementById("barChart");
  const W = 520, H = 260, pad = 40;
  const n = Math.max(1, RUNS.length);
  const groupW = (W - pad * 2) / n;
  let out = `<line x1="${{pad}}" y1="${{H-pad}}" x2="${{W-10}}" y2="${{H-pad}}" stroke="#9ca3af"/>`;
  out += `<line x1="${{pad}}" y1="10" x2="${{pad}}" y2="${{H-pad}}" stroke="#9ca3af"/>`;
  RUNS.forEach((r, i) => {{
    const x0 = pad + i * groupW + 8;
    const bw = Math.max(6, (groupW - 20) / 3);
    const vals = [
      {{v: r.correctness_pct, c: "#2563eb", name: "Corr"}},
      {{v: r.faithfulness_pct, c: "#16a34a", name: "Faith"}},
      {{v: r.recall_5_pct, c: "#d97706", name: "Rec@5"}}
    ];
    vals.forEach((m, j) => {{
      const h = (m.v / 100) * (H - pad - 20);
      const y = H - pad - h;
      out += `<rect x="${{x0 + j*bw}}" y="${{y}}" width="${{bw-2}}" height="${{h}}" fill="${{m.c}}"><title>${{r.run_id}} ${{m.name}}: ${{m.v}}%</title></rect>`;
    }});
    out += `<text x="${{x0}}" y="${{H-18}}" font-size="10" fill="#374151">${{r.run_id.slice(0,12)}}</text>`;
  }});
  svg.innerHTML = out;
}}

function renderScatterChart() {{
  const svg = document.getElementById("scatterChart");
  const W = 520, H = 260, pad = 45;
  const maxCost = Math.max(0.01, ...RUNS.map(r => r.cost_usd));
  let out = `<line x1="${{pad}}" y1="${{H-pad}}" x2="${{W-15}}" y2="${{H-pad}}" stroke="#9ca3af"/>`;
  out += `<line x1="${{pad}}" y1="15" x2="${{pad}}" y2="${{H-pad}}" stroke="#9ca3af"/>`;
  RUNS.forEach((r) => {{
    const cx = pad + (r.cost_usd / maxCost) * (W - pad - 30);
    const cy = (H - pad) - (r.correctness_pct / 100) * (H - pad - 25);
    out += `<circle cx="${{cx}}" cy="${{cy}}" r="5" fill="#2563eb"><title>${{r.run_id}}: $$${{r.cost_usd.toFixed(4)}}, ${{r.correctness_pct}}%</title></circle>`;
    out += `<text x="${{cx+7}}" y="${{cy+3}}" font-size="10" fill="#374151">${{r.run_id.slice(0,12)}}</text>`;
  }});
  svg.innerHTML = out;
}}

function esc(s) {{
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}

function renderTable() {{
  const t = document.getElementById("typeFilter").value;
  const d = document.getElementById("diffFilter").value;
  const l = document.getElementById("labelFilter").value;
  const q = document.getElementById("searchBox").value.toLowerCase();
  const body = document.getElementById("itemsBody");
  const filtered = ITEMS.filter(it =>
    (!t || it.type === t) &&
    (!d || it.difficulty === d) &&
    (!l || it.correctness_label === l) &&
    (!q || it.question.toLowerCase().includes(q) || it.answer.toLowerCase().includes(q))
  );
  body.innerHTML = filtered.map(it => `<tr>
    <td>${{esc(it.id)}}</td>
    <td>${{esc(it.type)}}</td>
    <td>${{esc(it.difficulty)}}</td>
    <td>${{esc(it.question)}}</td>
    <td>${{esc(it.answer)}}</td>
    <td><span class="badge ${{esc(it.correctness_label)}}">${{esc(it.correctness_label)}}</span></td>
    <td>${{it.faithfulness_score}}</td>
    <td>$${{Number(it.cost_usd).toFixed(4)}}</td>
  </tr>`).join("");
}}

["typeFilter","diffFilter","labelFilter","searchBox"].forEach(id => {{
  document.getElementById(id).addEventListener("input", renderTable);
}});
renderBarChart();
renderScatterChart();
renderTable();
</script>
</body>
</html>
"""


def write_report(run_dir: Path, results_dir: Path = Path("results")) -> tuple[Path, Path]:
    """Generate summary.md and report.html inside run_dir."""
    manifest, scores, items = _load_run(run_dir)
    all_runs = _collect_all_runs(results_dir)
    if not any(r.get("run_id") == scores.get("run_id") for r in all_runs):
        all_runs.append(scores)

    md_path = run_dir / "summary.md"
    html_path = run_dir / "report.html"
    md_path.write_text(generate_summary_md(manifest, scores, items), encoding="utf-8")
    html_path.write_text(generate_html_report(scores, items, all_runs), encoding="utf-8")
    return md_path, html_path


def compare_runs(
    run_dir_a: Path,
    run_dir_b: Path,
    console: Console | None = None,
) -> dict[str, Any]:
    """Compare two runs side-by-side and return metric deltas and per-item diffs."""
    console = console or Console()
    _, scores_a, items_a = _load_run(run_dir_a)
    _, scores_b, items_b = _load_run(run_dir_b)

    ov_a = scores_a.get("overall", {})
    ov_b = scores_b.get("overall", {})
    all_keys = list(dict.fromkeys(list(ov_a.keys()) + list(ov_b.keys())))

    table = Table(title=f"Compare: {scores_a['run_id']} vs {scores_b['run_id']}")
    table.add_column("Metric", style="cyan")
    table.add_column(scores_a["run_id"], justify="right")
    table.add_column(scores_b["run_id"], justify="right")
    table.add_column("Delta (B - A)", justify="right")

    deltas: dict[str, float] = {}
    for k in all_keys:
        va = float(ov_a.get(k, 0.0))
        vb = float(ov_b.get(k, 0.0))
        delta = round(vb - va, 4)
        deltas[k] = delta
        table.add_row(k, str(va), str(vb), f"{delta:+}")

    console.print(table)

    by_id_a = {it["id"]: it for it in items_a}
    by_id_b = {it["id"]: it for it in items_b}
    item_diffs: list[dict[str, Any]] = []
    for qid in sorted(set(by_id_a) & set(by_id_b)):
        la = by_id_a[qid].get("correctness_label")
        lb = by_id_b[qid].get("correctness_label")
        if la != lb:
            item_diffs.append({"id": qid, "a": la, "b": lb, "question": by_id_a[qid]["question"]})

    if item_diffs:
        diff_table = Table(title=f"Per-Item Label Changes ({len(item_diffs)})")
        diff_table.add_column("ID", style="cyan")
        diff_table.add_column("A")
        diff_table.add_column("B")
        diff_table.add_column("Question")
        for d in item_diffs[:20]:
            diff_table.add_row(d["id"], str(d["a"]), str(d["b"]), d["question"][:80])
        console.print(diff_table)

    return {"deltas": deltas, "item_diffs": item_diffs}


def check_gate(
    candidate_dir: Path,
    baseline_dir: Path,
    gate_config: GateConfig | None = None,
) -> tuple[bool, list[str]]:
    """Return (passed, failure_messages) comparing candidate against baseline."""
    gate_config = gate_config or load_gate_config()
    _, cand_scores, _ = _load_run(candidate_dir)
    _, base_scores, _ = _load_run(baseline_dir)

    cand_ov = cand_scores.get("overall", {})
    base_ov = base_scores.get("overall", {})
    thresholds = gate_config.max_drop

    checks = [
        ("correctness_pct", thresholds.correctness_pct),
        ("faithfulness", thresholds.faithfulness),
        ("refusal_accuracy_pct", thresholds.refusal_accuracy_pct),
    ]
    failures: list[str] = []
    for metric, max_drop in checks:
        base_val = float(base_ov.get(metric, 0.0))
        cand_val = float(cand_ov.get(metric, 0.0))
        drop = base_val - cand_val
        if drop > max_drop:
            failures.append(
                f"{metric} dropped by {drop:.4f} (baseline={base_val:.4f}, candidate={cand_val:.4f}, max_drop={max_drop:.4f})"
            )
    return len(failures) == 0, failures
