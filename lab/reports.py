"""Printable PDF performance reports generated from the Results screen."""

from collections import defaultdict
import io
import json
from pathlib import Path
from statistics import fmean
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .desktop_charts import (
    MODE_NAMES,
    create_figure,
    draw_performance,
    draw_timeline,
    timeline_balance_summary,
)
from .experiment import comparison_rows, workload_key


NAVY = colors.HexColor("#1B2A4A")
TEAL = colors.HexColor("#0F766E")
SLATE = colors.HexColor("#475569")
TINT = colors.HexColor("#F1F5F9")
STRIPE = colors.HexColor("#F8FAFC")
RULE = colors.HexColor("#CBD5E1")
CONTENT_W = 172 * mm


def _workload_summary(record, actual_size):
    cfg = record["config"]
    if cfg.get("data_path"):
        source = Path(cfg["data_path"]).name
    else:
        source = f"{actual_size:,} pts" if actual_size is not None else "Synthetic"
    return f"{source} | K={cfg.get('clusters', '?')} | ch={cfg.get('chunk_size', 0):,}"


def _render_figure(figure, height_mm):
    stream = io.BytesIO()
    figure.set_size_inches(CONTENT_W / 72.0, (height_mm * mm) / 72.0)
    figure.savefig(stream, format="png", dpi=160, facecolor="white")
    stream.seek(0)
    return Image(stream, width=CONTENT_W, height=height_mm * mm)


def _chart_images(records):
    """Build performance and timeline chart images from the selected completed runs."""
    completed = [r for r in records if r.get("status") == "completed"]
    images = []
    if completed:
        by_workload = defaultdict(list)
        for rec in completed:
            by_workload[workload_key(rec["config"])].append(rec)
        best_key = max(
            by_workload,
            key=lambda k: (len({r["config"]["mode"] for r in by_workload[k]}), len(by_workload[k])),
        )
        cohort = by_workload[best_key]
        policies = [r["config"]["scheduling"] for r in cohort if r["config"]["mode"] != "sequential"]
        policy = max(set(policies), key=policies.count) if policies else "dynamic"
        rows = []
        for rec in cohort:
            cfg = rec["config"]
            mode = cfg["mode"]
            if mode == "sequential" or cfg["scheduling"] == policy:
                rows.append({
                    "mode": mode,
                    "scheduler_address": cfg.get("scheduler_address"),
                    "workers": 1 if mode == "sequential" else cfg["workers"],
                    "chunk_size": cfg["chunk_size"],
                    "elapsed_s": rec["elapsed_s"],
                })
        if rows:
            chunks = defaultdict(set)
            for row in rows:
                chunks[row["chunk_size"]].add(row["mode"])
            fixed_chunk = max(chunks, key=lambda c: (len(chunks[c]), c))
            workers_by_count = defaultdict(set)
            for row in rows:
                if row["mode"] != "sequential" and row["chunk_size"] == fixed_chunk:
                    workers_by_count[row["workers"]].add(row["mode"])
            fixed_workers = max(workers_by_count, key=lambda w: (len(workers_by_count[w]), w)) if workers_by_count else 1
            fig = create_figure()
            draw_performance(fig, rows, fixed_chunk, fixed_workers)
            sample = cohort[0]
            caption = (
                f"Performance overview ({_workload_summary(sample, sample.get('result', {}).get('points'))}; "
                f"policy: {policy}, fixed chunk: {fixed_chunk:,}, workers: {fixed_workers})."
            )
            images.append(("Performance charts", _render_figure(fig, 102), caption))

    timeline_candidates = [r for r in completed if r.get("metrics", {}).get("timeline")]
    if timeline_candidates:
        preferred = next(
            (r for r in timeline_candidates if r["config"]["mode"] != "sequential"),
            timeline_candidates[0],
        )
        stages = defaultdict(list)
        recovered_stage = None
        for task in preferred["metrics"]["timeline"]:
            stages[task["stage"]].append(task)
            if recovered_stage is None and task.get("retries"):
                recovered_stage = task["stage"]
        chosen_stage = recovered_stage if recovered_stage is not None else sorted(stages)[0]
        tasks = stages[chosen_stage]
        fig = create_figure()
        draw_timeline(fig, tasks)
        cfg = preferred["config"]
        w_count = 1 if cfg["mode"] == "sequential" else cfg["workers"]
        caption = (
            f"Worker timeline — {MODE_NAMES.get(cfg['mode'], cfg['mode'])}, {w_count} worker(s), "
            f"{cfg['scheduling']} scheduling, stage {chosen_stage}. {timeline_balance_summary(tasks)}."
        )
        images.append(("Worker timeline", _render_figure(fig, 68), caption))
    return images


def write_report(records, path):
    if not records:
        raise ValueError("Select experiments to export.")
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=19 * mm,
        rightMargin=19 * mm,
        topMargin=19 * mm,
        bottomMargin=19 * mm,
        title="Parallel Lab — Performance Report",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("TitleLab", fontName="Helvetica-Bold", fontSize=22,
                              leading=27, textColor=NAVY, spaceAfter=6))
    styles.add(ParagraphStyle("SectionLab", fontName="Helvetica-Bold", fontSize=13,
                              leading=17, spaceBefore=13, spaceAfter=5,
                              textColor=TEAL, keepWithNext=True))
    styles.add(ParagraphStyle("BodyLab", fontName="Helvetica", fontSize=9, leading=13,
                              textColor=NAVY, spaceAfter=5))
    styles.add(ParagraphStyle("CaptionLab", fontName="Helvetica-Oblique", fontSize=8.2,
                              leading=11, textColor=SLATE, spaceAfter=8))
    styles.add(ParagraphStyle("CellHead", fontName="Helvetica-Bold", fontSize=8, leading=10.5,
                              textColor=NAVY))
    styles.add(ParagraphStyle("CellLab", fontName="Helvetica", fontSize=8, leading=10.5,
                              textColor=NAVY, splitLongWords=True))
    styles.add(ParagraphStyle("RightLab", parent=styles["CellLab"], alignment=TA_RIGHT))

    def p(value, style="BodyLab"):
        return Paragraph(escape(str(value)), styles[style])

    def table(headers, rows, widths, right=()):
        data = [[p(h, "CellHead") for h in headers]]
        for row in rows:
            data.append([
                p(v, "RightLab" if idx in right else "CellLab")
                for idx, v in enumerate(row)
            ])
        total_w = sum(widths)
        t = Table(data, colWidths=[CONTENT_W * w / total_w for w in widths],
                  repeatRows=1, hAlign="LEFT")
        cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), TINT),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEABOVE", (0, 0), (-1, 0), 1.0, NAVY),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, TEAL),
            ("LINEBELOW", (0, 1), (-1, -1), 0.35, RULE),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]
        for row_idx in range(2, len(data), 2):
            cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), STRIPE))
        t.setStyle(TableStyle(cmds))
        return t

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.6)
        canvas.line(19 * mm, 14 * mm, 191 * mm, 14 * mm)
        canvas.setFillColor(TEAL)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(19 * mm, 9.5 * mm, "PARALLEL LAB  |  K-MEANS PERFORMANCE REPORT")
        canvas.setFillColor(SLATE)
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(191 * mm, 9.5 * mm, f"Page {doc.page}")
        canvas.restoreState()

    def num(value, digits=3):
        return "n/a" if value is None else f"{value:,.{digits}f}"

    story = [
        p("K-Means Performance Report", "TitleLab"),
        p(
            f"{len(records)} exported run(s). Elapsed time includes input preparation, backend startup, "
            "iterative clustering, and shutdown. Peak memory sums sampled resident memory across the local "
            "application process tree."
        ),
    ]

    for heading, img, caption in _chart_images(records):
        story.extend([p(heading, "SectionLab"), img, p(caption, "CaptionLab")])

    story.append(p("Execution comparison (grouped means)", "SectionLab"))
    rows = comparison_rows(records)
    groups = defaultdict(list)
    baseline = defaultdict(list)
    for rec in records:
        if rec["status"] == "completed":
            cfg = rec["config"]
            wl = workload_key(cfg)
            workers = 1 if cfg["mode"] == "sequential" else cfg["workers"]
            groups[(wl, cfg["mode"], workers, cfg["chunk_size"], cfg["scheduling"],
                    cfg.get("scheduler_address", ""))].append(rec)
            if cfg["mode"] == "sequential":
                baseline[wl].append(rec["elapsed_s"])
    aggregate = []
    for (wl, mode, workers, chunk, policy, _address), runs in groups.items():
        elapsed = fmean(r["elapsed_s"] for r in runs)
        speed = fmean(baseline[wl]) / elapsed if baseline[wl] and elapsed > 0 else None
        sample = runs[0]["result"]
        aggregate.append((
            f"{sample['points']:,} / K={sample['clusters']}",
            MODE_NAMES.get(mode, mode),
            workers,
            f"{chunk:,}",
            policy.title(),
            len(runs),
            num(elapsed),
            num(speed, 2),
            f"{speed / workers * 100:.1f}%" if speed is not None else "n/a",
        ))
    if aggregate:
        story.append(table(
            ["Points / K", "Mode", "Workers", "Chunk", "Policy", "Runs", "Mean (s)", "Speedup", "Eff."],
            aggregate,
            [28, 23, 14, 18, 17, 11, 18, 17, 16],
            right=(2, 3, 5, 6, 7, 8),
        ))

    story.append(p("Individual runs", "SectionLab"))
    indiv_rows = []
    for rec, r in zip(records, rows):
        indiv_rows.append((
            _workload_summary(rec, r["size"]),
            MODE_NAMES.get(r["mode"], r["mode"]),
            r["workers"],
            num(r["elapsed_s"]),
            num(r["speedup"], 2),
            f"{r['efficiency'] * 100:.1f}%" if r["efficiency"] is not None else "n/a",
            num(r["peak_memory_mb"], 1),
        ))
    story.append(table(
        ["Workload", "Mode", "W", "Time (s)", "Speedup", "Eff.", "Peak MiB"],
        indiv_rows,
        [55, 24, 10, 20, 19, 19, 21],
        right=(2, 3, 4, 5, 6),
    ))
    story.append(p(
        "Speedup divides mean selected sequential time for the same workload by the run's elapsed time. "
        "Efficiency divides speedup by worker count.",
        "CaptionLab",
    ))

    for index, record in enumerate(records, 1):
        cfg, metrics = record["config"], record["metrics"]
        actual_size = rows[index - 1]["size"]
        size_label = f"{actual_size:,}" if actual_size is not None else "unavailable"
        w_count = 1 if cfg["mode"] == "sequential" else cfg["workers"]
        story.extend([
            p(f"{index}. {MODE_NAMES.get(cfg['mode'], cfg['mode'])} — {size_label} points (K={cfg['clusters']})", "SectionLab"),
            p(f"{record['started']}  |  {record['status'].capitalize()}  |  Run {record['id'][:12]}"),
            p(
                f"Workers: {w_count}, chunk size: {cfg['chunk_size']:,}, scheduling: {cfg['scheduling']}, "
                f"seed: {cfg['seed']}. Input: {cfg.get('data_path') or 'synthetic'}."
            ),
            p(
                f"Completed tasks: {metrics.get('completed_tasks', 0):,}; failed: {metrics.get('failed_tasks', 0):,}; "
                f"recovered: {metrics.get('recovered_tasks', 0):,}; mean task: {num(metrics.get('average_task_s'), 5)} s; "
                f"communication: {num(metrics.get('communication_s'), 4)} s."
            ),
        ])
        if record.get("error"):
            story.append(p(f"Error: {record['error']}"))
        if record["result"]:
            output = []
            for key, value in record["result"].items():
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, separators=(", ", ": "))
                    if len(value) > 160:
                        value = value[:157] + "..."
                elif isinstance(value, float):
                    value = f"{value:.8g}"
                output.append((key.replace("_", " ").capitalize(), value))
            story.append(table(["Result field", "Value"], output, [48, 124]))
        workers = metrics.get("workers", {})
        if workers:
            story.extend([
                Spacer(1, 3 * mm),
                table(
                    ["Worker", "Completed tasks", "Busy time (s)"],
                    [(w, v.get("tasks", 0), num(v.get("busy_s"))) for w, v in workers.items()],
                    [92, 40, 40],
                    right=(1, 2),
                ),
            ])
        for event in metrics.get("events", ()):
            story.append(p(f"{event['elapsed_s']:.2f} s — {event['message']}"))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
