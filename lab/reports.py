"""Printable reports for a selection from the experiment history."""

import json
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .experiment import comparison_rows


INK = colors.HexColor("#172d36")
TEAL = colors.HexColor("#186457")
LIGHT = colors.HexColor("#eaf2ef")


def write_report(records, path):
    if not records:
        raise ValueError("Select experiments to export.")
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=19*mm,
                            rightMargin=19*mm, topMargin=20*mm, bottomMargin=20*mm,
                            title="Experiment performance report")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("TitleLab", fontName="Helvetica-Bold", fontSize=25,
                              leading=30, textColor=INK, spaceAfter=12))
    styles.add(ParagraphStyle("SectionLab", fontName="Helvetica-Bold", fontSize=15,
                              leading=19, spaceBefore=15, spaceAfter=6,
                              textColor=TEAL, keepWithNext=True))
    styles.add(ParagraphStyle("BodyLab", fontSize=9, leading=13, textColor=INK, spaceAfter=6))
    styles.add(ParagraphStyle("CellLab", fontSize=8, leading=11, textColor=INK,
                              splitLongWords=True))
    styles.add(ParagraphStyle("RightLab", parent=styles["CellLab"], alignment=TA_RIGHT))

    def p(value, style="BodyLab"):
        return Paragraph(escape(str(value)), styles[style])

    def table(headers, rows, widths):
        data = [[p(h, "CellLab") for h in headers]]
        data.extend([[p(v, "CellLab") for v in row] for row in rows])
        t = Table(data, colWidths=[n*mm for n in widths], repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), LIGHT), ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("LINEBELOW", (0,0), (-1,-1), 0.35, colors.HexColor("#cbd7d6")),
            ("TOPPADDING", (0,0), (-1,-1), 4), ("BOTTOMPADDING", (0,0), (-1,-1), 4)]))
        return t

    def footer(canvas, doc):
        canvas.setStrokeColor(colors.HexColor("#cbd7d6"))
        canvas.line(19*mm, 15*mm, 191*mm, 15*mm)
        canvas.setFillColor(TEAL)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(19*mm, 10*mm, "PARALLEL LAB   /   EXPERIMENT RECORD")
        canvas.drawRightString(191*mm, 10*mm, str(doc.page))

    def num(value, digits=3):
        return "n/a" if value is None else f"{value:,.{digits}f}"

    story = [p("Experiment performance report", "TitleLab"),
             p(f"{len(records)} selected run(s). Elapsed time includes setup, computation and shutdown. "
               "Peak memory sums the sampled resident memory of the local application and its child processes. "
               "Remote worker memory is outside this measurement."),
             p("Execution comparison", "SectionLab")]
    rows = comparison_rows(records)
    from collections import defaultdict
    from statistics import fmean
    from .experiment import workload_key
    groups = defaultdict(list)
    baseline = defaultdict(list)
    for rec in records:
        if rec["status"] == "completed":
            cfg = rec["config"]
            workload = workload_key(cfg)
            workers = 1 if cfg["mode"] == "sequential" else cfg["workers"]
            groups[(workload, cfg["mode"], workers, cfg["chunk_size"], cfg["scheduling"],
                    cfg.get("scheduler_address", ""))].append(rec)
            if cfg["mode"] == "sequential":
                baseline[workload].append(rec["elapsed_s"])
    aggregate = []
    for (workload, mode, workers, chunk, policy, address), runs in groups.items():
        elapsed = fmean(r["elapsed_s"] for r in runs)
        speed = fmean(baseline[workload]) / elapsed if baseline[workload] and elapsed > 0 else None
        sample = runs[0]["result"]
        aggregate.append((f"{sample['points']:,} / {sample['clusters']}", mode, workers, f"{chunk:,}",
                          policy, len(runs), num(elapsed), num(speed, 2),
                          num(speed/workers, 2) if speed is not None else "n/a"))
    if aggregate:
        story.append(table(["Points / K", "Mode", "Workers", "Chunk", "Policy", "Runs", "Mean s", "S(n)", "E(n)"],
                           aggregate, [23,29,15,20,17,13,18,18,18]))
    story.append(p("Individual runs", "SectionLab"))

    story.append(table(["Workload", "Mode", "Workers", "Time (s)", "Speedup", "Efficiency", "MiB"],
        [(r["algorithm"].replace("_"," "), r["mode"], r["workers"], num(r["elapsed_s"]),
          num(r["speedup"],2), num(r["efficiency"]*100,1)+"%" if r["efficiency"] is not None else "n/a",
          num(r["peak_memory_mb"],1)) for r in rows], [31,31,16,22,24,25,22]))
    story.append(p("Speedup uses the mean selected sequential time for the same input and algorithm parameters. "
                   "Efficiency divides speedup by configured worker count. Missing baselines are shown as n/a."))
    for index, record in enumerate(records, 1):
        cfg, metrics = record["config"], record["metrics"]
        actual_size = rows[index - 1]["size"]
        size_label = f"{actual_size:,}" if actual_size is not None else "unavailable"
        story.extend([p(f"{index}. {cfg['algorithm'].replace('_',' ').title()} / {cfg['mode']}", "SectionLab"),
                      p(f"{record['started']}  |  {record['status']}  |  Run {record['id'][:12]}"),
                      p(f"Size {size_label}, seed {cfg['seed']}, chunk {cfg['chunk_size']:,}, "
                        f"scheduling {cfg['scheduling']}. Input: {cfg.get('data_path') or 'generated'}."),
                      p(f"Completed tasks {metrics.get('completed_tasks',0):,}; failed tasks "
                        f"{metrics.get('failed_tasks',0):,}; mean task duration "
                        f"{num(metrics.get('average_task_s'),5)} s. Communication measure: "
                        f"{num(metrics.get('communication_s'),5)} s. "
                        f"{metrics.get('communication_measurement') or ''}")])
        if record.get("error"):
            story.append(p(record["error"]))
        if record["result"]:
            output = []
            for key, value in record["result"].items():
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, separators=(", ", ": "))
                    if len(value) > 160:
                        value = value[:157] + "..."
                elif isinstance(value, float):
                    value = f"{value:.8g}"
                output.append((key.replace("_", " "), value))
            story.append(table(["Result", "Value"], output, [53,118]))
        workers = metrics.get("workers", {})
        if workers:
            story.extend([Spacer(1, 4*mm),table(["Worker", "Completed tasks", "Busy (s)"],
                [(w, v.get("tasks",0), num(v.get("busy_s"))) for w,v in workers.items()], [88,43,40])])
        for event in metrics.get("events", ()):
            story.append(p(f"{event['elapsed_s']:.2f} s   {event['message']}"))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
