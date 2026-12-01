# Project handoff

## Authoritative scope

Use the seven-page `LATEST EDIT OF THE PROJECT .pdf` in the root. It supersedes the original ten-page handout, which was removed at the user's request. The team chose exactly one problem, **K-Means clustering**. Local Dask worker processes are explicitly accepted. Team names, IDs and course details are deferred; do not invent them.

The submission consists of a Python desktop application in a source ZIP, a report of up to 15 pages, and a live demonstration with all three modes, the four required charts, and worker recovery. Configure & Run, Live Monitor, and Results are the screens. Use arithmetic means of at least three timing repetitions. Implement three schedulers (static, dynamic, guided), deterministic centers, an independent scikit-learn validation and the tests in section 8 of the brief.

## Project map

- Run `.venv/Scripts/python.exe main.py`. README.md contains installation and the live demonstration.
- lab/algorithms.py implements manual Lloyd iterations. lab/runtime.py owns multiprocessing, local/remote Dask, scheduling, cancellation, worker loss and per-task timestamps. lab/experiment.py owns orchestration, local resource samples, SQLite and CSV. lab/reports.py exports selected runs.
- lab/desktop.py and lab/desktop_charts.py provide the GUI.
- The user supplied both Kaggle ZIPs. datasets/delivery-points.csv contains 100,000 converted delivery locations for the chosen problem. The competition graph archive is a user-supplied file outside the K-Means submission.
- experiments/kmeans_study.py produces kmeans-results.jsonl. kmeans_checks.py validates all modes and scikit-learn. kmeans_balance.py measures unequal partitions, kmeans_recovery.py records real worker restarts, and final_report.py builds the report.

## Working preferences

Use GPT-6.2 Sol subagents after understanding the whole task, matching effort to the job and limiting active subagents to five. Neon via T3 at high effort is a fallback if limits become tight. Keep code readable, avoid emojis and comment only non-obvious behavior. Ask the user for team-specific details or substantive choices. Use a plain technical-paper layout for the final report: serif text, monochrome figures with distinguishable marks, ruled tables, and findings expressed in measured units. Keep the README focused on running and reproducing the project.

## Verification status

The controlled study contains 87 completed end-to-end runs (29 configurations, three repetitions each) and 113,841 per-task intervals. The six dedicated correctness checks passed, including scikit-learn and all-mode agreement at one million points and on the delivery upload. Each of three K-Means worker-restart trials replayed 50 chunks on the surviving worker and matched its clean run exactly. The load-balance study contains nine additional assignment-stage measurements. The unittest suite passed 12 tests. The 13-page Final Report.pdf includes the four charts, design diagram, correctness table and two appendices.

Source deliverable: Parallel Lab Source.zip. Use README.md to start the application or reproduce the evidence. Team credits are the remaining user input. After receiving them, rebuild the cover with repeated --member arguments to experiments.final_report. Update the source ZIP if project files change.
