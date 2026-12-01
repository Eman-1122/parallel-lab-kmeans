# Parallel Lab — K-Means clustering

Parallel Lab fits the same points on one process, several local processes, or Dask workers. Open the bundled delivery dataset to try it with 100,000 locations. The recorded timings are also available in the app.

## Install and launch

Run these commands from the project directory on Windows with Python 3.14 and Tk installed. If `.venv` is already set up, run just the last command.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

## Live demo

### Compare the three modes

In **Configure & Run**, select 100,000 synthetic points or choose **Upload CSV or JSON / Use delivery locations**. Set K to 4, seed to 42, chunk size to 10,000 and repetitions to 3. Run each mode once with these settings. Choose two workers and Guided scheduling for both parallel modes. Leave the Dask address blank to use this PC.

**Live Monitor** shows the current iteration, completed tasks, worker failures, recovered tasks, and worker activity. After the runs finish, open **Results / My runs** to compare them. **Export CSV…** and **Generate PDF…** (including embedded charts) are available in the **Results** top bar.

### Show the four charts

Under **Results / Recorded study**, choose synthetic data, K=4 and Guided scheduling. Use a fixed chunk size of 10,000 and two parallel workers.

| To show | Select |
| --- | --- |
| Execution time by mode and the effect of chunk size | 100,000 points |
| Speedup and efficiency at 1, 2, 4 and 8 workers | 1,000,000 points |
| Which worker handled a particular chunk | **Worker timeline**, then a run and an iteration. Click a bar for the task details. |

### Restart a worker

Choose local Dask and Static scheduling. Use one million synthetic points, K=20, seed 42, two workers, chunk size 10,000, 15 iterations and one repetition.

Let the first run finish. Start a second run with the same settings and click **Simulate worker failure** during an assignment stage. Follow the rescheduled and recovered chunks in **Live Monitor**. In **Run history**, check that both runs have the same final centers and inertia.

## Data

`datasets/delivery-points.csv` contains 100,000 customer delivery locations from version 1 of Waddah Ali’s synthetic Order Delivery Dataset. The conversion uses an equirectangular projection around 30° N, 31° E to express east and north displacements in kilometres. Repeated locations keep their original frequency. The derived table is licensed under CC BY-SA 4.0. [Original dataset](https://www.kaggle.com/datasets/waddahali/order-delivery-dataset) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

To rebuild the table, download the original ZIP and run:

```powershell
.\.venv\Scripts\python.exe -m experiments.prepare_kaggle "datasets/Order Delivery Dataset.zip" "datasets/delivery-rebuilt.csv"
```

Uploads accept numeric CSV with an optional text header, a JSON array of point rows, or a JSON object with a `points` array. The app takes a checksummed snapshot of each uploaded file.

## Reproduce the study

Run these commands from the project root. The study runs each configuration three times and resumes from its output file. Use `--group` to run selected groups (`scale`, `workers`, `clusters`, `chunks`, `schedule`, `delivery`). The correctness script expects both the `scale` and `delivery` groups. The last three commands refresh the bundled check, balance and recovery evidence.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m experiments.kmeans_study --output experiments/my-study.jsonl
.\.venv\Scripts\python.exe -m experiments.kmeans_checks --measurements experiments/my-study.jsonl
.\.venv\Scripts\python.exe -m experiments.kmeans_balance
.\.venv\Scripts\python.exe -m experiments.kmeans_recovery
```

The balance script compares the three policies on a single assignment stage with 32 unequal partitions. The recovery script runs three clean and interrupted pairs. Build the report from the bundled measurements with `.\.venv\Scripts\python.exe -m experiments.final_report`, or pass `--measurements experiments/my-study.jsonl` to use fresh timings. Add `--member "Name (student ID)"` once per team member to fill in the cover.

Chart times are arithmetic means of three subprocess-isolated runs. Elapsed time covers input preparation, backend startup, dataset sharing/scattering, clustering, and shutdown. CPU is machine-wide. Peak resident memory is sampled every 100 ms across the local application process tree. Driver overhead sums dataset sharing, task submission, and result collection. The Dask communication metric tracks dataset scatter plus observed worker dependency transfers. The worker timeline records each successful logical task’s stage, worker, process, chunk, start and finish times, and retry count. Local processes share a monotonic clock.

Run history is stored in `~/.parallel-lab/experiments.sqlite3`. Set `COMPUTE_LAB_HOME` to use another history directory. Bundled measurements and verification results are in `experiments/`.

## External Dask scheduler

Use the same project files and package versions on the scheduler and worker machines. From the project directory, set `$env:PYTHONPATH = (Get-Location).Path` in each shell. Run `.\.venv\Scripts\dask.exe scheduler` on the scheduler host and `.\.venv\Scripts\dask.exe worker tcp://SCHEDULER_HOST:8786 --nthreads 1 --nworkers 1` on each worker host. Enter `tcp://SCHEDULER_HOST:8786` as the scheduler address in the app. **Simulate worker failure** requires a local cluster started by the app. Cross-host timeline alignment depends on machine clocks.
