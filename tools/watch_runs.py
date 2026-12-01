"""Live terminal view of running MORL trainings.

Reads the per-episode JSON lines that train_morl.py writes to runs/live/
(one file per run) and redraws a small dashboard: progress, recent SUMO KPIs
and a sparkline of total waiting time per episode, with the fixed-time
baseline as reference. Runs started before live logging existed are shown
from their text logs (progress, and PCN's printed returns).

Usage:
    python tools/watch_runs.py                 # refresh every 5 s, Ctrl+C to quit
    python tools/watch_runs.py --once          # print once
    python tools/watch_runs.py --logs 'runs/long_logs/*.log'
"""

import argparse
import glob
import json
import os
import re
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = " ▁▂▃▄▅▆▇█"
PROGRESS_RE = re.compile(r"Training action steps: (\d+)/(\d+)")
PCN_STEP_RE = re.compile(r"^step (\d+)\s+return \[([^\]]+)\]")


def sparkline(values, width):
    if not values:
        return ""
    if len(values) > width:  # average into `width` buckets
        size = len(values) / width
        values = [
            sum(values[int(i * size): max(int((i + 1) * size), int(i * size) + 1)])
            / max(1, len(values[int(i * size): max(int((i + 1) * size), int(i * size) + 1)]))
            for i in range(width)
        ]
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    return "".join(BLOCKS[1 + int((v - low) / span * (len(BLOCKS) - 2))] for v in values)


def bar(done, total, width=24):
    if not total:
        return " " * width
    filled = int(width * min(done / total, 1.0))
    return "█" * filled + "░" * (width - filled)


def fixed_time_reference():
    """Mean total waiting of the newest native fixed-time comparison, if any."""
    files = sorted(
        glob.glob(str(ROOT / "runs" / "*_native_fixed_time_results.json")),
        key=os.path.getmtime,
    )
    for path in reversed(files):
        kpis = json.loads(Path(path).read_text()).get("evaluation", {}).get("kpis")
        if kpis:
            values = [k["total_waiting_vehicle_seconds"] for k in kpis if k]
            if values:
                return sum(values) / len(values)
    return None


def live_runs(live_dir):
    runs = []
    for path in sorted(Path(live_dir).glob("*.jsonl")):
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # line still being written
        runs.append((path.stem, records, path.stat().st_mtime))
    return runs


def log_runs(pattern):
    runs = []
    for path in sorted(glob.glob(pattern)):
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        progress = PROGRESS_RE.findall(text)
        returns = [
            [float(x) for x in match.group(2).split()]
            for match in map(PCN_STEP_RE.match, text.splitlines())
            if match
        ]
        runs.append((Path(path).stem, progress[-1] if progress else None, returns, text))
    return runs


def render(args):
    width = shutil.get_terminal_size((120, 40)).columns
    spark_width = max(10, width - 100)
    reference = fixed_time_reference()
    lines = [
        f"MORL runs  {time.strftime('%H:%M:%S')}   "
        + (f"fixed-time reference: {reference:,.0f} veh·s waiting / episode" if reference else ""),
        "",
        f"{'run':34s} {'progress':24s} {'%':>4s} {'ep':>4s} {'wait veh·s':>11s} {'CO2 kg':>7s}  waiting per episode (lower is better)",
    ]
    for name, records, mtime in live_runs(args.live_dir):
        if not records:
            lines.append(f"{name[:34]:34s} (no finished episode yet)")
            continue
        last = records[-1]
        total = last.get("total_timesteps") or 0
        recent = records[-10:]
        wait = [r["kpis"].get("total_waiting_vehicle_seconds", 0) for r in records]
        # CO2 including vehicles stuck outside full lanes: on-lane CO2 alone
        # drops when a policy blocks an approach.
        co2 = sum(
            r["kpis"].get("total_co2_incl_backlog_g", r["kpis"].get("total_co2_g", 0))
            for r in recent
        ) / len(recent) / 1000
        mean_wait = sum(wait[-10:]) / len(wait[-10:])
        stale = " (idle)" if time.time() - mtime > 600 else ""
        lines.append(
            f"{name[:34]:34s} {bar(last['global_step'], total)} "
            f"{100 * last['global_step'] / total if total else 0:4.0f} {len(records):4d} "
            f"{mean_wait:11,.0f} {co2:7.1f}  {sparkline(wait, spark_width)}{stale}"
        )
    if args.logs:
        lines += ["", "text logs (runs without live logging):"]
        for name, progress, returns, text in log_runs(args.logs):
            done, total = (int(progress[0]), int(progress[1])) if progress else (0, 0)
            finished = "done" if re.search(r"=== .* done", text) else ""
            queue = [-r[-1] for r in returns]
            lines.append(
                f"{name[:34]:34s} {bar(done, total)} "
                f"{100 * done / total if total else 0:4.0f} {finished:>4s} "
                # PCN prints scaled queue returns (scale 10 veh) per rollout.
                f"{format(10 * queue[-1], ',.0f') if queue else '':>11s} {'':7s}  "
                f"{sparkline(queue, spark_width)}"
                + ("  (PCN rollout queue return, lower is better)" if queue else "")
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live-dir", type=Path, default=ROOT / "runs" / "live")
    parser.add_argument("--logs", default=None, help="Glob of text logs to include.")
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.once:
        print(render(args))
        return
    try:
        while True:
            output = render(args)
            print("\033[2J\033[H" + output, flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
