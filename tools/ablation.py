"""Ablation study: which change helps the Envelope controller, and how reliably.

Trains every configuration below with several training seeds in parallel,
evaluates each trained model over a weight grid on held-out traffic seeds
(tools/pareto_front.py), and summarises the best point per run against the
fixed-time plan with only catalogue phases.

Configurations (all: Envelope, objectives co2 + queue_length, 900 s episodes):
  base        round-3 setup (no since-green input, eps 1.0 -> 0.05 over 1/3)
  smdp        base + semi-Markov discount
  norm        base + reward normalised to ~1 per fixed-time step
  hist        base + detector history of the previous 3 actions
  explore     base + eps 1.0 -> 0.1 over 1/2 of training
  sincegreen  base + time-since-green input
  all         all of the above (round 6)

Usage (from the repository root):
    python tools/ablation.py                          # everything, 3 seeds, 300k steps
    python tools/ablation.py --configs base smdp --seeds 42 43 --steps 100000
    python tools/ablation.py --summary-only           # re-summarise finished runs

Outputs go to runs/ablation/: logs/, pareto/, summary.csv, summary.md, summary.png.
Follow training live with: python tools/watch_runs.py

Weights & Biases (on by default, --no-wandb to switch off): project
"traffic-lights-morl-ablation" with one group per configuration. Each model
gets a "train" run (per-episode returns and SUMO KPIs) and an "evaluate" run
(points table, front plot, best point vs fixed-time); a final "summary" run
holds the comparison table and plot. Without a W&B login (wandb login) the
runs are written offline to runs/ablation/wandb and can be uploaded later
with tools/wandb_sync_ablation.sh.
"""

import argparse
import json
import netrc
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "ablation"

BASE = [
    "--algorithm", "envelope",
    "--reward-components", "co2", "queue_length",
    "--num-seconds", "900",
    "--actuated-exploration-probability", "0",
    "--sumo-backend", "libsumo",
    "--batch-size", "64",
    "--learning-starts", "1000",
    "--epsilon-start", "1.0",
    "--no-observe-since-green",
]
SMDP = ["--smdp-discount"]
NORM = ["--reward-scales", "285000", "100"]
HIST = ["--observation-history", "4"]
SINCE_GREEN = ["--observe-since-green"]


def explore(steps, longer):
    if longer:
        return ["--epsilon-end", "0.1", "--epsilon-decay-steps", str(steps // 2)]
    return ["--epsilon-end", "0.05", "--epsilon-decay-steps", str(steps // 3)]


def config_args(name, steps):
    longer = name in ("explore", "all")
    extra = {
        "base": [],
        "smdp": SMDP,
        "norm": NORM,
        "hist": HIST,
        "explore": [],
        "sincegreen": SINCE_GREEN,
        "all": SMDP + NORM + HIST + SINCE_GREEN,
    }[name]
    return BASE + explore(steps, longer) + extra


CONFIGS = ("base", "smdp", "norm", "hist", "explore", "sincegreen", "all")


def run_name(config, seed):
    return f"ABL_{config}_seed{seed}"


WANDB = {"enabled": False, "project": None, "entity": None}


def wandb_logged_in():
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        return netrc.netrc().authenticators("api.wandb.ai") is not None
    except (FileNotFoundError, netrc.NetrcParseError):
        return False


def setup_wandb(project, entity):
    """Turn W&B on; go offline (no prompt) when this machine is not logged in."""
    WANDB.update(enabled=True, project=project, entity=entity)
    os.environ["WANDB_DIR"] = str(OUT)
    os.environ["WANDB_SILENT"] = "true"
    if not wandb_logged_in():
        os.environ["WANDB_MODE"] = "offline"
        print("W&B: not logged in on this machine; logging offline to "
              f"{OUT / 'wandb'}. Upload later: tools/wandb_sync_ablation.sh")
        return
    try:
        import wandb

        api = wandb.Api()
        owner = entity or api.default_entity
        if not any(p.name == project for p in api.projects(owner)):
            api.create_project(project, owner)
        print(f"W&B: logging to https://wandb.ai/{owner}/{project}")
    except Exception as error:  # the runs create the project anyway
        print(f"W&B: could not prepare the project ({error}); runs will create it.")


def wandb_args(config, seed):
    if not WANDB["enabled"]:
        return []
    args = ["--wandb", "--wandb-project", WANDB["project"], "--wandb-group", config,
            "--wandb-tags", "ablation", config, f"seed{seed}",
            "--wandb-notes", f"Ablation: config '{config}', training seed {seed}."]
    if WANDB["entity"]:
        args += ["--wandb-entity", WANDB["entity"]]
    return args


def log_to_wandb(mode, *extra):
    if not WANDB["enabled"]:
        return
    command = [sys.executable, "tools/wandb_log_eval.py", mode, "--project", WANDB["project"], *extra]
    if WANDB["entity"]:
        command += ["--entity", WANDB["entity"]]
    subprocess.run(command, cwd=ROOT, check=False)


def run_one(config, seed, steps, eval_seeds, points):
    name = run_name(config, seed)
    log = OUT / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    with log.open("w") as handle:
        train = subprocess.run(
            [python, "-u", "train_morl.py", "--model-name", name, "--seed", str(seed),
             "--total-timesteps", str(steps), *config_args(config, steps),
             *wandb_args(config, seed)],
            cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
        )
        if train.returncode:
            return name, f"training failed (see {log})"
        results = sorted(ROOT.glob(f"runs/*/{name}_results.json"), key=lambda p: p.stat().st_mtime)[-1]
        evaluation = subprocess.run(
            [python, "tools/pareto_front.py", str(results), "--seeds", str(eval_seeds),
             "--points", str(points), "--sumo-backend", "libsumo",
             "--output-dir", str(OUT / "pareto")],
            cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
        )
    if evaluation.returncode:
        return name, f"evaluation failed (see {log})"
    front = OUT / "pareto" / f"{name}_pareto_front"
    log_to_wandb("pareto", "--json", f"{front}.json", "--png", f"{front}.png",
                 "--group", config, "--name", f"{name}-eval",
                 "--tags", "ablation", config, f"seed{seed}")
    return name, "ok"


def summarise(configs, seeds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, fixed = [], None
    for config in configs:
        for seed in seeds:
            path = OUT / "pareto" / f"{run_name(config, seed)}_pareto_front.json"
            if not path.exists():
                continue
            data = json.loads(path.read_text())
            fixed = data["fixed_time"]["kpis"]
            best = min(data["points"], key=lambda p: p["kpis"]["total_waiting_vehicle_seconds"])
            k = best["kpis"]
            rows.append({
                "config": config,
                "seed": seed,
                "best_weight": best["label"],
                "waiting_veh_s": k["total_waiting_vehicle_seconds"],
                "co2_kg": k["total_co2_incl_backlog_g"] / 1000,
                "throughput_veh_h": k["throughput_veh_per_h"],
                # a model that only lets a trickle through at most weights is stuck
                "stuck_weights": sum(
                    p["kpis"]["throughput_veh_per_h"] < 500 for p in data["points"]
                ),
                "weights": len(data["points"]),
            })
    if not rows:
        print("No finished runs to summarise yet.")
        return
    import csv

    with (OUT / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fixed_wait = fixed["total_waiting_vehicle_seconds"]
    lines = [
        f"Fixed-time (catalogue phases, native split): waiting {fixed_wait:,.0f} veh·s, "
        f"CO2 {fixed['total_co2_incl_backlog_g'] / 1000:.1f} kg, "
        f"{fixed['throughput_veh_per_h']:,.0f} veh/h",
        "",
        "| Config | Seeds | Best waiting, mean ± sd (veh·s) | vs fixed-time | Best run (veh·s) | Runs better than fixed | Stuck weights |",
        "|---|---|---|---|---|---|---|",
    ]
    stats = []
    for config in configs:
        group = [r for r in rows if r["config"] == config]
        if not group:
            continue
        waits = np.array([r["waiting_veh_s"] for r in group])
        stats.append((config, waits))
        lines.append(
            f"| {config} | {len(group)} | {waits.mean():,.0f} ± {waits.std():,.0f} | "
            f"{100 * (waits.mean() / fixed_wait - 1):+.0f}% | {waits.min():,.0f} | "
            f"{int((waits < fixed_wait).sum())}/{len(group)} | "
            f"{sum(r['stuck_weights'] for r in group)}/{sum(r['weights'] for r in group)} |"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for index, (config, waits) in enumerate(stats):
        ax.scatter(np.full(len(waits), index), waits, color="#1f6feb", zorder=3)
        ax.plot([index - 0.25, index + 0.25], [waits.mean()] * 2, color="black")
    ax.axhline(fixed_wait, color="#d1242f", linestyle="--", label="fixed-time (catalogue phases)")
    ax.set_xticks(range(len(stats)), [s[0] for s in stats])
    ax.set_yscale("log")
    ax.set_ylabel("Best total waiting per run (veh·s, log)")
    ax.set_title("Ablation: best point per training seed (dots) and mean (bar); lower is better")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "summary.png", dpi=150)
    print(f"Saved {OUT / 'summary.md'}, summary.csv and summary.png")
    log_to_wandb("summary", "--folder", str(OUT), "--tags", "ablation", "summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--eval-seeds", type=int, default=10)
    parser.add_argument("--points", type=int, default=11)
    parser.add_argument("--parallel", type=int, default=8, help="Runs at the same time.")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True,
                        help="Log to Weights & Biases (offline if not logged in).")
    parser.add_argument("--wandb-project", default="traffic-lights-morl-ablation")
    parser.add_argument("--wandb-entity", default=None)
    args = parser.parse_args()
    if args.wandb:
        setup_wandb(args.wandb_project, args.wandb_entity)

    if not args.summary_only:
        jobs = [(c, s) for c in args.configs for s in args.seeds]
        print(f"{len(jobs)} runs, {args.parallel} at a time; logs in {OUT / 'logs'}")
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futures = [pool.submit(run_one, c, s, args.steps, args.eval_seeds, args.points) for c, s in jobs]
            for future in futures:
                name, status = future.result()
                print(f"{name}: {status}", flush=True)
    summarise(args.configs, args.seeds)


if __name__ == "__main__":
    main()
