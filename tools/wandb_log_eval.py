"""Log evaluation results to Weights & Biases.

Two modes:
  pareto   one tools/pareto_front.py output (JSON + PNG) as an "evaluate" run:
           a table of every weight/target point, the plot, best point and the
           fixed-time reference.
  summary  an ablation summary (summary.csv + summary.png) as a "summary" run.

Respects WANDB_MODE (e.g. offline) and WANDB_DIR from the environment.
"""

import argparse
import csv
import json
from pathlib import Path

import wandb


def log_pareto(args):
    data = json.loads(args.json.read_text())
    fixed = data["fixed_time"]["kpis"]
    columns = ["preference", "waiting_veh_s", "co2_kg", "throughput_veh_h",
               "main_waiting_veh_s", "side_max_wait_s", "non_dominated"]
    table = wandb.Table(columns=columns)
    for point in data["points"]:
        k = point["kpis"]
        table.add_data(
            point["label"], k["total_waiting_vehicle_seconds"],
            k["total_co2_incl_backlog_g"] / 1000, k.get("throughput_veh_per_h"),
            k.get("main_waiting_vehicle_seconds"), k.get("side_max_wait_s"),
            point.get("non_dominated"),
        )
    best = min(data["points"], key=lambda p: p["kpis"]["total_waiting_vehicle_seconds"])["kpis"]
    run = wandb.init(project=args.project, entity=args.entity, group=args.group,
                     name=args.name, job_type="evaluate", tags=args.tags,
                     config={"source_results": data.get("source_results"),
                             "eval_seeds": data.get("seeds")})
    run.log({
        "evaluation/points": table,
        "evaluation/front": wandb.Image(str(args.png)) if args.png and args.png.exists() else None,
    })
    run.summary.update({
        "best/waiting_veh_s": best["total_waiting_vehicle_seconds"],
        "best/co2_kg": best["total_co2_incl_backlog_g"] / 1000,
        "best/throughput_veh_h": best.get("throughput_veh_per_h"),
        "fixed_time/waiting_veh_s": fixed["total_waiting_vehicle_seconds"],
        "fixed_time/co2_kg": fixed["total_co2_incl_backlog_g"] / 1000,
        "fixed_time/throughput_veh_h": fixed.get("throughput_veh_per_h"),
        "best_vs_fixed/waiting_pct": 100 * (best["total_waiting_vehicle_seconds"]
                                            / fixed["total_waiting_vehicle_seconds"] - 1),
        "points_not_dominated_by_fixed": sum(not p.get("dominated_by_fixed_time", False)
                                              for p in data["points"]),
    })
    run.finish()


def log_summary(args):
    folder = args.folder
    with (folder / "summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    table = wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows])
    run = wandb.init(project=args.project, entity=args.entity, name=args.name or "ablation-summary",
                     job_type="summary", tags=args.tags)
    run.log({"ablation/runs": table,
             "ablation/summary_plot": wandb.Image(str(folder / "summary.png"))})
    if (folder / "summary.md").exists():
        run.summary["ablation/summary_markdown"] = (folder / "summary.md").read_text()
    run.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("pareto", "summary"))
    parser.add_argument("--json", type=Path)
    parser.add_argument("--png", type=Path)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--project", default="traffic-lights-morl-ablation")
    parser.add_argument("--entity", default=None)
    parser.add_argument("--group", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--tags", nargs="+", default=None)
    args = parser.parse_args()
    log_pareto(args) if args.mode == "pareto" else log_summary(args)


if __name__ == "__main__":
    main()
