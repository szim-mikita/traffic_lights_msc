"""Evaluate a trained MORL policy family at many preferences and plot its front.

A multi-objective agent is a family of policies, one per preference. This
script evaluates the family on the same held-out traffic seeds at several
preferences and places the resulting points next to the native fixed-time
plan, in SUMO KPIs (total waiting time and CO2 including the insertion
backlog) and in returns:

- Envelope: weight vectors spread over the simplex (``--points``),
- PCN/LCN: each saved replay return (with its horizon) as the desired return.

Usage:
    python tools/pareto_front.py runs/<date>/<run>_results.json \
        --seeds 10 --points 11 --sumo-backend libsumo
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import compare_morl  # noqa: E402
from morl_adapters import get_adapter  # noqa: E402

X_KPI = "total_waiting_vehicle_seconds"
Y_KPI = "total_co2_incl_backlog_g"
KPI_LABELS = {
    "total_waiting_vehicle_seconds": "Total waiting incl. backlog (vehicle·s)",
    "total_co2_incl_backlog_g": "CO2 incl. backlog idling (g)",
    "main_waiting_vehicle_seconds": "Main-road waiting (vehicle·s)",
    "side_waiting_vehicle_seconds": "Side-road waiting (vehicle·s)",
    "side_max_wait_s": "Longest side-road wait (s)",
    "throughput_veh_per_h": "Throughput (veh/h, higher is better)",
    "mean_speed_mps": "Mean approach speed (m/s, higher is better)",
}


def preferences(adapter_name, results, points):
    """(label, preference) pairs covering the policy family."""
    dim = len(results["environment"]["reward_components"])
    if adapter_name == "envelope":
        if dim == 2:
            grid = [np.asarray([1 - a, a]) for a in np.linspace(0, 1, points)]
        else:
            rng = np.random.default_rng(0)
            grid = list(np.eye(dim)) + list(rng.dirichlet(np.ones(dim), points - dim))
        return [
            (f"w={np.round(w, 2).tolist()}", {"weights": w.astype(np.float32)})
            for w in grid
        ]
    evaluation = results["evaluation"]
    returns = np.asarray(evaluation["replay_returns"], dtype=np.float32)
    horizons = evaluation.get("replay_horizons") or [None] * len(returns)
    if horizons[0] is None:
        raise ValueError("PCN/LCN results need replay_horizons (retrain with this code).")
    return [
        (
            f"R={np.round(r, 0).tolist()}",
            {"desired_return": r, "desired_horizon": np.float32(h)},
        )
        for r, h in zip(returns, horizons)
    ]


def evaluate(results, model, adapter, preference, seeds, simulation_time, flow_range,
             max_return, reward_components=None):
    kpis, returns = [], []
    for seed in seeds:
        episode_return, _, _, episode_kpis = compare_morl.run_episode(
            results, model, adapter, seed, simulation_time, flow_range,
            preference, max_return, "0", reward_components=reward_components,
        )
        kpis.append(episode_kpis)
        returns.append(episode_return.tolist())
    mean = {name: float(np.mean([k[name] for k in kpis])) for name in kpis[0]}
    return mean, np.mean(returns, axis=0).tolist()


def non_dominated(points):
    """Mask of points not dominated when minimising both coordinates."""
    points = np.asarray(points)
    return np.array([
        not any(np.all(q <= p) and np.any(q < p) for q in points) for p in points
    ])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("results", type=Path)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=100)
    parser.add_argument("--points", type=int, default=11)
    parser.add_argument("--num-seconds", type=int, default=None)
    parser.add_argument("--sumo-backend", choices=("traci", "libsumo"), default="traci")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--fixed-baseline",
        choices=("catalogue", "native"),
        default="catalogue",
        help="Fixed-time point: catalogue phases with native splits, or native program.",
    )
    parser.add_argument("--x-kpi", default=None, help="Defaults by objectives.")
    parser.add_argument("--y-kpi", default=None)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="tools/fixed_split_baseline.py output to draw as a fixed-time curve.",
    )
    args = parser.parse_args()
    global X_KPI, Y_KPI

    compare_morl.SUMO_BACKEND = args.sumo_backend
    compare_morl.BASELINE = args.fixed_baseline
    results = json.loads(args.results.read_text(encoding="utf-8"))
    training, environment = results["training"], results["environment"]
    adapter = get_adapter(training.get("algorithm", "pcn"))
    simulation_time = args.num_seconds or environment.get("simulation_time") or 900
    flow_range = tuple(environment.get("flow_range") or (100, 600))
    max_return = np.asarray(training["max_return"], dtype=np.float32)
    checkpoint = args.model_path or ROOT / results["model_path"]

    model_env = compare_morl.build_env(results, simulation_time, flow_range)
    try:
        config = adapter.comparison_config(training)
        if "scaling_factor" in config:
            config["scaling_factor"] = np.asarray(config["scaling_factor"], dtype=np.float32)
        model = adapter.create_agent(model_env, config)
        adapter.load(model, checkpoint)
    finally:
        model_env.close()

    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    components = tuple(environment["reward_components"])
    shared = compare_morl.comparison_objectives(components)
    if "main_waiting" in components and "side_max_wait" in components:
        X_KPI, Y_KPI = "main_waiting_vehicle_seconds", "side_max_wait_s"
    X_KPI, Y_KPI = args.x_kpi or X_KPI, args.y_kpi or Y_KPI
    rows = []
    for label, preference in preferences(adapter.name, results, args.points):
        kpis, returns = evaluate(results, model, adapter, preference, seeds,
                                 simulation_time, flow_range, max_return)
        rows.append({"label": label, "kpis": kpis, "returns": returns})
        print(f"{label:40s} {X_KPI}={kpis[X_KPI]:9.0f}  {Y_KPI}={kpis[Y_KPI]:9.0f}  "
              f"CO2={kpis['total_co2_incl_backlog_g'] / 1000:6.1f} kg  "
              f"thr={kpis.get('throughput_veh_per_h', 0):5.0f}/h")
    fixed_kpis, fixed_returns = evaluate(results, None, adapter, {}, seeds, simulation_time,
                                         flow_range, max_return, reward_components=shared)
    print(f"{'fixed-time':40s} {X_KPI}={fixed_kpis[X_KPI]:9.0f}  {Y_KPI}={fixed_kpis[Y_KPI]:9.0f}  "
          f"CO2={fixed_kpis['total_co2_incl_backlog_g'] / 1000:6.1f} kg  "
          f"thr={fixed_kpis.get('throughput_veh_per_h', 0):5.0f}/h")

    points = [(r["kpis"][X_KPI], r["kpis"][Y_KPI]) for r in rows]
    front = non_dominated(points)
    fixed_point = (fixed_kpis[X_KPI], fixed_kpis[Y_KPI])
    dominated_by_fixed = [
        all(np.asarray(fixed_point) <= np.asarray(p)) and fixed_point != p for p in points
    ]

    name = Path(results["model_path"]).stem
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / f"{name}_pareto_front.json"
    out_json.write_text(json.dumps({
        "source_results": str(args.results),
        "seeds": seeds,
        "x_kpi": X_KPI,
        "y_kpi": Y_KPI,
        "points": [
            {**row, "non_dominated": bool(nd), "dominated_by_fixed_time": bool(df)}
            for row, nd, df in zip(rows, front, dominated_by_fixed)
        ],
        "fixed_time": {"kpis": fixed_kpis, "returns": fixed_returns},
    }, indent=2) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 5))
    xs, ys = np.asarray(points).T
    ax.scatter(xs[~front], ys[~front], color="#9aa5b1", label=f"{adapter.name.upper()} (dominated)")
    ax.scatter(xs[front], ys[front], color="#1f6feb", label=f"{adapter.name.upper()} front")
    ax.scatter(*fixed_point, marker="*", s=220, color="#d1242f", label=compare_morl.BASELINE_LABELS[compare_morl.BASELINE])
    if args.baseline:
        splits = sorted(
            json.loads(args.baseline.read_text())["splits"],
            key=lambda split: split["kpis"][X_KPI],
        )
        bx = [s["kpis"][X_KPI] for s in splits]
        by = [s["kpis"][Y_KPI] for s in splits]
        ax.plot(bx, by, "s--", color="#d1242f", alpha=0.6, ms=4,
                label="Fixed-time plans, catalogue phases (main/side green s)")
        for s, x, y in zip(splits, bx, by):
            ax.annotate(f"{s['main_green_s']}/{s['side_green_s']}", (x, y), fontsize=7,
                        xytext=(3, 3), textcoords="offset points", color="#d1242f")
    ax.set_xlabel(KPI_LABELS.get(X_KPI, X_KPI))
    ax.set_ylabel(KPI_LABELS.get(Y_KPI, Y_KPI))
    ax.set_title(f"{name}: {len(seeds)} held-out seeds, lower-left is better")
    ax.grid(alpha=0.3)
    ax.legend()
    out_png = args.output_dir / f"{name}_pareto_front.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Points not dominated by fixed-time: {sum(not d for d in dominated_by_fixed)}/{len(points)}")
    print(f"Saved {out_json}\nSaved {out_png}")


if __name__ == "__main__":
    main()
