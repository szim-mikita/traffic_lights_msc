"""Compare controllers across controlled traffic states (main/side demand grid).

Each cell fixes the per-lane demand of the main road and of the side road
(veh/h per lane) instead of drawing it at random, runs every controller on
the same seeds, and records SUMO KPIs. The heatmaps show where a learned
policy beats the fixed-time plan (catalogue phases, native splits) and where
it loses.

Usage:
    python tools/traffic_states.py \
        --policy runs/<date>/<run>_results.json:0,1 \
        --policy runs/<date>/<other>_results.json:0.1,0.9 \
        --seeds 5 --sumo-backend libsumo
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

MAIN_FLOWS = (150, 300, 450, 600)
SIDE_FLOWS = (100, 250, 400, 550)
METRICS = {
    "total_waiting_vehicle_seconds": "Total waiting incl. backlog (veh·s)",
    "total_co2_incl_backlog_g": "CO2 incl. backlog (g)",
    "throughput_veh_per_h": "Throughput (veh/h)",
}


def load_policy(spec, simulation_time):
    path, _, weights = spec.partition(":")
    results = json.loads(Path(path).read_text(encoding="utf-8"))
    adapter = get_adapter(results["training"].get("algorithm", "pcn"))
    env = compare_morl.build_env(results, simulation_time, (100, 600))
    try:
        config = adapter.comparison_config(results["training"])
        if "scaling_factor" in config:
            config["scaling_factor"] = np.asarray(config["scaling_factor"], dtype=np.float32)
        model = adapter.create_agent(env, config)
        adapter.load(model, ROOT / results["model_path"])
    finally:
        env.close()
    w = [float(x) for x in weights.split(",")] if weights else None
    preference = adapter.evaluation_preference(results["training"], results["evaluation"], None, w)
    label = f"{Path(results['model_path']).stem}" + (f" w={w}" if w else "")
    return label, results, adapter, model, preference


def episode(results, adapter, model, preference, seed, flows, simulation_time):
    env = compare_morl.build_env(results, simulation_time, (100, 600))
    try:
        base = env.unwrapped
        observation, _ = env.reset(seed=seed, options={"group_flows": flows})
        if model is None:
            base.activate_catalogue_fixed_time(base.native_plan())
        max_return = np.asarray(results["training"]["max_return"], dtype=np.float32)
        done, info = False, {}
        while not done:
            if model is None:
                observation, reward, terminated, truncated, info = base.step_fixed_time()
            else:
                action = adapter.select_action(model, observation, preference)
                observation, reward, terminated, truncated, info = env.step(action)
                preference = adapter.advance_preference(preference, reward, max_return)
            done = terminated or truncated
        return info["episode_kpis"]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", action="append", required=True,
                        help="results.json[:comma-separated Envelope weights]")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--first-seed", type=int, default=100)
    parser.add_argument("--num-seconds", type=int, default=900)
    parser.add_argument("--sumo-backend", choices=("traci", "libsumo"), default="traci")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "traffic_states")
    args = parser.parse_args()
    compare_morl.SUMO_BACKEND = args.sumo_backend

    policies = [load_policy(spec, args.num_seconds) for spec in args.policy]
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    reference_results = policies[0][1]
    table = {}
    for main_flow in MAIN_FLOWS:
        for side_flow in SIDE_FLOWS:
            flows = {"main": main_flow, "side": side_flow}
            cell = {}
            runs = [("Fixed-time (catalogue phases, 42/41 s)", reference_results, None, None, None)]
            runs += [(label, res, ad, mo, pref) for label, res, ad, mo, pref in policies]
            for label, res, ad, mo, pref in runs:
                kpis = [episode(res, ad, mo, pref, s, flows, args.num_seconds) for s in seeds]
                cell[label] = {m: float(np.mean([k[m] for k in kpis])) for m in METRICS}
            table[f"{main_flow}/{side_flow}"] = cell
            fixed = cell[runs[0][0]]["total_waiting_vehicle_seconds"]
            print(f"main {main_flow}/lane, side {side_flow}/lane: fixed {fixed:8.0f} veh·s | " + " | ".join(
                f"{label[:28]} {100 * (cell[label]['total_waiting_vehicle_seconds'] / fixed - 1):+5.0f}%"
                for label, *_ in policies))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "traffic_states.json").write_text(json.dumps(
        {"main_flows": MAIN_FLOWS, "side_flows": SIDE_FLOWS, "seeds": list(seeds), "cells": table}, indent=2) + "\n")

    fixed_label = "Fixed-time (catalogue phases, 42/41 s)"
    n = len(policies)
    fig, axes = plt.subplots(2, n + 1, figsize=(4.2 * (n + 1), 7.5))
    axes = np.asarray(axes).reshape(2, n + 1)
    for row, metric in enumerate(("total_waiting_vehicle_seconds", "total_co2_incl_backlog_g")):
        grid = np.array([[table[f"{m}/{s}"][fixed_label][metric] for s in SIDE_FLOWS] for m in MAIN_FLOWS])
        ax = axes[row, 0]
        im = ax.imshow(grid, cmap="viridis", origin="lower")
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"Fixed-time: {METRICS[metric]}", fontsize=8)
        for col, (label, *_) in enumerate(policies, start=1):
            change = np.array([[100 * (table[f"{m}/{s}"][label][metric] / table[f"{m}/{s}"][fixed_label][metric] - 1)
                                for s in SIDE_FLOWS] for m in MAIN_FLOWS])
            ax = axes[row, col]
            limit = max(10, np.nanmax(np.abs(change)))
            im = ax.imshow(change, cmap="RdYlGn_r", vmin=-limit, vmax=limit, origin="lower")
            for i in range(len(MAIN_FLOWS)):
                for j in range(len(SIDE_FLOWS)):
                    ax.text(j, i, f"{change[i, j]:+.0f}%", ha="center", va="center", fontsize=7)
            fig.colorbar(im, ax=ax, fraction=0.046)
            ax.set_title(f"{label}\nvs fixed-time ({'waiting' if row == 0 else 'CO2'}; green = better)", fontsize=7)
        for ax in axes[row]:
            ax.set_xticks(range(len(SIDE_FLOWS)), SIDE_FLOWS)
            ax.set_yticks(range(len(MAIN_FLOWS)), MAIN_FLOWS)
            ax.set_xlabel("Side-road demand (veh/h per lane)", fontsize=7)
            ax.set_ylabel("Main-road demand (veh/h per lane)", fontsize=7)
    fig.suptitle(f"Controllers across traffic states ({args.seeds} seeds per cell, {args.num_seconds} s)")
    fig.tight_layout()
    out = args.output_dir / "traffic_states.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
