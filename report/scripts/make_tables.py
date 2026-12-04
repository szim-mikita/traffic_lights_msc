"""Build the result tables (CSV + Markdown + LaTeX) in report/tables."""
import glob

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import DATA, TAB, best_point, load_json, model_name, pareto_files, pretty


def write(df: pd.DataFrame, name: str, caption: str) -> None:
    df.to_csv(TAB / f"{name}.csv", index=False)
    cols = list(df.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    (TAB / f"{name}.md").write_text(f"**{caption}**\n\n" + "\n".join(md) + "\n")
    esc = lambda s: str(s).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("#", r"\#")  # noqa: E731
    tex = [r"\begin{table}[ht]", r"\centering", r"\small", rf"\caption{{{esc(caption)}}}", rf"\label{{tab:{name}}}",
           r"\begin{tabular}{" + "l" * len(cols) + "}", r"\hline", " & ".join(esc(c) for c in cols) + r" \\", r"\hline"]
    tex += [" & ".join(esc(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (TAB / f"{name}.tex").write_text("\n".join(tex) + "\n")
    print("wrote", TAB / f"{name}.csv")


def pct(a, b):
    return f"{100 * (a / b - 1):+.1f}%"


# T2 - best preference of every trained model vs its fixed-time baseline (10 held-out seeds)
rows = []
for rnd, baseline in (("round3", "native"), ("round5", "catalogue phases"), ("round6", "catalogue phases")):
    for path in pareto_files(rnd):
        front = load_json(path)
        best, ft = best_point(front)["kpis"], front["fixed_time"]["kpis"]
        pts = front["points"]
        rows.append({
            "Model": pretty(model_name(path)),
            "Best preference": best_point(front)["label"],
            "Waiting (veh·s)": f"{best['total_waiting_vehicle_seconds']:,.0f}",
            "vs fixed": pct(best["total_waiting_vehicle_seconds"], ft["total_waiting_vehicle_seconds"]),
            "CO2 (kg)": f"{best['total_co2_incl_backlog_g'] / 1000:.1f}",
            "vs fixed CO2": pct(best["total_co2_incl_backlog_g"], ft["total_co2_incl_backlog_g"]),
            "Arrived veh.": f"{best['arrived_vehicles']:.0f}",
            "Fixed-time baseline": f"{baseline} ({ft['total_waiting_vehicle_seconds']:,.0f} veh·s)",
            "Non-dominated prefs": f"{sum(not p['dominated_by_fixed_time'] for p in pts)}/{len(pts)}",
        })
write(pd.DataFrame(rows), "table2_best_models",
      "Best preference of every trained model vs fixed-time (mean of 10 held-out traffic seeds, 900 s, incl. insertion backlog)")

# T1 - overview of the experimental rounds
def best_of(rnd, prefix):
    out = []
    for path in pareto_files(rnd):
        if path.name.startswith(prefix):
            front = load_json(path)
            out.append(best_point(front)["kpis"]["total_waiting_vehicle_seconds"]
                       / front["fixed_time"]["kpis"]["total_waiting_vehicle_seconds"])
    return out


overview = [
    ("1 pilot", "PCN, Envelope", "co2 + queue (old KPIs)", "30k", "1", "actuated exploration; PCN picks SUMO-actuated action 94% of time", "worse than fixed-time (2x waiting)"),
    ("2 long", "PCN, Envelope", "co2 + queue (old KPIs)", "300k", "3", "no actuated exploration; Envelope never switches", "all worse than fixed-time"),
    ("2b sweep", "Envelope", "co2 + queue", "100k", "6 configs", "hyper-parameters do not fix the stuck policy", "root cause: insertion backlog invisible"),
]
for label, algo, obj, steps, nseeds, rnd, prefix, note in (
    ("3", "Envelope", "co2 + queue, incl. insertion backlog (vehicles waiting to enter)", "300k", "3", "round3", "ENVELOPE_r3", "first configuration that beats fixed-time"),
    ("3", "PCN", "co2 + queue, incl. insertion backlog (vehicles waiting to enter)", "300k", "3", "round3", "PCN_r3", "does not generalise from 8 training scenarios"),
    ("4", "Envelope", "main wait + side max wait (+co2)", "300k", "3+3", "round4", "ENVELOPE_r4", "collapses to the two extremes"),
    ("5A", "Envelope", "co2 + queue, +since-green input", "300k", "2", "round5", "ENVELOPE_r5_A", "no gain"),
    ("5B", "Envelope", "same, 64 units", "1M", "2", "round5", "ENVELOPE_r5_B", "collapse after ~400k steps"),
    ("5C", "Envelope", "same, 256 units", "1M", "2", "round5", "ENVELOPE_r5_C", "seed 43 at parity with fixed-time"),
    ("6", "Envelope", "SMDP discount + normalisation + history", "300k", "5", "round6", "ENVELOPE_r6", "2/5 seeds collapse"),
):
    if rnd == "round4":
        result = "no preference beats fixed-time front"
    else:
        r = best_of(rnd, prefix)
        result = f"best/fixed = {min(r):.2f} (median {np.median(r):.2f})"
    overview.append((label, algo, obj, steps, nseeds, note, result))
write(pd.DataFrame(overview, columns=["Round", "Algorithm", "Objectives / change", "Steps", "Seeds", "Observation", "Result (waiting ratio, <1 better)"]),
      "table1_rounds_overview", "Overview of the experimental rounds")

# T3 - demand-grid results for the two most relevant models
FIXED_KEY = "Fixed-time (catalogue phases, 42/41 s)"
g3 = load_json(DATA / "traffic_states" / "grid_round3_seeds100-104.json")
g5 = load_json(DATA / "traffic_states" / "grid_round5_seeds200-204.json")
rows = []
for key in g5["cells"]:
    m, s = key.split("/")
    c3, c5 = g3["cells"][key], g5["cells"][key]
    rows.append({
        "Main flow": m, "Side flow": s,
        "Fixed waiting (s100-104)": f"{c3[FIXED_KEY]['total_waiting_vehicle_seconds']:,.0f}",
        "R3 s43 (s100-104)": pct(c3["ENVELOPE_r3_seed43 w=[0.0, 1.0]"]["total_waiting_vehicle_seconds"], c3[FIXED_KEY]["total_waiting_vehicle_seconds"]),
        "R3 s43 (s200-204)": pct(c5["ENVELOPE_r3_seed43 w=[0.0, 1.0]"]["total_waiting_vehicle_seconds"], c5[FIXED_KEY]["total_waiting_vehicle_seconds"]),
        "R5C s43": pct(c5["ENVELOPE_r5_C1M_h256_seed43 w=[0.1, 0.9]"]["total_waiting_vehicle_seconds"], c5[FIXED_KEY]["total_waiting_vehicle_seconds"]),
        "R3 s43 CO2 (s200-204)": pct(c5["ENVELOPE_r3_seed43 w=[0.0, 1.0]"]["total_co2_incl_backlog_g"], c5[FIXED_KEY]["total_co2_incl_backlog_g"]),
    })
write(pd.DataFrame(rows), "table3_traffic_states",
      "Waiting change vs fixed-time (catalogue phases, 42/41 s) per demand state (veh/h/lane); 5 traffic seeds per cell")

# T4 - non-dominated fixed-time plans
plans = load_json(DATA / "fixed_split_baseline.json")["all_plans"]
rows = [{"Main green (s)": p["main_green_s"], "Side green (s)": p["side_green_s"],
         "Main waiting (veh·s)": f"{p['kpis']['main_waiting_vehicle_seconds']:,.0f}",
         "Longest side wait (s)": f"{p['kpis']['side_max_wait_s']:.0f}",
         "CO2 (kg)": f"{p['kpis']['total_co2_incl_backlog_g'] / 1000:.1f}",
         "Throughput (veh/h)": f"{p['kpis']['throughput_veh_per_h']:,.0f}"}
        for p in sorted(plans, key=lambda p: p["kpis"]["main_waiting_vehicle_seconds"]) if p["non_dominated"]]
write(pd.DataFrame(rows), "table4_fixed_time_front", "Non-dominated fixed-time plans with catalogue phases (10 traffic seeds)")

# T5 - paired statistics on 20 seeds
rows = []
for path in sorted(glob.glob(str(DATA / "comparisons" / "*_r3_*_paired.csv"))):
    df = pd.read_csv(path)
    run = path.rsplit("/", 1)[1].replace("_vs_fixed_time_paired.csv", "")
    fx = df[df.policy.str.contains("fixed")].set_index("seed")
    rl = df[~df.policy.str.contains("fixed")].set_index("seed")
    fx = fx.loc[rl.index]
    for kpi, name in (("kpi_total_waiting_vehicle_seconds", "waiting"), ("kpi_total_co2_incl_backlog_g", "CO2")):
        d = rl[kpi] / fx[kpi] - 1
        rows.append({"Model": pretty(run), "KPI": name, "RL mean": f"{rl[kpi].mean():,.0f}", "Fixed mean": f"{fx[kpi].mean():,.0f}",
                     "Median change": f"{100 * d.median():+.1f}%", "RL better on seeds": f"{(d < 0).sum()}/{len(d)}",
                     "Wilcoxon p": f"{wilcoxon(rl[kpi], fx[kpi]).pvalue:.3g}"})
write(pd.DataFrame(rows), "table5_paired_statistics",
      "Round 3 at default preference vs native fixed-time, paired on 20 held-out traffic seeds")

# T6 - hyper-parameters of the key configurations
rows = []
for name in ("ENVELOPE_r3_seed43", "PCN_r3_seed43", "ENVELOPE_r5_C1M_h256_seed43", "ENVELOPE_r6_smdp_norm_hist_seed46"):
    res = load_json(DATA / "training_results" / f"{name}_results.json")
    t, e = res["training"], res["environment"]
    rows.append({"Model": pretty(name), "Objectives": "+".join(e["reward_components"]),
                 "Steps": f"{t['total_timesteps']:,}", "Hidden": t.get("hidden_dim"), "LR": t.get("learning_rate"),
                 "Gamma": t.get("gamma"), "Batch": t.get("batch_size"),
                 "Epsilon": f"{t.get('epsilon_start')}->{t.get('epsilon_end')} / {t.get('epsilon_decay_steps')}",
                 "Reward scales": e.get("reward_scales"), "Min green (s)": e.get("min_green_time"),
                 "Episode (s)": e.get("simulation_time"), "Demand (veh/h/lane)": e.get("flow_range")})
write(pd.DataFrame(rows), "table6_hyperparameters", "Training configuration of the key models")
