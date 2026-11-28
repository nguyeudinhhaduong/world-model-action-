"""Export tables/plots from actual PRO validation results, without selecting a winner."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean as average

from talp10_protocol import write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    files = sorted(args.results.glob("*_validation.json"))
    if not files:
        raise FileNotFoundError("No PRO validation JSONs")
    reports = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if len({r["signature"] for r in reports})!=1:
        raise ValueError("Refusing to aggregate differing protocols")
    rows = []
    for r in reports:
        dataset = r["data"]["dataset_id"]
        for mode,s in r["evaluation"]["summary"].items():
            ci = s.get("paired_delta_ci_seed",(None,None))
            returns = r["evaluation"]["modes"][mode]["returns"]
            rows.append({"dataset":dataset,"mode":mode,"raw_return_mean":average(average(v) for v in returns),
                         "norm_mean":s["norm_mean"],
                         "paired_delta_norm":s.get("paired_delta_norm"),"delta_ci_low":ci[0],"delta_ci_high":ci[1],
                         "seeds_improved":s.get("seeds_improved"),
                         "termination_rate":s["terminal_rate"],"edit_rate":s["edit_rate"],
                         "paired_episode_delta_p05":s.get("paired_episode_delta_p05"),
                         "training_seeds":len(r["config"]["seeds"]),"resets_per_seed":r["config"]["eval_episodes"]})
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"pilot_summary.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write_json(args.out/"analysis_manifest.json",{"protocol_signature":reports[0]["signature"],
        "inputs":[str(f.resolve()) for f in files],"status":"exploratory pilot; no mode selected by this exporter",
        "ci_unit":"training seed conditional on fixed paired online reset panel","rows":rows})
    modes = [m for m in reports[0]["evaluation"]["summary"] if m!="task"]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        # Keep the table usable when an optional plotting installation is broken.
        import altair as alt
        delta_rows = [r for r in rows if r["mode"]!="task"]
        cfg = reports[0]["config"]
        base = alt.Chart(alt.Data(values=delta_rows)).encode(
            y=alt.Y("mode:N",sort=modes,title=None))
        rules = base.mark_rule(color="#777777").encode(
            x=alt.X("delta_ci_low:Q",title="Paired normalized return change vs task"),x2="delta_ci_high:Q")
        points = base.mark_point(filled=True,size=70).encode(x="paired_delta_norm:Q",
            color=alt.condition("indexof(datum.mode, 'guard') === 0",alt.value("#276F9E"),alt.value("#777777")),
            tooltip=["dataset:N","mode:N","paired_delta_norm:Q","delta_ci_low:Q","delta_ci_high:Q","edit_rate:Q"])
        zero = alt.Chart(alt.Data(values=delta_rows)).mark_rule(color="#B44134",strokeDash=[4,4]).encode(x=alt.datum(0))
        chart = (rules+points+zero).properties(width=350,height=260).facet(column=alt.Column("dataset:N",title=None)).properties(
            title=f"Exploratory CPU pilot: {len(cfg['seeds'])} seeds, {cfg['eval_episodes']} paired resets/seed; fixed-panel seed CI")
        chart.save(str(args.out/"pilot_effects.html"))
        chart.save(str(args.out/"pilot_effects.vl.json"))
        print(f"Matplotlib unavailable ({exc}); saved Altair HTML and Vega-Lite specification")
        print(args.out/"pilot_summary.csv")
        return
    fig,axes = plt.subplots(1,len(reports),figsize=(5*len(reports),4.5),squeeze=False,sharey=True)
    for ax,r in zip(axes[0],reports):
        for y,mode in enumerate(modes):
            s = r["evaluation"]["summary"][mode]; mean = s["paired_delta_norm"]; lo,hi = s["paired_delta_ci_seed"]
            color = "#276F9E" if mode.startswith("guard") else "#777777"
            ax.plot([lo,hi],[y,y],color=color,linewidth=2)
            ax.plot(mean,y,"o",color=color,markersize=6)
        ax.axvline(0,color="#B44134",linestyle="--",linewidth=1)
        ax.set_yticks(range(len(modes)),modes); ax.invert_yaxis()
        ax.set_title(r["data"]["dataset_id"].replace("mujoco/", ""))
        ax.set_xlabel("Paired normalized return change vs task (95% seed CI)")
        ax.grid(axis="x",alpha=.15)
        for side in ("top","right"): ax.spines[side].set_visible(False)
    cfg = reports[0]["config"]
    fig.suptitle(f"Exploratory CPU pilot: {len(cfg['seeds'])} training seeds, {cfg['eval_episodes']} paired resets per seed",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(args.out/"pilot_effects.png",dpi=180)
    fig.savefig(args.out/"pilot_effects.pdf")
    print(args.out/"pilot_summary.csv")
    print(args.out/"pilot_effects.pdf")


if __name__=="__main__":
    main()
