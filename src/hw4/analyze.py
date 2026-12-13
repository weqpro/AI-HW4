"""Collect every val result into tables and figures for the report appendix.

    python -m src.hw4.analyze

Writes (Claude Code may read these; they contain no problem text)
  outputs/analysis/results.md        model x strategy accuracy with 95% CI, error categories, time
  outputs/analysis/per_skill.md      per-skill accuracy for the key runs
  outputs/analysis/comparisons.md    paired tests: fine-tuned vs best prompting, and more
  outputs/analysis/training.md       teacher / synthetic / training summaries
  outputs/analysis/*.png             figures (also copied to docs/assets/ for GitHub Pages)
Writes (human-only, contains problem text)
  outputs/raw/error_samples.md       wrong answers by skill and category, for your own error analysis
"""
from __future__ import annotations

import json
import random
import shutil

import pandas as pd

from src.hw4eval import score as referee
from .config import ANALYSIS_DIR, DOCS_DIR, METRICS_DIR, PREDS_DIR, RAW_DIR, ensure_dirs

BASE_TAGS = {"gemma", "mamay"}
REFERENCE_TAGS = {"qwen8", "qwen4"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # validated categorical slots 1-4
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CATEGORY_ORDER = ["format_only", "typical_wrong", "no_answer", "other_wrong"]


def load_results() -> pd.DataFrame:
    rows = []
    for f in sorted(METRICS_DIR.glob("*.json")):
        if any(f.name.endswith(s) for s in (".gen.json", ".train.json", "_stats.json")):
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        if m.get("split") != "val" or "__" not in m["run"] or "__lim" in m["run"]:
            continue
        tag, strategy = m["run"].split("__", 1)
        gen_file = METRICS_DIR / f"{m['run'].removesuffix('_fb')}.gen.json"
        gen = json.loads(gen_file.read_text()) if gen_file.exists() else {}
        rows.append({"run": m["run"], "n": m["n"], "model": tag, "strategy": strategy, "acc": m["accuracy"],
                     "ci_lo": m["ci95"][0], "ci_hi": m["ci95"][1], **m["categories"],
                     "seconds": gen.get("seconds"), "samples": gen.get("samples_per_row"),
                     "kind": "reference" if tag in REFERENCE_TAGS else ("base" if tag in BASE_TAGS else "fine-tuned")})
    return pd.DataFrame(rows)


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)) + "\n"


def style_axes(ax) -> None:
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped_bars(path, labels: list[str], series: dict[str, list[float]], title: str, xlabel: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n_series = len(series)
    height = 0.8 / max(1, n_series)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(labels) * max(1, n_series) / 1.6 + 1.6))
    for s, (name, values) in enumerate(series.items()):
        ys = [i + (s - (n_series - 1) / 2) * height for i in range(len(labels))]
        vals = [v if v == v else 0 for v in values]
        ax.barh(ys, vals, height=height * 0.88, color=SERIES[s % len(SERIES)], label=name)
        for y, v in zip(ys, values):
            if v == v:
                ax.text(v + 0.5, y, f"{v:.1f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(labels)), labels, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    style_axes(ax)
    if n_series >= 2:
        ax.legend(frameon=False, loc="lower right", fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def stacked_errors(path, res: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(res) + 1.4))
    left = [0] * len(res)
    for c, cat in enumerate(CATEGORY_ORDER):
        vals = res[cat].tolist()
        ax.barh(range(len(res)), vals, left=left, color=SERIES[c], edgecolor="white", linewidth=2,
                label=cat.replace("_", " "))
        left = [a + b for a, b in zip(left, vals)]
    for i, total in enumerate(left):
        ax.text(total + 0.5, i, str(total), va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(res)), res["run"], color=INK, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("wrong answers on the validation split", color=INK2)
    ax.set_xlim(0, max(left) * 1.08 + 1)
    ax.set_title("Where the errors come from", color=INK, loc="left", fontsize=11, pad=28)
    style_axes(ax)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, labelcolor=INK2, ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def loss_curves(path, curves: dict[str, list[float]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for s, (name, ys) in enumerate(curves.items()):
        ax.plot(range(1, len(ys) + 1), ys, color=SERIES[s % len(SERIES)], linewidth=2, label=name)
    ax.set_xlabel("logging step", color=INK2)
    ax.set_title("Training curves", color=INK, loc="left", fontsize=11)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    if len(curves) >= 2:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def rows_for(run: str) -> pd.DataFrame:
    return pd.read_csv(METRICS_DIR / f"{run}.rows.csv", dtype=str, keep_default_na=False)


def error_samples(runs: list[str], per_cell: int = 3) -> None:
    lines = ["# Error samples (human-only: contains problem text)\n",
             "Use these to write the error analysis in your report yourself.\n"]
    rng = random.Random(0)
    for run in runs:
        raw_file = RAW_DIR / "val" / f"{run.removesuffix('_fb')}.jsonl"
        if not raw_file.exists():
            continue
        raw = {r["id"]: r for r in map(json.loads, raw_file.read_text(encoding="utf-8").splitlines())}
        preds = pd.read_csv(PREDS_DIR / f"{run}.csv", dtype=str, keep_default_na=False).set_index("id")["answer"]
        gold = {r["id"]: r for r in referee.load("train").to_dict("records")}
        rows = rows_for(run)
        lines.append(f"\n## {run}\n")
        for (skill, cat), grp in rows[rows["category"] != "correct"].groupby(["skill", "category"]):
            lines.append(f"\n### {skill} / {cat} ({len(grp)})\n")
            for i in rng.sample(list(grp["id"]), min(per_cell, len(grp))):
                r = raw.get(i, {})
                out = (r.get("outputs") or [""])[0][:1200]
                lines.append(f"- **{i}** gold `{gold[i]['answer']}` pred `{preds.get(i, '')}`\n\n"
                             f"  > {r.get('problem', '')}\n\n```\n{out}\n```\n")
    (RAW_DIR / "error_samples.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    res = load_results()
    if res.empty:
        raise SystemExit("no val metrics yet: run src.hw4.run_prompting first")
    res = res.sort_values(["kind", "model", "acc"], ascending=[True, True, False])

    table = res.assign(accuracy=res.apply(lambda r: f"{pct(r.acc)} [{pct(r.ci_lo)}–{pct(r.ci_hi)}]", axis=1))
    pivot = table.pivot_table(index="strategy", columns="model", values="accuracy", aggfunc="first").fillna("–")
    full = table[["run", "kind", "accuracy", *CATEGORY_ORDER, "samples", "seconds"]]
    (ANALYSIS_DIR / "results.md").write_text(
        f"# Validation accuracy (%; 95% bootstrap CI), {int(res['n'].max())} fixed rows\n\n"
        + md_table(pivot.reset_index()) + "\n## All runs\n\n" + md_table(full), encoding="utf-8")

    best = res.loc[res.groupby("model")["acc"].idxmax()]
    base_best = res[res["kind"] == "base"].sort_values("acc", ascending=False)
    ft_best = res[res["kind"] == "fine-tuned"].sort_values("acc", ascending=False)
    key_runs = list(dict.fromkeys(best[best["kind"] != "reference"]["run"].tolist()))

    skill_tables = []
    for run in key_runs:
        r = rows_for(run).assign(ok=lambda d: d["category"].eq("correct"))
        skill_tables.append(r.groupby("skill")["ok"].mean().rename(run))
    per_skill = pd.concat(skill_tables, axis=1) if skill_tables else pd.DataFrame()
    if not per_skill.empty:
        per_skill = per_skill.sort_values(per_skill.columns[0])
        counts = rows_for(key_runs[0]).groupby("skill").size().rename("n")
        out = per_skill.map(pct).join(counts).reset_index()
        (ANALYSIS_DIR / "per_skill.md").write_text("# Per-skill validation accuracy (%)\n\n" + md_table(out),
                                                   encoding="utf-8")
        grouped_bars(ANALYSIS_DIR / "per_skill.png", per_skill.index.tolist(),
                     {c: (per_skill[c] * 100).tolist() for c in per_skill.columns[:4]},
                     "Accuracy by skill (best run per model)", "accuracy on the validation split, %")

    comparisons = []
    if not base_best.empty:
        ref = base_best.iloc[0]["run"]
        for run in ft_best["run"].tolist() + base_best["run"].tolist()[1:4]:
            c = referee.compare(rows_for(run), rows_for(ref))
            comparisons.append({"run": run, "vs": ref, "delta_pp": pct(c["delta"]),
                                "ci95_pp": f"[{pct(c['delta_ci95'][0])}, {pct(c['delta_ci95'][1])}]",
                                "only_run_correct": c["new_only_correct"], "only_vs_correct": c["old_only_correct"],
                                "mcnemar_p": c["mcnemar_p"]})
    (ANALYSIS_DIR / "comparisons.md").write_text(
        "# Paired comparisons on the same validation rows\n\n" + (md_table(pd.DataFrame(comparisons)) if comparisons
                                                          else "(need at least one base run)\n"), encoding="utf-8")

    strategies = list(dict.fromkeys(res[res["kind"] != "reference"]["strategy"]))
    models = list(dict.fromkeys(res[res["kind"] != "reference"]["model"]))[:4]
    grid = res.pivot_table(index="strategy", columns="model", values="acc", aggfunc="max")
    grouped_bars(ANALYSIS_DIR / "results.png", strategies,
                 {m: [100 * grid.at[s, m] if m in grid and s in grid.index and grid.at[s, m] == grid.at[s, m]
                      else float("nan") for s in strategies] for m in models},
                 "Validation accuracy by strategy and model", "accuracy on the validation split, %")
    stacked_errors(ANALYSIS_DIR / "errors.png", res[res["kind"] != "reference"])

    training, curves = [], {}
    for name in ("teacher_stats", "synth_stats"):
        f = METRICS_DIR / f"{name}.json"
        if f.exists():
            training.append(f"## {name}\n\n```json\n{f.read_text(encoding='utf-8')}\n```\n")
    for f in sorted(METRICS_DIR.glob("*.train.json")):
        info = json.loads(f.read_text())
        curve = info.pop("loss_curve", None) or info.get("reward_curve")
        if curve:
            curves[info["name"]] = curve
        training.append(f"## {info['name']}\n\n```json\n{json.dumps(info, indent=2)}\n```\n")
    (ANALYSIS_DIR / "training.md").write_text("# Training data and runs\n\n" + "\n".join(training), encoding="utf-8")
    if curves:
        loss_curves(ANALYSIS_DIR / "training_curves.png", dict(list(curves.items())[:4]))

    error_samples(key_runs)
    assets = DOCS_DIR / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for png in ANALYSIS_DIR.glob("*.png"):
        shutil.copy(png, assets / png.name)
    top = best.sort_values("acc", ascending=False)[["run", "acc"]].head(5)
    print("best runs: " + ", ".join(f"{r.run}={pct(r.acc)}%" for r in top.itertuples()))


if __name__ == "__main__":
    main()
