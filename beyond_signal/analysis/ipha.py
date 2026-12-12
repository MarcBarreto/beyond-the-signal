import argparse
import glob
import os

import joblib
import numpy as np
import pandas as pd

from ..stats import bootstrap_ci, latex_cell, paired_tests

REGION_COLUMNS = ["score_region", "iou_region", "op_region", "coverage_region", "area_region", "in_constraint",
                  "box", "iterations"]


def read_records(folder, group, log):
    files = sorted(glob.glob(os.path.join(folder, "**", "*.joblib"), recursive=True))
    log.append(f"[{group}] {len(files)} files in {folder}")
    rows = []
    for path in files:
        try:
            records = joblib.load(path)
        except Exception as error:
            log.append(f"[{group}] could not read {path}: {error}")
            continue
        for record in records:
            record = {k: v for k, v in record.items() if k != "relevance_map"}
            record["group"] = group
            rows.append(record)
    return pd.DataFrame(rows)


def rename_region(table, suffix):
    return table.rename(columns={c: c.replace("region", suffix) if "region" in c else f"{c}_{suffix}"
                                 for c in REGION_COLUMNS if c in table})


def build_table(runs, least_runs, log):
    frames = []
    for group, folder in runs:
        most = read_records(folder, group, log)
        if most.empty:
            log.append(f"[{group}] no records found")
            continue
        most = rename_region(most.drop_duplicates("image_id"), "best")
        least_folder = dict(least_runs).get(group)
        if least_folder:
            least = read_records(least_folder, group, log)
            if not least.empty:
                least = rename_region(least.drop_duplicates("image_id"), "least")
                keep = ["image_id"] + [c for c in least if c.endswith("_least")]
                most = most.merge(least[keep], on="image_id", how="left")
        frames.append(most)
    if not frames:
        raise SystemExit("No IPHA-GA records were found in the given folders.")
    table = pd.concat(frames, ignore_index=True)
    table["background_best"] = 1 - table["op_best"]
    table["op_below_half_best"] = (table["op_best"] < 0.5).astype(float)
    table["op_minus_chance_best"] = table["op_best"] - table["gt_area"]
    table["gain_over_original"] = (table["score_best"] > table["score_original"]).astype(float)
    if "op_least" in table:
        table["op_minus_chance_least"] = table["op_least"] - table["gt_area"]
        table["op_best_minus_least"] = table["op_best"] - table["op_least"]
        table["iou_best_minus_least"] = table["iou_best"] - table["iou_least"]
    return table


def summarize(table, groups):
    metrics = [c for c in table.columns if table[c].dtype.kind in "fb" and c not in ("seed",)]
    rows = []
    for group in groups:
        subset = table[table.group == group]
        for metric in metrics:
            mean, low, high = bootstrap_ci(subset[metric].astype(float))
            rows.append({"group": group, "metric": metric, "n": int(subset[metric].notna().sum()), "mean": mean,
                         "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def within_group_tests(table, groups):
    from scipy.stats import wilcoxon

    rows = []
    pairs = [("op_best", "gt_area"), ("op_least", "gt_area"), ("op_best", "op_least"), ("iou_best", "iou_least")]
    for group in groups:
        subset = table[table.group == group]
        for a, b in pairs:
            if a not in subset or b not in subset:
                continue
            data = subset[[a, b]].dropna()
            if len(data) < 2:
                continue
            mean, low, high = bootstrap_ci(data[a] - data[b])
            rows.append({"group": group, "a": a, "b": b, "n": len(data), "mean_diff": mean, "ci_low": low,
                         "ci_high": high, "wilcoxon_p": wilcoxon(data[a], data[b]).pvalue})
    return pd.DataFrame(rows)


def latex_table(summary, groups, with_least, score_percent):
    def cell(group, metric, scale=1.0, decimals=3):
        row = summary[(summary.group == group) & (summary.metric == metric)]
        if row.empty or np.isnan(row["mean"].iloc[0]):
            return "--"
        return latex_cell(row["mean"].iloc[0], row.ci_low.iloc[0], row.ci_high.iloc[0], scale, decimals)

    if score_percent:
        header = ["Model & Conf. (\\%) & IoU & OP & Area (\\%) \\\\"]
        line = lambda g, s: (f"{g} & {cell(g, 'score_' + s, 100, 1)} & {cell(g, 'iou_' + s)} & "
                             f"{cell(g, 'op_' + s)} & {cell(g, 'area_' + s, 100, 1)} \\\\")
        columns = 5
    else:
        header = ["Model & IoU & OP & Area (\\%) \\\\"]
        line = lambda g, s: f"{g} & {cell(g, 'iou_' + s)} & {cell(g, 'op_' + s)} & {cell(g, 'area_' + s, 100, 1)} \\\\"
        columns = 4
    lines = [f"\\begin{{tabular}}{{l{'c' * (columns - 1)}}}", "\\hline"] + header + ["\\hline"]
    if with_least:
        lines.append(f"\\multicolumn{{{columns}}}{{l}}{{\\textit{{Most important region}}}} \\\\")
    lines += [line(g, "best") for g in groups]
    if with_least:
        lines.append(f"\\multicolumn{{{columns}}}{{l}}{{\\textit{{Least important region}}}} \\\\")
        lines += [line(g, "least") for g in groups]
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def parse_runs(specs):
    return [tuple(spec.split("=", 1)) for spec in specs or []]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--least", action="append", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--tost-margin", type=float, default=None)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log = []
    runs, least_runs = parse_runs(args.run), parse_runs(args.least)
    groups = [g for g, _ in runs]
    table = build_table(runs, least_runs, log)
    table.drop(columns=[c for c in table if c.startswith("box")]).to_csv(
        os.path.join(args.out, "per_image.csv"), index=False)

    for suffix in ("best", "least"):
        if f"in_constraint_{suffix}" in table:
            log.append(f"{suffix} region within the area constraint: "
                       f"{table[f'in_constraint_{suffix}'].astype(float).mean():.1%}")

    summary = summarize(table, groups)
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)

    common = set.intersection(*[set(table[table.group == g].image_id) for g in groups])
    log.append(f"inputs shared by {groups}: {len(common)}")
    score_percent = bool(table["score_best"].max() <= 1.0 + 1e-9)
    tests = []
    if len(groups) >= 2 and common:
        paired = table[table.image_id.isin(common)]
        metrics = ["iou_best", "op_best", "area_best"] + (["score_best"] if score_percent else [])
        for metric in metrics:
            wide = paired.pivot_table(index="image_id", columns="group", values=metric)
            tests += paired_tests(wide, groups, metric, args.tost_margin)
    pd.DataFrame(tests).to_csv(os.path.join(args.out, "tests_between_groups.csv"), index=False)
    within_group_tests(table, groups).to_csv(os.path.join(args.out, "tests_within_group.csv"), index=False)

    with open(os.path.join(args.out, "table.tex"), "w", encoding="utf-8") as handle:
        handle.write(latex_table(summary, groups, "op_least" in table, score_percent))
    with open(os.path.join(args.out, "log.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(log) + "\n")
    print("\n".join(log))
    print(f"Results written to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
