import argparse
import os

import pandas as pd
from scipy.stats import wilcoxon

from ..stats import bootstrap_ci, holm, latex_cell

NAMES = {"ipha_ga": "IPHA-GA (ours)", "gradcam": "Grad-CAM", "integratedgradients": "Integrated Gradients",
         "gradient_shap": "Gradient SHAP", "inputxgradient": "Input$\\times$Gradient",
         "saliency": "Saliency / Guided BP", "guidedbackprop": "Guided Backprop",
         "chance": "Chance (object area)"}
ORDER = ["ipha_ga", "gradcam", "integratedgradients", "gradient_shap", "inputxgradient", "saliency"]


def compare(ipha_csv, model, baselines_csv, noise, log):
    ipha = pd.read_csv(ipha_csv)
    ipha = ipha[(ipha.model == model) & (ipha.noise == noise)].drop_duplicates("image_id").set_index("image_id")
    baselines = pd.read_csv(baselines_csv)
    total = len(baselines)
    baselines = baselines.drop_duplicates(["image_id", "method"], keep="first")
    constant = baselines[baselines.map_constant.astype(bool)]
    log.append(f"[{model}] {total - len(baselines)} repeated rows removed; {len(constant)} constant maps "
               f"({', '.join(sorted(set(constant.method))) or '-'})")
    ids = sorted(set(baselines.image_id) & set(ipha.index))
    log.append(f"[{model}] inputs with IPHA-GA and baselines: {len(ids)}")
    ipha = ipha.loc[ids]
    subset = baselines[baselines.image_id.isin(ids)]
    tables = {}
    for metric, column in [("score", "score_keep"), ("iou", "iou"), ("op", "op")]:
        tables[metric] = subset.pivot(index="image_id", columns="method", values=column).loc[ids]
    tables["score"]["ipha_ga"] = ipha.score_best
    tables["iou"]["ipha_ga"] = ipha.iou_best
    tables["op"]["ipha_ga"] = ipha.op_best

    rows = []
    methods = ["ipha_ga"] + [m for m in tables["score"].columns if m != "ipha_ga"]
    for method in methods:
        row = {"model": model, "method": method, "n": len(ids)}
        for metric, table in tables.items():
            row[metric], row[metric + "_low"], row[metric + "_high"] = bootstrap_ci(table[method])
        rows.append(row)
    chance = bootstrap_ci(ipha.gt_area)
    rows.append({"model": model, "method": "chance", "n": len(ids), "op": chance[0], "op_low": chance[1],
                 "op_high": chance[2]})

    tests = []
    others = [m for m in tables["score"].columns if m not in ("ipha_ga", "guidedbackprop")]
    for metric, table in tables.items():
        p_values = [wilcoxon(table.ipha_ga, table[m]).pvalue for m in others]
        for method, p_raw, p_adj in zip(others, p_values, holm(p_values)):
            difference = table.ipha_ga - table[method]
            mean, low, high = bootstrap_ci(difference)
            tests.append({"model": model, "metric": metric, "baseline": method, "n": len(difference),
                          "mean_diff_ipha_minus_baseline": mean, "ci_low": low, "ci_high": high,
                          "ipha_better_frac": float((difference > 0).mean()), "wilcoxon_p": p_raw,
                          "wilcoxon_p_holm": p_adj})
    return rows, tests


def latex_table(summary, models, score_percent):
    def cell(model, method, metric, scale, decimals):
        row = summary[(summary.model == model) & (summary.method == method)]
        if row.empty or pd.isna(row[metric].iloc[0]):
            return "--"
        r = row.iloc[0]
        return latex_cell(r[metric], r[metric + "_low"], r[metric + "_high"], scale, decimals)

    scale, decimals = (100, 1) if score_percent else (1, 2)
    columns = len(models) * 3
    lines = [f"\\begin{{tabular}}{{l{'c' * columns}}}", "\\hline",
             " & " + " & ".join([f"\\multicolumn{{{len(models)}}}{{c}}{{{t}}}"
                                 for t in ("Score", "IoU", "OP")]) + " \\\\",
             "Method & " + " & ".join(models * 3) + " \\\\", "\\hline"]
    for method in ORDER + ["chance"]:
        if summary[summary.method == method].empty:
            continue
        cells = [cell(m, method, "score", scale, decimals) for m in models]
        cells += [cell(m, method, "iou", 1, 3) for m in models]
        cells += [cell(m, method, "op", 1, 3) for m in models]
        lines.append(f"{NAMES[method]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ipha-csv", required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--baselines", action="append", required=True)
    parser.add_argument("--noise", default="norm_mean")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if len(args.model) != len(args.baselines):
        raise ValueError("Give one --baselines file per --model.")

    os.makedirs(args.out, exist_ok=True)
    log, rows, tests = [], [], []
    for model, baselines_csv in zip(args.model, args.baselines):
        r, t = compare(args.ipha_csv, model, baselines_csv, args.noise, log)
        rows += r
        tests += t
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    pd.DataFrame(tests).to_csv(os.path.join(args.out, "tests_ipha_vs_baselines.csv"), index=False)
    score_percent = bool(summary.score.max() <= 1.0 + 1e-9)
    with open(os.path.join(args.out, "table.tex"), "w", encoding="utf-8") as handle:
        handle.write(latex_table(summary, args.model, score_percent))
    with open(os.path.join(args.out, "log.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
