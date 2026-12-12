import argparse
import glob
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ..metrics import jaccard_dissimilarity, mean_pairwise, spearman, topk_intersection
from ..stats import bootstrap_ci, latex_cell

MAP_METRICS = [("rm_spearman", "relevance_map", spearman), ("rm_topk", "relevance_map", topk_intersection),
               ("mean_spearman", "mean_map", spearman), ("mean_topk", "mean_map", topk_intersection),
               ("box_jaccard_dis", "region", jaccard_dissimilarity)]
CONDITIONS = ["seed", "random", "attack", "random_same_seed", "attack_same_seed"]
COMPARISONS = [("attack", "seed"), ("attack", "random"), ("random", "seed"), ("attack_same_seed", "random_same_seed")]
LABELS = {"seed": "Original image", "random": "Random perturbation", "attack": "GA-Attacker",
          "random_same_seed": "Random perturbation", "attack_same_seed": "GA-Attacker"}


def nan_mean(values):
    values = [v for v in values if not np.isnan(v)]
    return float(np.mean(values)) if values else np.nan


def image_metrics(result):
    original, attacked, randoms = result["maps_original"], result["maps_attacked"], result["maps_random"]
    row = {k: result[k] for k in ("image_idx", "target", "pred_original", "pred_attacked", "prediction_preserved",
                                  "prob_target_original", "prob_target_attacked", "attack_best_fitness",
                                  "delta_abs_max", "delta_nonzero")}
    row["n_random_valid"] = len(randoms)
    row["rm_empty_frac_original"] = float(np.mean([np.ptp(m["relevance_map"]) == 0 for m in original]))
    row["rm_empty_frac_attacked"] = float(np.mean([np.ptp(m["relevance_map"]) == 0 for m in attacked]))
    for name, key, function in MAP_METRICS:
        maps_original = [m[key] for m in original]
        maps_attacked = [m[key] for m in attacked]
        row[f"seed_{name}"] = mean_pairwise(maps_original, None, function)
        row[f"attack_{name}"] = mean_pairwise(maps_original, maps_attacked, function)
        row[f"random_{name}"] = nan_mean([mean_pairwise(maps_original, [m[key] for m in r], function)
                                          for r in randoms]) if randoms else np.nan
        if key != "region":
            row[f"attack_same_seed_{name}"] = function(maps_original[0], maps_attacked[0])
            row[f"random_same_seed_{name}"] = nan_mean([function(maps_original[0], r[0][key])
                                                        for r in randoms]) if randoms else np.nan
    return row


def load_results(folders, log):
    rows = []
    for folder in folders:
        files = sorted(glob.glob(os.path.join(folder, "**", "image_*.joblib"), recursive=True))
        log.append(f"{len(files)} files in {folder}")
        for path in files:
            rows.append(image_metrics(joblib.load(path)))
    table = pd.DataFrame(rows).drop_duplicates("image_idx").sort_values("image_idx").reset_index(drop=True)
    log.append(f"images: {len(table)}")
    return table


def apply_exclusions(table, correct_only, keep_empty, log):
    wrong = table.pred_original != table.target
    log.append(f"images whose predicted class differs from the explained label: {int(wrong.sum())}")
    if correct_only:
        table = table[~wrong].reset_index(drop=True)
        log.append(f"--correct-only: {len(table)} images analysed")
    empty = (table.rm_empty_frac_original > 0) | (table.rm_empty_frac_attacked > 0)
    log.append(f"images with an empty relevance map in some seed: {int(empty.sum())} of {len(table)} "
               f"(mean class probability {table[empty].prob_target_original.mean():.4f} vs "
               f"{table[~empty].prob_target_original.mean():.4f})")
    if not keep_empty:
        table.loc[empty, [c for c in table if "_rm_" in c]] = np.nan
        log.append(f"relevance-map metrics computed on the {int((~empty).sum())} images without empty maps")
    invalid = ~table.prediction_preserved.astype(bool)
    table.loc[invalid, [c for c in table if c.startswith("attack_") and c != "attack_best_fitness"]] = np.nan
    log.append(f"invalid attacks (class changed): {int(invalid.sum())}")
    log.append(f"mean max |delta| {table.delta_abs_max.mean():.4f} | non-zero values {table.delta_nonzero.mean():.1f}")
    log.append(f"valid random perturbations per image: {table.n_random_valid.mean():.2f}")
    return table


def summarize(table):
    rows = []
    for name, _, _ in MAP_METRICS:
        for condition in CONDITIONS:
            column = f"{condition}_{name}"
            if column in table:
                mean, low, high = bootstrap_ci(table[column])
                rows.append({"metric": name, "condition": condition, "mean": mean, "ci_low": low, "ci_high": high,
                             "n": int(table[column].notna().sum())})
        for a, b in COMPARISONS:
            column_a, column_b = f"{a}_{name}", f"{b}_{name}"
            if column_a in table and column_b in table:
                data = table[[column_a, column_b]].dropna()
                if len(data) > 1:
                    mean, low, high = bootstrap_ci(data[column_a] - data[column_b])
                    rows.append({"metric": name, "condition": f"{a} - {b}", "mean": mean, "ci_low": low,
                                 "ci_high": high, "n": len(data),
                                 "wilcoxon_p": wilcoxon(data[column_a], data[column_b]).pvalue})
    return pd.DataFrame(rows)


def latex_table(summary):
    def cell(metric, condition):
        row = summary[(summary.metric == metric) & (summary.condition == condition)]
        if row.empty:
            return "--"
        return latex_cell(row["mean"].iloc[0], row.ci_low.iloc[0], row.ci_high.iloc[0])

    lines = ["\\begin{tabular}{lcccc}", "\\hline",
             " & \\multicolumn{2}{c}{Relevance map} & Threshold-free map & Best region \\\\",
             "Comparison & Spearman & Top-20\\% & Spearman & Jaccard dis. \\\\", "\\hline",
             "\\multicolumn{5}{l}{\\textit{Different seeds}} \\\\"]
    for condition in CONDITIONS:
        if condition == "random_same_seed":
            lines.append("\\multicolumn{5}{l}{\\textit{Same seed as the attacker}} \\\\")
        lines.append(f"{LABELS[condition]} & {cell('rm_spearman', condition)} & {cell('rm_topk', condition)} & "
                     f"{cell('mean_spearman', condition)} & {cell('box_jaccard_dis', condition)} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--correct-only", action="store_true")
    parser.add_argument("--keep-empty", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log = []
    table = apply_exclusions(load_results(args.runs, log), args.correct_only, args.keep_empty, log)
    summary = summarize(table)
    table.to_csv(os.path.join(args.out, "per_image.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    with open(os.path.join(args.out, "table.tex"), "w", encoding="utf-8") as handle:
        handle.write(latex_table(summary))
    with open(os.path.join(args.out, "log.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(log) + "\n")
    print("\n".join(log))
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
