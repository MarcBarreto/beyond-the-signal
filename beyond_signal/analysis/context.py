import argparse
import os

import pandas as pd
from scipy.stats import wilcoxon

from ..context import CONDITIONS
from ..stats import bootstrap_ci, latex_cell, mcnemar_exact

LABELS = {"original": "Original", "fg_only": "Foreground only", "bg_only": "Background only (fill)",
          "bg_inpaint": "Background only (inpainted)", "mixed_same": "Mixed-Same", "mixed_rand": "Mixed-Rand"}


def ipha_control(model, path, ipha_csv, scores, info, log):
    ipha = pd.read_csv(ipha_csv)
    ipha = ipha[ipha.model == model].drop_duplicates("image_id")
    per_prompt = path.replace(".csv", "_per_prompt.csv")
    if os.path.exists(per_prompt):
        prompts = pd.read_csv(per_prompt).drop_duplicates(["image_id", "condition"])
        foreground = prompts[prompts.condition == "fg_only"].set_index("image_id").score
        original = prompts[prompts.condition == "original"].set_index("image_id").score
    else:
        foreground, original = scores["fg_only"], scores["original"]
        if "target" in ipha and "target" in info:
            targets = info.target.reindex(ipha.image_id)
            same = (targets.values == ipha.target.values)[~pd.isna(targets.values)]
            log.append(f"[{model}] explained class equal to the IPHA-GA class in {same.mean():.1%} of the images")
    ipha = ipha.set_index("image_id")
    ids = sorted(set(foreground.index) & set(ipha.index))
    if not ids:
        log.append(f"[{model}] control: no input shared with {ipha_csv}")
        return None
    region, fg, orig = ipha.loc[ids, "score_best"], foreground.loc[ids], original.loc[ids]
    area = ipha.loc[ids, "gt_area"]
    log.append(f"[{model}] control ({len(ids)}): original {orig.mean():.4f} | fg_only {fg.mean():.4f} | "
               f"IPHA-GA region {region.mean():.4f}; replaced pixels: fg_only {100 * (1 - area.mean()):.1f}% "
               f"vs IPHA-GA {100 * (1 - ipha.loc[ids, 'area_best'].mean()):.1f}%")
    return {"model": model, "n": len(ids), "original": orig.mean(), "fg_only": fg.mean(),
            "ipha_best_region": region.mean(), "ipha_gt_original_frac": float((region.values > orig.values).mean()),
            "ipha_gt_fg_only_frac": float((region.values > fg.values).mean()),
            "replaced_frac_fg_only": float(1 - area.mean()),
            "replaced_frac_ipha": float(1 - ipha.loc[ids, "area_best"].mean()),
            "wilcoxon_p_ipha_vs_fg": wilcoxon(region.values, fg.values).pvalue}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--control", action="append", default=[])
    parser.add_argument("--classes", nargs="+", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log, summary, tests, controls = [], [], [], []
    runs = dict(spec.split("=", 1) for spec in args.run)
    control_files = dict(spec.split("=", 1) for spec in args.control)

    for model, path in runs.items():
        data = pd.read_csv(path).drop_duplicates(["image", "condition"])
        if args.classes:
            data = data[data.cls.isin(args.classes)]
        counts = data.groupby("image").condition.nunique()
        data = data[data.image.isin(counts[counts == len(CONDITIONS)].index)]
        scores = data.pivot(index="image", columns="condition", values="score")[CONDITIONS]
        preserved = data.pivot(index="image", columns="condition", values="preserved")[CONDITIONS].astype(bool)
        info = data.drop_duplicates("image").set_index("image")
        log.append(f"[{model}] images: {len(scores)} | classes: {sorted(info.cls.unique())}")
        for condition in CONDITIONS:
            s, s_low, s_high = bootstrap_ci(scores[condition])
            p, p_low, p_high = bootstrap_ci(preserved[condition].astype(float))
            summary.append({"model": model, "condition": condition, "n": len(scores), "score": s,
                            "score_low": s_low, "score_high": s_high, "preserved": p, "preserved_low": p_low,
                            "preserved_high": p_high})
        pairs = [("mixed_same", "mixed_rand")] + [("original", c) for c in CONDITIONS[1:]] + [("bg_inpaint", "bg_only")]
        for a, b in pairs:
            mean, low, high = bootstrap_ci(scores[a] - scores[b])
            only_a, only_b, p_mcnemar = mcnemar_exact(preserved[a], preserved[b])
            tests.append({"model": model, "a": a, "b": b, "n": len(scores), "score_diff_a_minus_b": mean,
                          "ci_low": low, "ci_high": high, "wilcoxon_p": wilcoxon(scores[a], scores[b]).pvalue,
                          "preserved_a": preserved[a].mean(), "preserved_b": preserved[b].mean(),
                          "only_a_preserved": only_a, "only_b_preserved": only_b, "mcnemar_exact_p": p_mcnemar})
        if model in control_files:
            row = ipha_control(model, path, control_files[model], scores, info, log)
            if row:
                controls.append(row)

    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(args.out, "summary_conditions.csv"), index=False)
    pd.DataFrame(tests).to_csv(os.path.join(args.out, "tests_context.csv"), index=False)
    pd.DataFrame(controls).to_csv(os.path.join(args.out, "ipha_control.csv"), index=False)

    models = list(runs)
    lines = [f"\\begin{{tabular}}{{l{'c' * len(models)}}}", "\\hline", "Condition & " + " & ".join(models) + " \\\\",
             "\\hline"]
    for condition in CONDITIONS:
        cells = []
        for model in models:
            r = summary[(summary.model == model) & (summary.condition == condition)].iloc[0]
            cells.append(latex_cell(r.preserved, r.preserved_low, r.preserved_high, 100, 1))
        lines.append(f"{LABELS[condition]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    with open(os.path.join(args.out, "table.tex"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "log.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
