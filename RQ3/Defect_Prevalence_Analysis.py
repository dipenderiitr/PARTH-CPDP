import numpy as np
from scipy.stats import spearmanr, t, wilcoxon


def prevalence_diagnostics(geometry, relations, target_labels, include_pairs=False):
    g, r = geometry, relations
    y = np.asarray(target_labels)
    ns = len(g.ys)
    if y.ndim != 1 or len(y) != len(g.X) - ns or not np.isin(y, [0, 1]).all():
        raise ValueError("Supply binary target labels in prediction order")
    sp = np.array([g.ys[c.members].mean() for c in g.sc])
    tp = np.array([y[c.members - ns].mean() for c in g.tc])
    gap = np.abs(sp[:, None] - tp[None, :])
    mask = np.zeros_like(g.plan, dtype=bool)
    for i, j in r.pairs:
        mask[i, j] = True
    u = g.plan / (g.a[:, None] + g.config.delta)
    v = g.plan / (g.b[None, :] + g.config.delta)
    scores = {"reciprocal": r.R, "raw_mass": g.plan, "outgoing_support": u, "incoming_support": v, "arithmetic": (u + v) / 2, "negative_distance": -g.cost}
    retained = float(gap[mask].mean()) if mask.any() else float("nan")
    rejected = float(gap[~mask].mean()) if (~mask).any() else float("nan")
    rows = []
    for name, score in scores.items():
        corr = float(spearmanr(score.ravel(), gap.ravel()).statistic) if np.unique(score).size > 1 and np.unique(gap).size > 1 else float("nan")
        rows.append({"score": name, "spearman": corr, "retained_mean_gap": retained, "rejected_mean_gap": rejected, "n_pairs": gap.size, "n_retained_pairs": int(mask.sum()), "n_rejected_pairs": int((~mask).sum()), "valid_paired_gap": bool(np.isfinite(retained) and np.isfinite(rejected))})
    pair_rows = []
    if include_pairs:
        for i, c in enumerate(g.sc):
            for j, d in enumerate(g.tc):
                pair_rows.append({"source": c.project, "source_context": i, "target_context": j, "source_size": c.size, "target_size": d.size, "source_prevalence": float(sp[i]), "target_prevalence": float(tp[j]), "prevalence_gap": float(gap[i, j]), "cost": float(g.cost[i, j]), "mass": float(g.plan[i, j]), "source_support": float(u[i, j]), "target_support": float(v[i, j]), "reciprocal": float(r.R[i, j]), "confidence": float(r.confidence[i]), "retained": bool(mask[i, j])})
    project_rows = []
    for project in sorted({c.project for c in g.sc}):
        ix = [i for i, c in enumerate(g.sc) if c.project == project]
        members = np.concatenate([g.sc[i].members for i in ix])
        project_rows.append({"source": project, "available_mass": float(g.a[ix].sum()), "transported_mass": float(g.plan[ix].sum()), "mean_confidence": float(r.confidence[ix].mean()), "mean_defect_gap": float(gap[ix].mean()), "source_defect_rate": float(g.ys[members].mean()), "source_n": len(members)})
    return rows, pair_rows, project_rows


def finite_mean(values):
    x = np.asarray(list(values), dtype=float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def summarize_vector(values):
    x = np.asarray(list(values), dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if not n:
        return {"n": 0, "mean": np.nan, "sd": np.nan, "min": np.nan, "max": np.nan, "ci_low": np.nan, "ci_high": np.nan, "negative": 0, "positive": 0, "wilcoxon_p": np.nan}
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else np.nan
    half = float(t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else np.nan
    p = float(wilcoxon(x, alternative="two-sided").pvalue) if n > 1 and np.any(x != 0) else (1.0 if n > 1 else np.nan)
    return {"n": n, "mean": mean, "sd": sd, "min": float(x.min()), "max": float(x.max()), "ci_low": mean - half, "ci_high": mean + half, "negative": int((x < 0).sum()), "positive": int((x > 0).sum()), "wilcoxon_p": p}


def summarize_compatibility(rows, expected_seeds=None):
    rows = list(rows)
    keys = sorted({(r["family"], r["target"], r["score"]) for r in rows})
    target_rows = []
    expected = set(expected_seeds) if expected_seeds is not None else None
    for family, target, score in keys:
        group = [r for r in rows if (r["family"], r["target"], r["score"]) == (family, target, score)]
        seeds = [r["seed"] for r in group]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Duplicate compatibility record")
        paired = [r for r in group if np.isfinite(r["retained_mean_gap"]) and np.isfinite(r["rejected_mean_gap"])]
        target_rows.append({"family": family, "target": target, "score": score, "n_runs": len(group), "complete_runs": expected is None or set(seeds) == expected, "n_valid_correlations": sum(np.isfinite(r["spearman"]) for r in group), "n_valid_paired_gaps": len(paired), "spearman": finite_mean(r["spearman"] for r in group), "retained_mean_gap": finite_mean(r["retained_mean_gap"] for r in paired), "rejected_mean_gap": finite_mean(r["rejected_mean_gap"] for r in paired), "gap_reduction": finite_mean(r["rejected_mean_gap"] - r["retained_mean_gap"] for r in paired)})
    complete = [r for r in target_rows if r["complete_runs"]]
    score_rows = [{"score": score, **summarize_vector(r["spearman"] for r in complete if r["score"] == score)} for score in sorted({r["score"] for r in target_rows})]
    reciprocal = [r for r in complete if r["score"] == "reciprocal"]
    paired = [r for r in reciprocal if np.isfinite(r["gap_reduction"])]
    retained = finite_mean(r["retained_mean_gap"] for r in paired)
    rejected = finite_mean(r["rejected_mean_gap"] for r in paired)
    gap_summary = {**summarize_vector(r["gap_reduction"] for r in paired), "retained_mean_gap": retained, "rejected_mean_gap": rejected, "relative_reduction_percent": 100 * (rejected - retained) / rejected if rejected > 0 else np.nan, "valid_paired_runs": sum(r["n_valid_paired_gaps"] for r in reciprocal), "observed_runs": sum(r["n_runs"] for r in reciprocal)}
    families = sorted({r["family"] for r in reciprocal})
    family_rows = [{"family": family, **summarize_vector(r["spearman"] for r in reciprocal if r["family"] == family)} for family in families]
    return {"Compatibility_by_target": target_rows, "Compatibility_summary": score_rows, "Retained_rejected_summary": [gap_summary], "Compatibility_by_family": family_rows}
