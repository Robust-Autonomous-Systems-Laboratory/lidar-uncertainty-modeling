"""Statistics of the uncertainty evaluation protocol.

§2  Baseline repeatability and multi-day drift (ISO 5725): one-way ANOVA of trial means by day,
    repeatability standard deviation s_r with a χ² confidence interval, repeatability limit r = 2.8 s_r.
§3  Hybrid GUM budget: u_c = √(s_r² + s_day² + u_spec² + u_res²), U_95 = 2 u_c.
§4  Mean shift under a changed variable: Welch t-test (Mann-Whitney U + Hodges-Lehmann shift when the
    trial means are non-normal or have outliers); statistical (p < α) vs practical (|Δ| > r) significance.
§5  Change in uncertainty: Brown-Forsythe test on trial means (run-to-run), Mann-Whitney U and Welch t on
    ln(s_i²) of the within-trial SDs (single-point scatter); updated U_95 when either increases.

All between-trial statistics use one value per trial (see trial_aggregation).
"""
import math
import os

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ALPHA = 0.05
CONFIDENCE = 0.95
REPEATABILITY_FACTOR = 2.8        # ISO 5725: r = 2.8 s_r (≈ 1.96 √2)
COVERAGE_FACTOR = 2.0             # GUM k for ≈ 95 %
LOW_N_FRACTION = 0.25             # trial "degraded" when n_i < 25 % of the median n_i for its lidar/target
OUTLIER_Z = 3.5                   # robust z (median / 1.4826·MAD) flagging an outlying trial mean
UNKNOWN_DAY = "unknown"


# ----------------------------------------------------------------------------- Type B inputs

def load_type_b(path) -> dict:
    """{lidar name: {"accuracy_m": a or None, "resolution_m": step or None}} from a YAML file.

    A 'default' entry applies to lidars that are not listed. Missing file -> {}.
    """
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    out = {}
    for name, entry in data.items():
        entry = entry or {}
        out[str(name)] = {"accuracy_m": _num(entry.get("accuracy_m")),
                          "resolution_m": _num(entry.get("resolution_m"))}
    return out


def _num(value):
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def type_b_for(type_b: dict, lidar: str) -> dict:
    """u_spec = a/√3 (rectangular), u_res = step/√12; None where the input is not given."""
    entry = type_b.get(str(lidar)) or type_b.get("default") or {}
    a, step = entry.get("accuracy_m"), entry.get("resolution_m")
    return {
        "accuracy_m": a,
        "resolution_m": step,
        "u_spec_m": a / math.sqrt(3) if a is not None else None,
        "u_res_m": step / math.sqrt(12) if step is not None else None,
        "type_b_complete": a is not None and step is not None,
    }


# ----------------------------------------------------------------------------- §2 / §3 baseline

def day_anova(means: np.ndarray, days: np.ndarray) -> dict:
    """One-way ANOVA of trial means grouped by day, with ISO 5725-3 variance components.

    s_within² = MS_within; s_day² = max(0, (MS_between − MS_within) / n0), with
    n0 = (N − Σn_d²/N) / (p − 1) for unbalanced days. Returns NaN p when the test is not possible
    (fewer than two known days, or no replicate trials within any day).
    """
    out = {"n_days": 0, "anova_f": np.nan, "anova_p": np.nan, "s_within_day_m": np.nan, "s_day_m": 0.0}
    known = days != UNKNOWN_DAY
    groups = [means[days == d] for d in pd.unique(days[known])]
    out["n_days"] = len(groups)
    n_total = sum(len(g) for g in groups)
    p = len(groups)
    if p < 2 or n_total - p < 1:
        return out
    grand = np.mean(np.concatenate(groups))
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_within = sum(((g - g.mean()) ** 2).sum() for g in groups)
    ms_between = ss_between / (p - 1)
    ms_within = ss_within / (n_total - p)
    out["s_within_day_m"] = math.sqrt(ms_within)
    if ms_within > 0:
        out["anova_f"] = ms_between / ms_within
        out["anova_p"] = float(stats.f.sf(out["anova_f"], p - 1, n_total - p))
    elif ms_between > 0:
        out["anova_f"], out["anova_p"] = np.inf, 0.0
    n0 = (n_total - sum(len(g) ** 2 for g in groups) / n_total) / (p - 1)
    out["s_day_m"] = math.sqrt(max(0.0, (ms_between - ms_within) / n0)) if n0 > 0 else 0.0
    return out


def sd_confidence_interval(s: float, dof: int, confidence=CONFIDENCE) -> tuple[float, float]:
    """χ² confidence interval of a standard deviation with `dof` degrees of freedom."""
    if not np.isfinite(s) or dof < 1:
        return np.nan, np.nan
    tail = (1 - confidence) / 2
    return (s * math.sqrt(dof / stats.chi2.ppf(1 - tail, dof)),
            s * math.sqrt(dof / stats.chi2.ppf(tail, dof)))


def baseline_statistics(trials: pd.DataFrame, type_b: dict) -> dict:
    """Protocol §1-§3 for the trials of one lidar on one target.

    If the day ANOVA finds drift (p < α), s_r is the within-day repeatability (√MS_within) and
    s_day the between-day component; the precision used for r and for comparisons is then the
    intermediate precision s_I = √(s_r² + s_day²). Otherwise s_r is the sample SD of all trial
    means, s_day = 0 and s_I = s_r.
    """
    lidar = str(trials["lidar_id"].iloc[0])
    means = trials["trial_mean_m"].to_numpy(dtype=float)
    sds = trials["within_trial_sd_m"].to_numpy(dtype=float)
    n = trials["n_points"].to_numpy(dtype=float)
    days = trials["day"].astype(str).to_numpy()
    k = len(means)

    row = {"k_trials": k, "total_points": int(n.sum()),
           "trial_mean_m": float(means.mean()) if k else np.nan}

    # Inverse-variance weighting is reported alongside the unweighted mean for degraded trials
    low_n = n < LOW_N_FRACTION * np.median(n) if k else np.zeros(0, bool)
    row["low_n_trials"] = int(low_n.sum())
    weights = np.where(sds > 0, n / np.maximum(sds, 1e-12) ** 2, np.nan)
    row["ivw_mean_m"] = (float(np.nansum(weights * means) / np.nansum(weights))
                         if k and np.nansum(weights) > 0 else np.nan)

    anova = day_anova(means, days)
    row.update({key: anova[key] for key in ("n_days", "anova_f", "anova_p")})
    drift = bool(np.isfinite(anova["anova_p"]) and anova["anova_p"] < ALPHA)
    row["day_drift"] = drift

    s_all = float(np.std(means, ddof=1)) if k > 1 else np.nan
    row["s_trials_m"] = s_all
    if drift:
        s_r, s_day = anova["s_within_day_m"], anova["s_day_m"]
    else:
        s_r, s_day = s_all, 0.0
    s_i = math.sqrt(s_r ** 2 + s_day ** 2) if np.isfinite(s_r) else np.nan
    row["s_r_m"], row["s_day_m"], row["s_I_m"] = s_r, s_day, s_i
    row["s_I_ci_low_m"], row["s_I_ci_high_m"] = sd_confidence_interval(s_i, k - 1)
    row["r_m"] = REPEATABILITY_FACTOR * s_i if np.isfinite(s_i) else np.nan

    dof = n - 1
    row["within_sd_pooled_m"] = float(np.sqrt(np.sum(dof * sds ** 2) / dof.sum())) if dof.sum() > 0 else np.nan
    row["within_sd_median_m"] = float(np.median(sds)) if k else np.nan

    tb = type_b_for(type_b, lidar)
    row.update(tb)
    row.update(gum_budget(s_i, tb))
    return row


def gum_budget(s_type_a: float, tb: dict) -> dict:
    """u_c = √(s_A² + u_spec² + u_res²) and U_95 = k·u_c; s_A already includes s_day."""
    if not np.isfinite(s_type_a):
        return {"u_c_m": np.nan, "U95_m": np.nan}
    u_c = math.sqrt(s_type_a ** 2 + (tb["u_spec_m"] or 0.0) ** 2 + (tb["u_res_m"] or 0.0) ** 2)
    return {"u_c_m": u_c, "U95_m": COVERAGE_FACTOR * u_c}


def summarize(trials: pd.DataFrame, type_b: dict, metadata: dict | None = None) -> pd.DataFrame:
    """One baseline_statistics row per (lidar, target), with target metadata."""
    from src.report_common import natural_sort  # local import keeps this module UI-free
    metadata = metadata or {}
    rows = []
    for (lidar, target), group in trials.groupby(["lidar_id", "target"]):
        meta = metadata.get(str(target), {})
        row = {"lidar_id": lidar, "target": target, "serial_number": meta.get("serial_number", ""),
               "nominal_range_m": meta.get("nominal_range"), "reflectivity": meta.get("reflectivity")}
        row.update(baseline_statistics(group, type_b))
        rows.append(row)
    summary = pd.DataFrame(rows)
    return summary if summary.empty else natural_sort(summary, ["target", "lidar_id"])


# ----------------------------------------------------------------------------- §4 / §5 comparison

def hodges_lehmann_shift(base: np.ndarray, new: np.ndarray) -> float:
    """Median of all pairwise differences new_j − base_i."""
    return float(np.median(np.subtract.outer(new, base)))


def normality_concern(values: np.ndarray) -> str:
    """Reason the trial means should not be treated as normal, or '' if none found."""
    reasons = []
    if len(values) >= 3 and np.ptp(values) > 0:
        if stats.shapiro(values).pvalue < ALPHA:
            reasons.append("Shapiro-Wilk p < 0.05")
    mad = stats.median_abs_deviation(values, scale="normal") if len(values) >= 3 else 0.0
    if mad > 0 and np.any(np.abs(values - np.median(values)) / mad > OUTLIER_Z):
        reasons.append(f"outlier (robust z > {OUTLIER_Z})")
    return "; ".join(reasons)


def compare_conditions(base: pd.DataFrame, new: pd.DataFrame, base_row: dict, new_row: dict,
                       type_b: dict) -> dict:
    """Protocol §4-§5 for one lidar on one target: baseline trials vs changed-condition trials."""
    xb = base["trial_mean_m"].to_numpy(dtype=float)
    xn = new["trial_mean_m"].to_numpy(dtype=float)
    sb = base["within_trial_sd_m"].to_numpy(dtype=float)
    sn = new["within_trial_sd_m"].to_numpy(dtype=float)
    out = {"k_base": len(xb), "k_new": len(xn),
           "mean_base_m": float(xb.mean()), "mean_new_m": float(xn.mean()),
           "r_base_m": base_row["r_m"]}
    if len(xb) < 2 or len(xn) < 2:
        out["note"] = "fewer than two trials in a condition; not tested"
        return out

    # §4 mean shift: Welch's t-test, Welch-Satterthwaite CI
    delta = float(xn.mean() - xb.mean())
    welch = stats.ttest_ind(xn, xb, equal_var=False)
    vb, vn = xb.var(ddof=1) / len(xb), xn.var(ddof=1) / len(xn)
    se = math.sqrt(vb + vn)
    dof = (vb + vn) ** 2 / (vb ** 2 / (len(xb) - 1) + vn ** 2 / (len(xn) - 1)) if se > 0 else np.nan
    half = stats.t.ppf(1 - (1 - CONFIDENCE) / 2, dof) * se if se > 0 else 0.0
    out.update({"delta_m": delta, "welch_t": float(welch.statistic), "welch_df": dof,
                "welch_p": float(welch.pvalue), "delta_ci_low_m": delta - half, "delta_ci_high_m": delta + half})

    mw = stats.mannwhitneyu(xn, xb, alternative="two-sided")
    out["mw_p"] = float(mw.pvalue)
    out["hl_shift_m"] = hodges_lehmann_shift(xb, xn)

    concern = "; ".join(f"{name}: {c}" for name, c in
                        (("baseline", normality_concern(xb)), ("changed", normality_concern(xn))) if c)
    out["normality_concern"] = concern
    if concern:
        out["shift_test"], out["shift_p"], out["shift_estimate_m"] = "Mann-Whitney U", out["mw_p"], out["hl_shift_m"]
    else:
        out["shift_test"], out["shift_p"], out["shift_estimate_m"] = "Welch t", out["welch_p"], delta
    out["shift_significant"] = bool(out["shift_p"] < ALPHA)
    out["shift_practical"] = bool(np.isfinite(base_row["r_m"]) and abs(out["shift_estimate_m"]) > base_row["r_m"])

    # §5A run-to-run repeatability: Brown-Forsythe (median-centred Levene) on trial means
    out["s_base_m"], out["s_new_m"] = base_row["s_I_m"], new_row["s_I_m"]
    out["s_ratio"] = out["s_new_m"] / out["s_base_m"] if out["s_base_m"] > 0 else np.nan
    out["r_new_m"] = new_row["r_m"]
    with np.errstate(divide="ignore", invalid="ignore"):
        bf = stats.levene(xn, xb, center="median")
    out["bf_stat"], out["bf_p"] = float(bf.statistic), float(bf.pvalue)
    out["between_change"] = _direction(out["bf_p"], out["s_new_m"], out["s_base_m"])

    # §5B within-trial point scatter: Mann-Whitney U on s_i, Welch t on ln(s_i²)
    out["si_median_base_m"], out["si_median_new_m"] = float(np.median(sb)), float(np.median(sn))
    out["si_ratio"] = out["si_median_new_m"] / out["si_median_base_m"] if out["si_median_base_m"] > 0 else np.nan
    out["si_mw_p"] = float(stats.mannwhitneyu(sn, sb, alternative="two-sided").pvalue)
    if np.all(sb > 0) and np.all(sn > 0):
        out["si_logvar_p"] = float(stats.ttest_ind(np.log(sn ** 2), np.log(sb ** 2), equal_var=False).pvalue)
    else:
        out["si_logvar_p"] = np.nan
    out["within_change"] = _direction(out["si_mw_p"], out["si_median_new_m"], out["si_median_base_m"])

    # Updated GUM budget for the changed condition when its Type A uncertainty increased
    out["U95_base_m"] = base_row["U95_m"]
    tb = type_b_for(type_b, str(base["lidar_id"].iloc[0]))
    out["U95_new_m"] = gum_budget(new_row["s_I_m"], tb)["U95_m"]
    out["uncertainty_increased"] = out["between_change"] == "increased" or out["within_change"] == "increased"
    return out


def _direction(p: float, new: float, base: float) -> str:
    if not np.isfinite(p) or p >= ALPHA:
        return "no change"
    return "increased" if new > base else "decreased"


def compare(base_trials: pd.DataFrame, new_trials: pd.DataFrame, type_b: dict,
            metadata: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare every (lidar, target) present in both conditions.

    :return: (comparison rows, baseline summary, changed-condition summary)
    """
    from src.report_common import natural_sort
    base_summary = summarize(base_trials, type_b, metadata)
    new_summary = summarize(new_trials, type_b, metadata)
    rows = []
    for (lidar, target), new_group in new_trials.groupby(["lidar_id", "target"]):
        base_group = base_trials[(base_trials["lidar_id"] == lidar) & (base_trials["target"] == target)]
        if base_group.empty:
            continue
        pick = lambda s: s[(s["lidar_id"] == lidar) & (s["target"] == target)].iloc[0].to_dict()
        row = {"lidar_id": lidar, "target": target}
        row.update(compare_conditions(base_group, new_group, pick(base_summary), pick(new_summary), type_b))
        rows.append(row)
    comparison = pd.DataFrame(rows)
    if not comparison.empty:
        comparison = natural_sort(comparison, ["target", "lidar_id"])
    return comparison, base_summary, new_summary
