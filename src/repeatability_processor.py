"""Baseline repeatability report (protocol §1-§3) for one experiment's results directory."""
import os

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether,
                                HRFlowable)

from src.target_processing import FIT_METHOD_PLANE, fmt_cm
from src.trial_aggregation import TrialAggregator
from src.mount_offsets import load_mount_offsets, offset_for, has_offset
from src.uncertainty_stats import (load_type_b, type_b_for, summarize, ALPHA, LOW_N_FRACTION,
                                   REPEATABILITY_FACTOR, COVERAGE_FACTOR)
from src.report_common import (
    canvas_with_header, natural_key, natural_sort, load_target_metadata, target_heading, target_details,
    fit_method_label, fit_method_mix, fmt_p, fmt_num, report_styles, table_style, fit_methods_text, lidar_styles,
    NAVY, TEAL, RUST,
)
from src.report_charts import strip_chart, overview_chart, day_slots

OUTPUT_STEM = "repeatability"


def chart_lidar_selection(available: list, chart_lidars: list | None) -> tuple[list, str]:
    """Lidars to chart, plus a note for the report when the selection had to change."""
    available = sorted(available, key=natural_key)
    if not chart_lidars:
        return available, ""
    selected = [l for l in chart_lidars if l in available]
    missing = [l for l in chart_lidars if l not in available]
    if not selected:
        return available, ("None of the selected chart lidars (" + ", ".join(chart_lidars)
                           + ") are in these results, so all lidars are charted.")
    note = f"Charted lidars: {', '.join(selected)}."
    if missing:
        note += f" Not in these results: {', '.join(missing)}."
    return selected, note


def type_b_rows(lidars: list, type_b: dict) -> list:
    """Rows of the Type B input table (one per lidar)."""
    rows = []
    for lidar in lidars:
        tb = type_b_for(type_b, lidar)
        rows.append([lidar,
                     "—" if tb["accuracy_m"] is None else f"± {fmt_cm(tb['accuracy_m'])}",
                     "—" if tb["resolution_m"] is None else fmt_cm(tb["resolution_m"]),
                     "—" if tb["u_spec_m"] is None else fmt_cm(tb["u_spec_m"]),
                     "—" if tb["u_res_m"] is None else fmt_cm(tb["u_res_m"])])
    return rows


def missing_type_b(lidars: list, type_b: dict) -> list:
    return [l for l in lidars if not type_b_for(type_b, l)["type_b_complete"]]


def mount_offset_section(lidars: list, offsets: dict, offsets_file, s: dict) -> list:
    """Flowables for the Mount Offsets section: one row per lidar."""
    source = os.path.basename(offsets_file) if offsets_file else "none"
    out = [Paragraph("Mount Offsets", s["section"]),
           Paragraph(f"Per-lidar offsets from <i>{source}</i>. Where a translation is given, every point's range "
                     "is measured from the reference point on the tripod plate, |R·p + t|, instead of from the "
                     "lidar's own origin. This moves the trial means and the mean range. s<sub>i</sub> is unchanged, and "
                     "s<sub>r</sub>, s<sub>day</sub> and s<sub>I</sub> change only slightly, through the "
                     "per-trial pose changing how the lever arm projects onto each beam.", s["body"]),
           Spacer(1, 3)]
    rows = [["LiDAR", "Translation x, y, z (cm)", "Rotation r, p, y (°)", "|t| (cm)", "Ranges from"]]
    unset = []
    for lidar in lidars:
        entry = offset_for(offsets, lidar)
        t, rpy = entry["translation_m"], entry["rotation_rpy_deg"]
        active = has_offset(entry)
        if not active:
            unset.append(lidar)
        rows.append([lidar, ", ".join(fmt_cm(v) for v in t), ", ".join(f"{v:g}" for v in rpy),
                     fmt_cm(float((t ** 2).sum() ** 0.5)), "Plate point" if active else "LiDAR origin"])
    table = Table(rows, colWidths=[120, 130, 110, 60, 84], repeatRows=1)
    table.setStyle(TableStyle(table_style(NAVY)))
    out.append(table)
    if unset:
        out += [Spacer(1, 2), Paragraph(
            f"No mount offset for: {', '.join(unset)}. Their ranges are measured from the lidar's own origin, so "
            "their mean ranges are not on the same reference as lidars with an offset.", s["note"])]
    return out


class LiDARRepeatabilityAnalyzer:
    """Evaluate repeatability of repeated, nominally identical trials of one experiment."""

    def __init__(self, root_dir="results", experiment_file=None, chart_lidars=None, type_b_file=None,
                 mount_offsets_file=None):
        """
        :param chart_lidars: lidar names to plot in the per-target charts, in legend order.
            None plots every lidar. Tables always include every lidar.
        :param type_b_file: YAML of per-lidar Type B inputs (see cfg/lidar_type_b_uncertainty.yaml)
        :param mount_offsets_file: YAML of per-lidar static offsets to the tripod plate reference
            point (see cfg/lidar_mount_offsets.yaml). None measures ranges from each lidar's origin.
        """
        self.root_dir = str(root_dir)
        self.experiment_file = experiment_file
        self.target_metadata = load_target_metadata(experiment_file)
        self.chart_lidars = list(chart_lidars) if chart_lidars else None
        self.type_b_file = type_b_file
        self.type_b = load_type_b(type_b_file)
        self.mount_offsets_file = mount_offsets_file
        self.mount_offsets = {}  # loaded in run(), so a malformed file is reported as an analysis error
        self.trials = pd.DataFrame()
        self.failures = pd.DataFrame()
        self.summary = pd.DataFrame()

    def output_path(self, suffix) -> str:
        return os.path.join(self.root_dir, f"{OUTPUT_STEM}_{suffix}")

    def run(self, progress=None) -> str:
        """Scan, compute, write CSVs and the PDF. Returns the PDF path."""
        self.mount_offsets = load_mount_offsets(self.mount_offsets_file)
        self.trials, self.failures = TrialAggregator(self.root_dir, mount_offsets=self.mount_offsets).scan(progress)
        if self.trials.empty:
            raise ValueError(f"No saved target points found under {self.root_dir}")
        self.summary = summarize(self.trials, self.type_b, self.target_metadata)

        natural_sort(self.trials, ["lidar_id", "target", "trial_id"]).to_csv(self.output_path("trials.csv"), index=False)
        self.summary.to_csv(self.output_path("summary.csv"), index=False)
        self.failures.to_csv(self.output_path("fit_failures.csv"), index=False)
        print(f"Exported CSVs: {self.output_path('trials.csv')}, {self.output_path('summary.csv')}")
        return self.export_pdf_report()

    # ------------------------------------------------------------------ charts

    def all_targets(self) -> list:
        names = set(self.target_metadata) | set(self.trials["target"].astype(str))
        return sorted(names, key=natural_key)

    def _target_charts(self, lidars: list, styles: dict) -> list:
        """[(PNG buffer or None, height, target)] with one strip chart per target."""
        all_days = sorted(self.trials["day"].astype(str).unique(), key=natural_key)
        charts = []
        for target in self.all_targets():
            tdf = self.trials[(self.trials["target"].astype(str) == target)
                              & self.trials["lidar_id"].astype(str).isin(lidars)]
            present = [l for l in lidars if l in set(tdf["lidar_id"].astype(str))]
            if not present:
                charts.append((None, 0, target))
                continue
            meta = self.target_metadata.get(target, {})
            if meta.get("nominal_range") is not None:
                reference, x_label = float(meta["nominal_range"]), "Trial mean − nominal range (cm)"
            else:
                reference, x_label = float(tdf["trial_mean_m"].mean()), "Trial mean − mean of all trials (cm)"
            rows = []
            for lidar in present:
                ldf = tdf[tdf["lidar_id"].astype(str) == lidar]
                srow = self.summary[(self.summary["lidar_id"] == lidar) & (self.summary["target"] == target)].iloc[0]
                rows.append({
                    "label": f"{lidar}  (k={len(ldf)})", "color": styles[lidar]["color"],
                    "marker": styles[lidar]["marker"],
                    "offsets_cm": (ldf["trial_mean_m"] - reference) * 100,
                    "day_slot": day_slots(ldf["day"].astype(str), all_days),
                    "sd_cm": ldf["within_trial_sd_m"] * 100,
                    "hollow": (ldf["fit_method"].astype(str) != FIT_METHOD_PLANE).to_numpy(),
                    "centre_cm": (srow["trial_mean_m"] - reference) * 100,
                    "half_width_cm": srow["U95_m"] * 100,
                    "median_sd_cm": srow["within_sd_median_m"] * 100,
                })
            serial = meta.get("serial_number")
            buffer, height = strip_chart(f"{target}  ·  SN {serial}" if serial else target,
                                         target_details(self.target_metadata, target), rows, x_label)
            charts.append((buffer, height, target))
        return charts

    # ------------------------------------------------------------------ PDF

    def export_pdf_report(self) -> str:
        pdf_path = self.output_path("report.pdf")
        s = report_styles()
        df, summary = self.trials, self.summary
        all_lidars = sorted(df["lidar_id"].astype(str).unique(), key=natural_key)
        chart_lidars, chart_note = chart_lidar_selection(all_lidars, self.chart_lidars)
        styles = lidar_styles(chart_lidars)
        experiment = os.path.basename(os.path.normpath(self.root_dir))
        days = sorted(df["day"].astype(str).unique(), key=natural_key)

        story = [
            Paragraph("LiDAR Baseline Repeatability &amp; Uncertainty Report", s["title"]),
            Paragraph(f"Experiment: <b>{experiment}</b> · {len(all_lidars)} lidar(s) · {len(df)} trials over "
                      f"{len(days)} acquisition day(s) ({', '.join(days)})", s["body"]),
            Spacer(1, 4),
            HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0D9488"), spaceAfter=8),
        ]

        # Method
        story.append(Paragraph("Method", s["section"]))
        for text in [
            "<b>1. Trial aggregation.</b> Each trial (one bag, one lidar, one target) is reduced to its "
            "unweighted trial mean range x<sub>i</sub> (mean of the points' ranges, measured from the tripod "
            "plate reference point where a mount offset is given; see Mount Offsets) and its within-trial "
            "standard deviation s<sub>i</sub>. All between-trial statistics use one value per trial, so trials "
            "with more points do not carry more weight (no pseudoreplication). An inverse-variance weighted "
            f"mean (weights n<sub>i</sub>/s<sub>i</sub>²) is given in the CSV, and trials with n<sub>i</sub> below "
            f"{LOW_N_FRACTION:.0%} of the median are flagged as degraded.",
            "<b>2. Multi-day drift.</b> The acquisition day comes from the points' timestamps. A one-way ANOVA "
            f"of trial means by day tests for drift. When p ≥ {ALPHA}, s<sub>r</sub> is the sample SD of all "
            "trial means and s<sub>day</sub> = 0. When p &lt; "
            f"{ALPHA}, s<sub>r</sub> is the within-day SD (√MS<sub>within</sub>) and s<sub>day</sub> the "
            "between-day variance component (ISO 5725-3, unbalanced). The precision used for limits and "
            "comparisons is the intermediate precision s<sub>I</sub> = √(s<sub>r</sub>² + s<sub>day</sub>²), "
            "which equals s<sub>r</sub> without drift. Its 95% CI uses χ² with k − 1 degrees of freedom.",
            f"<b>3. Repeatability limit.</b> r = {REPEATABILITY_FACTOR} · s<sub>I</sub>: the largest difference "
            "expected between two independent trials at 95% confidence.",
            "<b>4. GUM budget.</b> u<sub>c</sub> = √(s<sub>r</sub>² + s<sub>day</sub>² + u<sub>spec</sub>² + "
            "u<sub>res</sub>²), with u<sub>spec</sub> = a/√3 (manufacturer accuracy ±a, rectangular) and "
            f"u<sub>res</sub> = step/√12; U<sub>95</sub> = {COVERAGE_FACTOR:g} · u<sub>c</sub>. U<sub>95</sub> "
            "describes a single trial mean. For A/B comparisons on the same fixture and sensor the Type B terms "
            "cancel, so s<sub>I</sub> and r are the comparison reference, not U<sub>95</sub>.",
        ]:
            story.append(Paragraph(text, s["body"]))
            story.append(Spacer(1, 3))

        # Type B inputs
        story.append(Paragraph("Type B Inputs", s["section"]))
        source = os.path.basename(self.type_b_file) if self.type_b_file else "none"
        story.append(Paragraph(f"Per-lidar inputs from <i>{source}</i>. Values in cm.", s["body"]))
        story.append(Spacer(1, 3))
        tb_table = Table([["LiDAR", "Accuracy a", "Resolution step", "u_spec = a/√3", "u_res = step/√12"]]
                         + type_b_rows(all_lidars, self.type_b), colWidths=[120, 90, 90, 100, 104], repeatRows=1)
        tb_table.setStyle(TableStyle(table_style(NAVY)))
        story.append(tb_table)
        missing = missing_type_b(all_lidars, self.type_b)
        if missing:
            story.append(Spacer(1, 2))
            story.append(Paragraph(
                f"Type B inputs incomplete for: {', '.join(missing)}. Missing terms are taken as zero, so "
                "U<sub>95</sub> for these lidars is a Type A lower bound. Add them to the Type B YAML.", s["note"]))

        story.extend(mount_offset_section(all_lidars, self.mount_offsets, self.mount_offsets_file, s))

        # Overview
        overview = overview_chart(summary, chart_lidars, styles)
        if overview:
            buffer, height = overview
            story.append(KeepTogether([
                Paragraph("Precision vs Range", s["section"]),
                Paragraph("Run-to-run intermediate precision s<sub>I</sub> (top) and median within-trial point "
                          "scatter s<sub>i</sub> (bottom) for each target, by nominal range and reflectivity. "
                          + chart_note, s["body"]),
                Image(buffer, width=6.5 * inch, height=height * inch)]))

        # Targets
        if self.target_metadata:
            story.append(Paragraph("Targets", s["section"]))
            meta_rows = [["Target", "Serial No.", "Nominal Range (m)", "Reflectivity", "Size (m)", "Description"]]
            for name in sorted(self.target_metadata, key=natural_key):
                m = self.target_metadata[name]
                size = m.get("size")
                meta_rows.append([
                    name, m["serial_number"] or "—",
                    "—" if m["nominal_range"] is None else str(m["nominal_range"]),
                    "—" if m["reflectivity"] is None else f"{m['reflectivity'] * 100:.0f}%",
                    " × ".join(str(v) for v in size) if isinstance(size, (list, tuple)) else "—",
                    Paragraph(str(m["other_info"] or ""), s["cell_left"]),
                ])
            t_meta = Table(meta_rows, colWidths=[52, 70, 80, 64, 64, 174], repeatRows=1)
            t_meta.setStyle(TableStyle(table_style(NAVY)))
            story.append(t_meta)

        # Statistics by target
        story.append(Paragraph("Statistics by Target", s["section"]))
        story.append(Paragraph(
            "k: trials (days). Drift p: one-way ANOVA of trial means by day; <b>bold</b> when p &lt; "
            f"{ALPHA}, in which case s<sub>r</sub> is within-day and s<sub>day</sub> the between-day component. "
            "s<sub>I</sub>: intermediate precision with 95% CI. r: repeatability limit. Median s<sub>i</sub>: "
            "within-trial point scatter. All lengths in cm except the mean range.", s["body"]))
        headers = ["LiDAR", "k (days)", "Mean range (m)", "Drift p", "s_r", "s_day", "s_I [95% CI]", "r",
                   "Median s_i", "U_95", "Fit"]
        widths = [66, 34, 48, 34, 36, 36, 84, 36, 40, 36, 54]
        for target in self.all_targets():
            group = summary[summary["target"].astype(str) == target]
            block = [Paragraph(target_heading(self.target_metadata, target), s["target_head"])]
            if group.empty:
                block.append(Paragraph("No points or statistics for this target.", s["note"]))
                story.append(KeepTogether(block))
                continue
            rows = [[Paragraph(h.replace("s_r", "s<sub>r</sub>").replace("s_day", "s<sub>day</sub>")
                               .replace("s_I", "s<sub>I</sub>").replace("s_i", "s<sub>i</sub>")
                               .replace("U_95", "U<sub>95</sub>"), s["head_cell"]) for h in headers]]
            bold_cells = []
            for i, (_, r) in enumerate(group.iterrows(), start=1):
                tdf = df[(df["target"] == target) & (df["lidar_id"] == r["lidar_id"])]
                rows.append([
                    str(r["lidar_id"]), f"{r['k_trials']} ({r['n_days']})", fmt_num(r["trial_mean_m"], 4),
                    fmt_p(r["anova_p"]), fmt_cm(r["s_r_m"]), fmt_cm(r["s_day_m"]),
                    f"{fmt_cm(r['s_I_m'])} [{fmt_cm(r['s_I_ci_low_m'])}, {fmt_cm(r['s_I_ci_high_m'])}]",
                    fmt_cm(r["r_m"]), fmt_cm(r["within_sd_median_m"]), fmt_cm(r["U95_m"]),
                    Paragraph(fit_method_mix(tdf["fit_method"]), s["cell"]),
                ])
                if r["day_drift"]:
                    bold_cells.append(('FONTNAME', (3, i), (3, i), 'Helvetica-Bold'))
            t = Table(rows, colWidths=widths, repeatRows=1)
            t.setStyle(TableStyle(table_style(TEAL, stripe="#F0FDFA") + bold_cells))
            block.append(t)

            notes = []
            absent = [l for l in all_lidars if l not in set(group["lidar_id"].astype(str))]
            if absent:
                notes.append(f"No statistics from: {', '.join(absent)}.")
            low = group[group["low_n_trials"] > 0]
            if not low.empty:
                notes.append("Degraded trials (few points): " + ", ".join(
                    f"{r['lidar_id']} {r['low_n_trials']}" for _, r in low.iterrows()) + ".")
            failed = self.failures[self.failures["target"].astype(str) == target] if not self.failures.empty else self.failures
            if not failed.empty:
                notes.append(f"{len(failed)} trial(s) excluded; see Fit Failures.")
            if notes:
                block.append(Spacer(1, 2))
                block.append(Paragraph(" ".join(notes), s["note"]))
            story.append(KeepTogether(block))

        # Per-target charts
        story.append(Paragraph("Trials by Target", s["section"]))
        story.append(Paragraph(
            "Left: each dot is one trial mean, as an offset from the target's nominal range; dots are spread "
            "vertically by acquisition day (earliest day at the bottom of each row), so day-to-day drift shows "
            "as vertical bands sitting apart. The bold marker is the mean of the trial means with a bar of "
            "± U<sub>95</sub>. Right: each trial's within-trial SD s<sub>i</sub>; the vertical tick is the "
            "median. Hollow markers are trials fitted with the ring-line or fixed-beam fallback. " + chart_note,
            s["body"]))
        story.append(Spacer(1, 4))
        for buffer, height, target in self._target_charts(chart_lidars, styles):
            if buffer is None:
                story.append(Paragraph(f"<b>{target_heading(self.target_metadata, target)}</b>", s["body"]))
                story.append(Paragraph("No data from the charted lidars for this target.", s["note"]))
                story.append(Spacer(1, 6))
                continue
            story.append(KeepTogether([Image(buffer, width=6.5 * inch, height=height * inch), Spacer(1, 6)]))

        # Fit methods and failures
        story.append(Paragraph("Fit Methods and Failures", s["section"]))
        story.append(Paragraph(fit_methods_text(), s["body"]))
        story.append(Spacer(1, 4))
        story.extend(failures_table(self.failures, s))

        # Appendix
        story.append(Paragraph("Appendix: Per-Trial Values", s["section"]))
        rows = [["Target", "LiDAR", "Trial", "Day", "n_i", "Trial mean (m)", "s_i (cm)", "Fit"]]
        flagged = []
        sorted_trials = natural_sort(df, ["lidar_id", "target", "trial_id"])
        for i, (_, r) in enumerate(sorted_trials.iterrows(), start=1):
            rows.append([str(r["target"]), str(r["lidar_id"]), str(r["trial_id"]), str(r["day"]),
                         f"{int(r['n_points']):,}", f"{r['trial_mean_m']:.4f}", fmt_cm(r["within_trial_sd_m"]),
                         fit_method_label(r["fit_method"])])
            group_n = df[(df["target"] == r["target"]) & (df["lidar_id"] == r["lidar_id"])]["n_points"]
            if r["n_points"] < LOW_N_FRACTION * group_n.median():
                flagged.append(('TEXTCOLOR', (4, i), (4, i), RUST))
                flagged.append(('FONTNAME', (4, i), (4, i), 'Helvetica-Bold'))
        story.append(Paragraph(f"n<sub>i</sub> in bold rust: degraded trial (below {LOW_N_FRACTION:.0%} of the "
                               "median for that lidar and target).", s["body"]))
        story.append(Spacer(1, 3))
        t = Table(rows, colWidths=[50, 100, 36, 66, 50, 72, 56, 74], repeatRows=1)
        t.setStyle(TableStyle(table_style(colors.HexColor("#2B6CB0"), stripe="#F7FAFC") + flagged))
        story.append(t)

        doc = SimpleDocTemplate(pdf_path, pagesize=letter, leftMargin=54, rightMargin=54, topMargin=54,
                                bottomMargin=54, title="LiDAR Baseline Repeatability Report")
        doc.build(story, canvasmaker=canvas_with_header("LiDAR Baseline Repeatability & Uncertainty Report"))
        print(f"Exported PDF report: {pdf_path}")
        return pdf_path


def failures_table(failures: pd.DataFrame, s: dict, label: str = "") -> list:
    """Flowables listing trials with no usable fit, grouped by reason."""
    if failures.empty:
        return [Paragraph(f"{label}Every extracted trial was fitted; no trials were excluded.", s["body"])]
    out = [Paragraph(
        f"{label}Trials excluded from all statistics. <b>No fit</b>: target points were found but no model "
        "could be fitted. <b>No target points</b>: too few or no points in the target's search volume (e.g. "
        "outside this lidar's field of view). <b>Shared face</b>: two targets' saved faces from one bag share "
        "points, so the same face was saved for both and neither trial is used. Trials with the same reason "
        "are grouped.", s["body"]),
        Spacer(1, 3)]
    kind_labels = {"fit_failed": "No fit", "no_target_points": "No target points", "shared_points": "Shared face",
                   "manual_skip": "Skipped in review"}
    rows = [["Target", "LiDAR", "Trials", "Failure", "Reason"]]
    grouped = failures.fillna("").groupby(["target", "lidar_id", "failure_kind", "reason"], sort=False)["trial_id"]
    for (target, lidar, kind, reason), trials in sorted(grouped, key=lambda g: (natural_key(g[0][0]),
                                                                                natural_key(g[0][1]))):
        rows.append([str(target), str(lidar), ", ".join(sorted(trials.astype(str), key=natural_key)),
                     kind_labels.get(kind, kind or "—"), Paragraph(str(reason), s["cell_left"])])
    t = Table(rows, colWidths=[46, 92, 70, 62, 234], repeatRows=1)
    t.setStyle(TableStyle(table_style(RUST, stripe="#FFF7ED")))
    out.append(t)
    return out
