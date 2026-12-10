"""Changed-condition comparison report (protocol §4-§5): does a changed experimental variable shift the
measured distance, or change run-to-run or within-trial uncertainty, relative to a baseline experiment?"""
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
from src.uncertainty_stats import load_type_b, compare, ALPHA, REPEATABILITY_FACTOR
from src.report_common import (
    canvas_with_header, natural_key, natural_sort, load_target_metadata, target_heading, target_details,
    fmt_p, fmt_num, fmt_cm_signed, report_styles, table_style, SERIES_COLORS, STATUS_TINTS, NAVY, TEAL, RUST,
)
from src.report_charts import strip_chart, forest_chart, day_slots
from src.repeatability_processor import failures_table, missing_type_b, type_b_rows, mount_offset_section
from src.mount_offsets import load_mount_offsets

BASE_COLOR, NEW_COLOR = SERIES_COLORS[0], SERIES_COLORS[1]


def shift_verdict(row) -> tuple[str, str]:
    """(label, status tint key) for the mean-shift decision."""
    if pd.isna(row.get("shift_p")):
        return "Not tested", "neutral"
    if row["shift_significant"] and row["shift_practical"]:
        return "Shift > r", "critical"
    if row["shift_significant"]:
        return "Shift ≤ r", "warning"
    return "No shift", "neutral"


def change_verdict(direction) -> tuple[str, str]:
    if not isinstance(direction, str):
        return "Not tested", "neutral"
    return {"increased": ("Increased", "serious"), "decreased": ("Decreased", "good")}.get(
        direction, ("No change", "neutral"))


class ExperimentComparisonAnalyzer:
    """Compare a changed-condition experiment against a baseline experiment, lidar by lidar and
    target by target. Lidars and targets are matched by name."""

    def __init__(self, baseline_dir, changed_dir, experiment_file=None, type_b_file=None, chart_lidars=None,
                 mount_offsets_file=None):
        """
        :param mount_offsets_file: YAML of per-lidar static offsets to the tripod plate reference point
            (see cfg/lidar_mount_offsets.yaml), applied to both conditions. None measures ranges from
            each lidar's origin.
        """
        self.baseline_dir = str(baseline_dir)
        self.changed_dir = str(changed_dir)
        self.baseline_name = os.path.basename(os.path.normpath(self.baseline_dir))
        self.changed_name = os.path.basename(os.path.normpath(self.changed_dir))
        self.experiment_file = experiment_file
        self.target_metadata = load_target_metadata(experiment_file)
        self.type_b_file = type_b_file
        self.type_b = load_type_b(type_b_file)
        self.chart_lidars = list(chart_lidars) if chart_lidars else None
        self.mount_offsets_file = mount_offsets_file
        self.mount_offsets = {}  # loaded in run(), so a malformed file is reported as an analysis error

    def output_path(self, suffix) -> str:
        return os.path.join(self.changed_dir, f"comparison_vs_{self.baseline_name}_{suffix}")

    def run(self, progress=None) -> str:
        """Scan both conditions, run the tests, write CSVs and the PDF. Returns the PDF path."""
        self.mount_offsets = load_mount_offsets(self.mount_offsets_file)
        self.base_trials, self.base_failures = TrialAggregator(
            self.baseline_dir, mount_offsets=self.mount_offsets).scan(progress)
        self.new_trials, self.new_failures = TrialAggregator(
            self.changed_dir, mount_offsets=self.mount_offsets).scan(progress)
        if self.base_trials.empty:
            raise ValueError(f"No saved target points found under {self.baseline_dir}")
        if self.new_trials.empty:
            raise ValueError(f"No saved target points found under {self.changed_dir}")
        self.results, self.base_summary, self.new_summary = compare(
            self.base_trials, self.new_trials, self.type_b, self.target_metadata)
        if self.results.empty:
            raise ValueError("No lidar/target pair appears in both the baseline and the changed condition")

        trials = pd.concat([self.base_trials.assign(condition="baseline"),
                            self.new_trials.assign(condition="changed")], ignore_index=True)
        natural_sort(trials, ["condition", "lidar_id", "target", "trial_id"]).to_csv(
            self.output_path("trials.csv"), index=False)
        self.results.to_csv(self.output_path("results.csv"), index=False)
        print(f"Exported CSVs: {self.output_path('trials.csv')}, {self.output_path('results.csv')}")
        return self.export_pdf_report()

    # ------------------------------------------------------------------ helpers

    def _pairs_not_compared(self) -> list:
        base = set(map(tuple, self.base_trials[["lidar_id", "target"]].astype(str).values))
        new = set(map(tuple, self.new_trials[["lidar_id", "target"]].astype(str).values))
        out = [(l, t, "baseline only") for l, t in base - new] + [(l, t, "changed only") for l, t in new - base]
        return sorted(out, key=lambda x: (natural_key(x[1]), natural_key(x[0])))

    def _lidars(self) -> list:
        return sorted(self.results["lidar_id"].astype(str).unique(), key=natural_key)

    def _chart_lidars(self) -> list:
        lidars = self._lidars()
        if self.chart_lidars:
            chosen = [l for l in self.chart_lidars if l in lidars]
            if chosen:
                return chosen
        return lidars

    def _forest_charts(self) -> list:
        charts = []
        for lidar in self._chart_lidars():
            ldf = natural_sort(self.results[self.results["lidar_id"] == lidar], ["target"])
            rows = []
            for _, r in ldf.iterrows():
                meta = self.target_metadata.get(str(r["target"]), {})
                label = str(r["target"])
                if meta.get("nominal_range") is not None:
                    label += f"  {meta['nominal_range']} m"
                if meta.get("reflectivity") is not None:
                    label += f" · {meta['reflectivity'] * 100:.0f}%"
                rows.append({"label": label,
                             "delta_cm": r.get("delta_m", np.nan) * 100,
                             "ci_low_cm": r.get("delta_ci_low_m", np.nan) * 100,
                             "ci_high_cm": r.get("delta_ci_high_m", np.nan) * 100,
                             "r_cm": r["r_base_m"] * 100,
                             "significant": bool(r.get("shift_significant", False))})
            charts.append(forest_chart(lidar, f"{self.changed_name} vs {self.baseline_name}", rows, BASE_COLOR))
        return charts

    def _target_charts(self) -> list:
        lidars = self._chart_lidars()
        charts = []
        for target in sorted(self.results["target"].astype(str).unique(), key=natural_key):
            meta = self.target_metadata.get(target, {})
            pairs = self.results[self.results["target"] == target]
            present = [l for l in lidars if l in set(pairs["lidar_id"].astype(str))]
            if not present:
                continue
            if meta.get("nominal_range") is not None:
                reference, x_label = float(meta["nominal_range"]), "Trial mean − nominal range (cm)"
            else:
                reference = float(self.base_trials[self.base_trials["target"] == target]["trial_mean_m"].mean())
                x_label = "Trial mean − baseline mean (cm)"
            rows = []
            for lidar in present:
                for name, trials, summary, color, marker in (
                        ("baseline", self.base_trials, self.base_summary, BASE_COLOR, "o"),
                        ("changed", self.new_trials, self.new_summary, NEW_COLOR, "s")):
                    tdf = trials[(trials["target"] == target) & (trials["lidar_id"] == lidar)]
                    srow = summary[(summary["target"] == target) & (summary["lidar_id"] == lidar)].iloc[0]
                    rows.append({
                        "label": f"{lidar}\n{name} · k={len(tdf)}", "color": color, "marker": marker,
                        "offsets_cm": (tdf["trial_mean_m"] - reference) * 100,
                        "day_slot": day_slots(tdf["day"].astype(str), list(trials["day"].astype(str).unique())),
                        "sd_cm": tdf["within_trial_sd_m"] * 100,
                        "hollow": (tdf["fit_method"].astype(str) != FIT_METHOD_PLANE).to_numpy(),
                        "centre_cm": (srow["trial_mean_m"] - reference) * 100,
                        "half_width_cm": srow["U95_m"] * 100,
                        "median_sd_cm": srow["within_sd_median_m"] * 100,
                    })
            serial = meta.get("serial_number")
            buffer, height = strip_chart(f"{target}  ·  SN {serial}" if serial else target,
                                         target_details(self.target_metadata, target), rows, x_label)
            charts.append((buffer, height))
        return charts

    # ------------------------------------------------------------------ PDF

    def export_pdf_report(self) -> str:
        pdf_path = self.output_path("report.pdf")
        s = report_styles()
        res = self.results
        n_pairs = len(res)

        story = [
            Paragraph("Changed-Condition Comparison Report", s["title"]),
            Paragraph(f"Changed condition: <b>{self.changed_name}</b> ({len(self.new_trials)} trials) · "
                      f"Baseline: <b>{self.baseline_name}</b> ({len(self.base_trials)} trials) · "
                      f"{n_pairs} lidar/target pairs compared", s["body"]),
            Spacer(1, 4),
            HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0D9488"), spaceAfter=8),
        ]

        # Method
        story.append(Paragraph("Method", s["section"]))
        for text in [
            "Each trial is reduced to its unweighted mean range x<sub>i</sub> and within-trial SD s<sub>i</sub>; "
            "the tests below compare one value per trial. The baseline precision s<sub>I</sub> and repeatability "
            f"limit r = {REPEATABILITY_FACTOR} · s<sub>I</sub> follow the baseline repeatability report (with "
            "the day-drift ANOVA). Because both conditions use the same fixture and sensors, Type B terms cancel "
            "and r, not U<sub>95</sub>, is the practical reference.",
            "<b>Mean shift.</b> Δ = mean(changed) − mean(baseline). Welch's two-sample t-test (unequal variances) "
            "with a Welch-Satterthwaite 95% CI of Δ. When either condition's trial means fail a Shapiro-Wilk test "
            "(p &lt; 0.05) or contain an outlier (robust z &gt; 3.5), the Mann-Whitney U test is used instead and "
            "the shift is the Hodges-Lehmann median of pairwise differences. <b>Statistically significant</b>: "
            f"p &lt; {ALPHA}. <b>Practically significant</b>: |shift| &gt; baseline r.",
            "<b>Run-to-run precision.</b> Brown-Forsythe test (median-centred Levene) on the trial means of the two "
            "conditions; reported with the ratio s<sub>I,new</sub>/s<sub>I,base</sub> and r<sub>new</sub>.",
            "<b>Within-trial point scatter.</b> Each trial's s<sub>i</sub> is one observation. Mann-Whitney U on "
            "s<sub>i</sub> decides; Welch's t on ln(s<sub>i</sub>²) is reported alongside.",
            "<b>Updated uncertainty.</b> When either precision measure increases significantly, U<sub>95,new</sub> "
            "is the GUM budget recomputed with the changed condition's s<sub>I</sub> in place of the baseline's.",
            f"<b>Multiple comparisons.</b> {n_pairs} pairs × 3 tests are run at α = {ALPHA} each with no "
            f"correction, so about {0.05 * n_pairs * 3:.0f} 'significant' results are expected by chance alone "
            "even with no real effect. Weigh isolated results against the pattern across targets and lidars.",
        ]:
            story.append(Paragraph(text, s["body"]))
            story.append(Spacer(1, 3))

        missing = missing_type_b(self._lidars(), self.type_b)
        if missing:
            story.append(Paragraph(
                f"Type B inputs incomplete for: {', '.join(missing)} (missing terms taken as zero, so U<sub>95</sub> "
                "values are Type A lower bounds).", s["note"]))

        # Decision summary
        story.append(Paragraph("Decision Summary", s["section"]))
        story.append(Paragraph(
            "<b>Shift &gt; r</b>: statistically and practically significant. <b>Shift ≤ r</b>: statistically "
            "significant but within baseline run-to-run scatter. Precision columns: change in run-to-run "
            "(Brown-Forsythe) and within-trial (Mann-Whitney) spread. U<sub>95</sub> new is the changed "
            "condition's own budget (its s<sub>I</sub> with the same Type B terms); it is <b>bold</b> where a "
            "precision measure increased significantly, i.e. where it replaces the baseline U<sub>95</sub>. "
            "U<sub>95</sub> describes a trial mean, so a rise in within-trial scatter alone need not raise it. "
            "Lengths in cm.", s["body"]))
        story.append(Spacer(1, 3))
        head = ["Target", "LiDAR", "k base / new", "Shift (cm)", "Mean shift", "Run-to-run", "Within-trial",
                "U_95 base", "U_95 new"]
        rows = [[Paragraph(h.replace("U_95", "U<sub>95</sub>"), s["head_cell"]) for h in head]]
        tints = []
        for i, (_, r) in enumerate(res.iterrows(), start=1):
            shift_label, shift_tint = shift_verdict(r)
            between_label, between_tint = change_verdict(r.get("between_change"))
            within_label, within_tint = change_verdict(r.get("within_change"))
            updated = bool(r.get("uncertainty_increased", False))
            rows.append([str(r["target"]), str(r["lidar_id"]), f"{r['k_base']} / {r['k_new']}",
                         fmt_cm_signed(r.get("shift_estimate_m", np.nan)), shift_label, between_label, within_label,
                         fmt_cm(r.get("U95_base_m", np.nan)),
                         fmt_cm(r.get("U95_new_m", np.nan))])
            if updated:
                tints.append(('FONTNAME', (8, i), (8, i), 'Helvetica-Bold'))
            for col, tint in ((4, shift_tint), (5, between_tint), (6, within_tint)):
                if tint != "neutral":
                    tints.append(('BACKGROUND', (col, i), (col, i), colors.HexColor(STATUS_TINTS[tint])))
                    tints.append(('FONTNAME', (col, i), (col, i), 'Helvetica-Bold'))
        t = Table(rows, colWidths=[48, 80, 50, 48, 58, 58, 58, 52, 52], repeatRows=1)
        t.setStyle(TableStyle(table_style(NAVY) + tints))
        story.append(t)
        not_compared = self._pairs_not_compared()
        if not_compared:
            story.append(Spacer(1, 2))
            story.append(Paragraph("Not compared (data in one condition only): " + "; ".join(
                f"{t} {l} ({w})" for l, t, w in not_compared) + ".", s["note"]))

        # Forest plots
        story.append(Paragraph("Mean Shift by Target", s["section"]))
        story.append(Paragraph(
            "One chart per lidar. Each point is Δ with its Welch 95% CI; the grey band is ± the baseline "
            "repeatability limit r for that target. A filled point marks a statistically significant shift "
            "by the test used for that pair (Welch or Mann-Whitney); a point outside its grey band is "
            "practically significant.", s["body"]))
        story.append(Spacer(1, 4))
        for buffer, height in self._forest_charts():
            story.append(KeepTogether([Image(buffer, width=6.5 * inch, height=height * inch), Spacer(1, 6)]))

        # Detail tables
        story.append(Paragraph("Mean Shift Detail", s["section"]))
        rows = [[Paragraph(h, s["head_cell"]) for h in
                 ["Target", "LiDAR", "Mean base (m)", "Mean new (m)", "Δ (cm)", "95% CI of Δ (cm)", "Welch p",
                  "MW p", "HL shift (cm)", "Test used", "r base (cm)"]]]
        notes = []
        for _, r in res.iterrows():
            rows.append([str(r["target"]), str(r["lidar_id"]), fmt_num(r["mean_base_m"], 4),
                         fmt_num(r["mean_new_m"], 4), fmt_cm_signed(r.get("delta_m", np.nan)),
                         f"[{fmt_cm_signed(r.get('delta_ci_low_m', np.nan))}, "
                         f"{fmt_cm_signed(r.get('delta_ci_high_m', np.nan))}]",
                         fmt_p(r.get("welch_p", np.nan)), fmt_p(r.get("mw_p", np.nan)),
                         fmt_cm_signed(r.get("hl_shift_m", np.nan)), Paragraph(str(r.get("shift_test", "—")), s["cell"]),
                         fmt_cm(r["r_base_m"])])
            if isinstance(r.get("normality_concern"), str) and r["normality_concern"]:
                notes.append(f"{r['target']} {r['lidar_id']}: {r['normality_concern']}")
        t = Table(rows, colWidths=[42, 72, 44, 44, 38, 72, 34, 34, 40, 46, 38], repeatRows=1)
        t.setStyle(TableStyle(table_style(TEAL, stripe="#F0FDFA")))
        story.append(t)
        if notes:
            story.append(Spacer(1, 2))
            story.append(Paragraph("Mann-Whitney used because of: " + "; ".join(notes) + ".", s["note"]))

        story.append(Paragraph("Run-to-Run Precision Detail", s["section"]))
        rows = [[Paragraph(h, s["head_cell"]) for h in
                 ["Target", "LiDAR", "s<sub>I</sub> base (cm)", "s<sub>I</sub> new (cm)", "Ratio new/base",
                  "Brown-Forsythe p", "r base (cm)", "r new (cm)", "Change"]]]
        for _, r in res.iterrows():
            rows.append([str(r["target"]), str(r["lidar_id"]), fmt_cm(r.get("s_base_m", np.nan)),
                         fmt_cm(r.get("s_new_m", np.nan)), fmt_num(r.get("s_ratio", np.nan), 2),
                         fmt_p(r.get("bf_p", np.nan)), fmt_cm(r["r_base_m"]), fmt_cm(r.get("r_new_m", np.nan)),
                         change_verdict(r.get("between_change"))[0]])
        t = Table(rows, colWidths=[46, 84, 54, 54, 54, 60, 50, 50, 52], repeatRows=1)
        t.setStyle(TableStyle(table_style(TEAL, stripe="#F0FDFA")))
        story.append(t)

        story.append(Paragraph("Within-Trial Point Scatter Detail", s["section"]))
        rows = [[Paragraph(h, s["head_cell"]) for h in
                 ["Target", "LiDAR", "Median s<sub>i</sub> base (cm)", "Median s<sub>i</sub> new (cm)",
                  "Ratio new/base", "Mann-Whitney p", "Welch p on ln(s<sub>i</sub>²)", "Change"]]]
        for _, r in res.iterrows():
            rows.append([str(r["target"]), str(r["lidar_id"]), fmt_cm(r.get("si_median_base_m", np.nan)),
                         fmt_cm(r.get("si_median_new_m", np.nan)), fmt_num(r.get("si_ratio", np.nan), 2),
                         fmt_p(r.get("si_mw_p", np.nan)), fmt_p(r.get("si_logvar_p", np.nan)),
                         change_verdict(r.get("within_change"))[0]])
        t = Table(rows, colWidths=[46, 90, 66, 66, 56, 60, 66, 54], repeatRows=1)
        t.setStyle(TableStyle(table_style(TEAL, stripe="#F0FDFA")))
        story.append(t)

        # Per-target charts
        story.append(Paragraph("Trials by Target", s["section"]))
        story.append(Paragraph(
            "For each lidar, baseline trials (blue circles) sit above changed-condition trials (orange squares). "
            "Left: trial means as offsets from the nominal range, spread vertically by acquisition day; the bold "
            "marker is the condition mean with a bar of ± U<sub>95</sub>. Right: within-trial SD s<sub>i</sub> "
            "with a tick at the median. Hollow markers are trials fitted with the ring-line or fixed-beam "
            "fallback.", s["body"]))
        story.append(Spacer(1, 4))
        for buffer, height in self._target_charts():
            story.append(KeepTogether([Image(buffer, width=6.5 * inch, height=height * inch), Spacer(1, 6)]))

        # Type B and failures
        story.append(Paragraph("Type B Inputs", s["section"]))
        tb = Table([["LiDAR", "Accuracy a (cm)", "Resolution step (cm)", "u_spec (cm)", "u_res (cm)"]]
                   + type_b_rows(self._lidars(), self.type_b), colWidths=[120, 90, 90, 100, 104], repeatRows=1)
        tb.setStyle(TableStyle(table_style(NAVY)))
        story.append(tb)
        story.extend(mount_offset_section(self._lidars(), self.mount_offsets, self.mount_offsets_file, s))
        story.append(Paragraph("Fit Failures", s["section"]))
        story.extend(failures_table(self.base_failures, s, label="<b>Baseline.</b> "))
        story.append(Spacer(1, 6))
        story.extend(failures_table(self.new_failures, s, label="<b>Changed condition.</b> "))
        story.append(Spacer(1, 6))
        story.append(Paragraph(f"Per-trial values for both conditions: <i>{os.path.basename(self.output_path('trials.csv'))}</i>.",
                               s["body"]))

        doc = SimpleDocTemplate(pdf_path, pagesize=letter, leftMargin=54, rightMargin=54, topMargin=54,
                                bottomMargin=54, title="Changed-Condition Comparison Report")
        doc.build(story, canvasmaker=canvas_with_header(
            f"Changed-Condition Comparison: {self.changed_name} vs {self.baseline_name}"))
        print(f"Exported PDF report: {pdf_path}")
        return pdf_path
