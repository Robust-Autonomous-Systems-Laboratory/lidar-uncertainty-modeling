"""Shared pieces of the PDF reports: page decorations, target metadata, styles and chart styling."""
import datetime
import os
import re

import numpy as np
import pandas as pd
import yaml
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas

from src.target_processing import (
    FIT_METHOD_PLANE, FIT_METHOD_RING_LINE, FIT_METHOD_BEAM, FIT_METHOD_LABELS, PLANE_MIN_ASPECT,
    PLANE_MIN_POINTS, RING_MIN_POINTS, RING_MIN_AZIMUTHS, BEAM_MIN_POINTS, BEAM_MAX_AZIMUTH_SPAN,
    CLUTTER_LINE_MIN_SIGMA, fmt_cm,
)

# Chart styling (dataviz reference palette, light mode): categorical hues in fixed order,
# recessive axes, text in ink colours rather than series colours.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SERIES_MARKERS = ["o", "s", "^", "D"]
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"
BAND_COLOR = "#efefef"

# Decision cells: pale status tints behind a text label, so meaning never rests on colour.
STATUS_TINTS = {"good": "#e3f5e6", "warning": "#fef3d6", "serious": "#fde5d9", "critical": "#f9dcdc",
                "neutral": "#ffffff"}

NAVY = colors.HexColor("#1A365D")
TEAL = colors.HexColor("#0F766E")
RUST = colors.HexColor("#9A3412")
RULE = colors.HexColor("#CBD5E1")


class NumberedCanvas(canvas.Canvas):
    """Running header and two-pass 'Page X of Y' numbering. Set HEADER on a subclass."""
    HEADER = "LiDAR Repeatability & Uncertainty Report"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#4A5568"))
        if self._pageNumber > 1:
            self.drawString(54, 750, self.HEADER)
            self.setStrokeColor(RULE)
            self.setLineWidth(0.5)
            self.line(54, 742, 558, 742)
        self.drawRightString(558, 36, f"Page {self._pageNumber} of {page_count}")
        self.drawString(54, 36, "ISO 5725 / GUM evaluation | Generated: "
                        + datetime.datetime.now().strftime('%Y-%m-%d'))
        self.setStrokeColor(RULE)
        self.setLineWidth(0.5)
        self.line(54, 48, 558, 48)
        self.restoreState()


def canvas_with_header(header: str):
    return type("HeaderCanvas", (NumberedCanvas,), {"HEADER": header})


def natural_key(text) -> list:
    """Sort key so 'target2' comes before 'target10'."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(text))]


def natural_sort(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Sort rows by the given columns using natural (number-aware) ordering."""
    order = sorted(range(len(df)), key=lambda i: [natural_key(df[c].iloc[i]) for c in columns])
    return df.iloc[order].reset_index(drop=True)


def parse_serial_number(target_cfg: dict) -> str:
    """Serial number from an explicit 'serial_number' key, else from 'SN ...' in other_info."""
    if target_cfg.get("serial_number") not in (None, ""):
        return str(target_cfg["serial_number"])
    match = re.search(r"\bS/?N[\s:#.]*([A-Za-z0-9-]+)", str(target_cfg.get("other_info", "")))
    return match.group(1) if match else ""


def load_target_metadata(experiment_file) -> dict:
    """{target name: {serial_number, nominal_range, reflectivity, size, other_info}} from the experiment YAML."""
    if not experiment_file or not os.path.exists(experiment_file):
        return {}
    with open(experiment_file, "r") as f:
        yaml_data = yaml.safe_load(f) or {}
    if not yaml_data:
        return {}
    _, targets = next(iter(yaml_data.items()))
    return {
        str(name): {
            "serial_number": parse_serial_number(cfg),
            "nominal_range": cfg.get("nominal_range"),
            "reflectivity": cfg.get("reflectivity"),
            "size": cfg.get("size"),
            "other_info": cfg.get("other_info", ""),
        }
        for name, cfg in (targets or {}).items()
    }


def target_heading(metadata: dict, target: str) -> str:
    """'target3 · SN 0121252684 — nominal 30 m, 80% reflectivity' (parts omitted when unknown)."""
    meta = metadata.get(target, {})
    heading = f"{target}  ·  SN {meta['serial_number']}" if meta.get("serial_number") else target
    details = target_details(metadata, target)
    return heading + (f"  —  {details}" if details else "")


def target_details(metadata: dict, target: str) -> str:
    meta = metadata.get(target, {})
    details = []
    if meta.get("nominal_range") is not None:
        details.append(f"nominal {meta['nominal_range']} m")
    if meta.get("reflectivity") is not None:
        details.append(f"{meta['reflectivity'] * 100:.0f}% reflectivity")
    return ", ".join(details)


def fit_method_label(method) -> str:
    return FIT_METHOD_LABELS.get(str(method), str(method))


def fit_method_mix(methods: pd.Series) -> str:
    """'Plane' when every trial used one method, else e.g. 'Plane 8, Ring line 2'."""
    counts = methods.astype(str).value_counts()
    if len(counts) == 1:
        return fit_method_label(counts.index[0])
    order = [FIT_METHOD_PLANE, FIT_METHOD_RING_LINE, FIT_METHOD_BEAM]
    keys = sorted(counts.index, key=lambda m: order.index(m) if m in order else len(order))
    return ", ".join(f"{fit_method_label(m)} {counts[m]}" for m in keys)


def fmt_p(p) -> str:
    if p is None or not np.isfinite(p):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def fmt_num(value, digits=3) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def fmt_cm_signed(value_m) -> str:
    text = fmt_cm(value_m)
    return text if text == "—" or value_m < 0 else "+" + text


def report_styles() -> dict:
    """Paragraph styles shared by both reports."""
    base = getSampleStyleSheet()
    s = {}
    s["title"] = ParagraphStyle("DocTitle", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=18,
                                leading=22, textColor=NAVY)
    s["body"] = ParagraphStyle("DocBody", parent=base["Normal"], fontName="Helvetica", fontSize=8.5,
                               leading=11.5, textColor=colors.HexColor("#4A5568"))
    s["section"] = ParagraphStyle("SecTitle", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11,
                                  leading=14, textColor=NAVY, spaceBefore=10, spaceAfter=4)
    s["note"] = ParagraphStyle("Note", parent=s["body"], fontName="Helvetica-Oblique", textColor=RUST)
    s["target_head"] = ParagraphStyle("TargetHead", parent=base["Normal"], fontName="Helvetica-Bold",
                                      fontSize=9.5, leading=12, textColor=TEAL, spaceBefore=10, spaceAfter=3)
    s["head_cell"] = ParagraphStyle("HeadCell", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7,
                                    leading=8.5, alignment=1, textColor=colors.white)
    s["cell"] = ParagraphStyle("Cell", parent=base["Normal"], fontName="Helvetica", fontSize=7, leading=8.5,
                               alignment=1)
    s["cell_left"] = ParagraphStyle("CellLeft", parent=s["cell"], alignment=0)
    return s


def table_style(header_color, stripe="#F8FAFC", font_size=7):
    """TableStyle commands for a data table with a coloured header row."""
    return [
        ('BACKGROUND', (0, 0), (-1, 0), header_color),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), font_size),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor(stripe)]),
        ('GRID', (0, 0), (-1, -1), 0.5, RULE),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
        ('LEFTPADDING', (0, 0), (-1, -1), 3),
        ('RIGHTPADDING', (0, 0), (-1, -1), 3),
    ]


def fit_methods_text() -> str:
    """Paragraph markup describing how the within-trial range residuals are obtained."""
    return (
        "<b>Within-trial scatter and fit methods.</b> s<sub>i</sub> is the sample standard deviation of "
        "each point's range offset from a fitted target model, measured along that point's own beam, so "
        "the geometric range variation across a tilted target face does not inflate it. "
        "<b>Plane</b>: a robust (IRLS) plane fitted to the target points; used when there are at least "
        f"{PLANE_MIN_POINTS} points spread in two directions on the face (√(λ<sub>1</sub>/λ<sub>2</sub>) ≥ "
        f"{PLANE_MIN_ASPECT}). <b>Ring line</b>: fallback for nearly collinear points; each channel is "
        "fitted separately with 1/r = A cos α + B sin α + C (≥ "
        f"{RING_MIN_POINTS} points at ≥ {RING_MIN_AZIMUTHS} azimuths per channel), so inter-channel "
        "offsets are excluded. <b>Fixed beam</b>: each repeatedly sampled beam direction (≥ "
        f"{BEAM_MIN_POINTS} hits within {BEAM_MAX_AZIMUTH_SPAN * 1000:.0f} mrad) is fitted by its own "
        "constant range. Before the model is chosen, scan lines that cross only the target's post, "
        "straddle its edge, or sit off the plane of the other lines (judged with at least four lines) are "
        "dropped, and the plane is refitted until the face points stop changing. If a fit fails, scan lines with a robust range spread of at least "
        f"{fmt_cm(CLUTTER_LINE_MIN_SIGMA)} cm are removed and the fit retried once. Trials where no method "
        "fits are excluded and listed under Fit Failures."
    )


def style_axes(ax, grid_axis="x"):
    ax.tick_params(labelsize=7, colors=INK_SECONDARY, length=0)
    ax.grid(True, axis=grid_axis, color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS_COLOR)


def lidar_styles(lidars: list) -> dict:
    """One colour and marker per lidar, fixed by its position in `lidars`."""
    return {lidar: {"color": SERIES_COLORS[i % len(SERIES_COLORS)],
                    "marker": SERIES_MARKERS[i % len(SERIES_MARKERS)]}
            for i, lidar in enumerate(lidars)}
