"""Oriented selection box for the manual box review (see gui.py).

A box is a dict: "centre" (3,), "axes" (3, 3) whose rows are the unit depth, width and height
axes (a right-handed rotation), and "half" (3,), the half sizes along them (m). The depth
axis is the target face's normal, so the box can follow a face that is not square-on to the
lidar's x, y, z axes.
"""
import numpy as np
import pyvista as pv
import vtk

from .target_processing import plane_conditioning

# Robust plane for Align Box to Face: least squares, then refits without points further than
# ALIGN_OUTLIER_K robust sigmas from the plane
ALIGN_OUTLIER_K = 3.0
ALIGN_ITERATIONS = 3

AXIS_NAMES = ("depth", "width", "height")


def frame_from_normal(normal: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Rows: depth (the normal, pointing away from the sensor), width (horizontal in the
    face) and height axes. A near-vertical normal uses the beam for the width direction."""
    depth = np.asarray(normal, dtype=float)
    depth = depth / np.linalg.norm(depth)
    if depth @ centre < 0:
        depth = -depth
    width = np.cross([0.0, 0.0, 1.0], depth)
    if np.linalg.norm(width) < 1e-3:
        width = np.cross(depth, centre)
    width = width / np.linalg.norm(width)
    height = np.cross(depth, width)
    return np.vstack([depth, width, height])


def beam_frame(centre: np.ndarray) -> np.ndarray:
    """Frame whose depth axis is the horizontal line of sight to `centre` (face upright and
    square-on to the lidar)."""
    beam = np.array([centre[0], centre[1], 0.0])
    if np.linalg.norm(beam) < 1e-6:
        beam = np.array([1.0, 0.0, 0.0])
    return frame_from_normal(beam, centre)


def plane_normal(pts: np.ndarray) -> tuple[np.ndarray | None, float]:
    """(robust normal of the plane through pts, RMS distance of the kept points from it), or
    (None, nan) when they do not define a plane (too few, nearly collinear, e.g. a single
    scan line, or edge-on to the sensor)."""
    pts = np.asarray(pts, dtype=float)
    keep = np.ones(len(pts), dtype=bool)
    normal, rms = None, float("nan")
    for _ in range(ALIGN_ITERATIONS):
        if not plane_conditioning(pts[keep])[0]:
            break
        centroid = pts[keep].mean(axis=0)
        normal = np.linalg.svd(pts[keep] - centroid, full_matrices=False)[2][-1]
        dist = np.abs((pts - centroid) @ normal)
        rms = float(np.sqrt(np.mean(dist[keep] ** 2)))
        sigma = 1.4826 * np.median(dist[keep])
        new_keep = dist <= max(ALIGN_OUTLIER_K * sigma, 1e-4)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return normal, rms


def box_around(pts: np.ndarray, axes: np.ndarray, pad: float) -> dict:
    """Box with the given axes just enclosing pts, padded by `pad` on every side."""
    local = np.asarray(pts, dtype=float) @ axes.T
    lo, hi = local.min(axis=0) - pad, local.max(axis=0) + pad
    return {"centre": axes.T @ ((lo + hi) / 2.0), "axes": axes, "half": (hi - lo) / 2.0}


def box_at(centre: np.ndarray, axes: np.ndarray, half) -> dict:
    return {"centre": np.asarray(centre, dtype=float), "axes": np.asarray(axes, dtype=float),
            "half": np.asarray(half, dtype=float)}


def inside(pts: np.ndarray, box: dict) -> np.ndarray:
    """True for points inside the box."""
    local = (np.asarray(pts, dtype=float) - box["centre"]) @ box["axes"].T
    return np.all(np.abs(local) <= box["half"], axis=1)


def corners(box: dict) -> np.ndarray:
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=float)
    return box["centre"] + (signs * box["half"]) @ box["axes"]


def aligned_to(box: dict, normal: np.ndarray, plane_point: np.ndarray) -> dict:
    """`box` turned so its depth axis is `normal`, keeping each half size on the new axis
    nearest its old one, and moved along the normal so the plane passes through its centre."""
    axes = frame_from_normal(normal, box["centre"])
    nearest = np.argmax(np.abs(axes @ box["axes"].T), axis=1)
    half = box["half"][nearest]
    if len(set(nearest)) < 3:      # two new axes nearest the same old one: keep the order
        half = box["half"].copy()
    centre = box["centre"] - ((box["centre"] - plane_point) @ axes[0]) * axes[0]
    return box_at(centre, axes, half)


def describe(box: dict) -> str:
    """Size along the box axes and the depth axis direction, for the review text."""
    d, w, h = 2.0 * box["half"]
    depth = box["axes"][0]
    yaw = np.degrees(np.arctan2(depth[1], depth[0]))
    pitch = np.degrees(np.arcsin(np.clip(depth[2], -1.0, 1.0)))
    centre = box["centre"]
    beam = centre / np.linalg.norm(centre)
    off_beam = np.degrees(np.arccos(np.clip(abs(depth @ beam), 0.0, 1.0)))
    return (f"box {d:.2f} deep x {w:.2f} wide x {h:.2f} high m; depth axis yaw {yaw:+.1f} deg, "
            f"pitch {pitch:+.1f} deg ({off_beam:.1f} deg off the line of sight)")


def to_record(box: dict) -> dict:
    """JSON-ready box: centre, axes, size, and the axis-aligned bounds of its corners."""
    c = corners(box)
    return {"box_centre_xyz": [round(float(v), 4) for v in box["centre"]],
            "box_axes_depth_width_height": [[round(float(v), 6) for v in row] for row in box["axes"]],
            "box_size_m": [round(float(v), 4) for v in 2.0 * box["half"]],
            "box_bounds_xyz": [round(float(v), 4) for pair in zip(c.min(axis=0), c.max(axis=0)) for v in pair]}


# --- VTK widget -----------------------------------------------------------------------------
# vtkBoxWidget2 with a vtkBoxRepresentation: its handles are sized in screen pixels, so they
# keep their size whatever the box's size or the zoom (vtkBoxWidget, which pyvista's
# add_box_widget uses, sizes them from the box placement until the first drag and from the
# view after it, so they jump in size). The box is placed as a unit cube about the origin
# and set with a transform, so it can be rotated.

def _matrix(box: dict) -> vtk.vtkMatrix4x4:
    m = np.eye(4)
    m[:3, :3] = box["axes"].T * (2.0 * box["half"])
    m[:3, 3] = box["centre"]
    out = vtk.vtkMatrix4x4()
    for i in range(4):
        for j in range(4):
            out.SetElement(i, j, float(m[i, j]))
    return out


def make_widget(plotter, box: dict, callback, colors: dict, handle_pixels: float):
    """Box widget on `plotter` showing `box`; callback(box) runs when a drag ends. Added to
    plotter.box_widgets, so plotter.clear_box_widgets() removes it."""
    rep = vtk.vtkBoxRepresentation()
    rep.SetPlaceFactor(1.0)
    rep.PlaceWidget([-0.5, 0.5, -0.5, 0.5, -0.5, 0.5])
    rep.SetHandleSize(handle_pixels)
    rep.GetOutlineProperty().SetColor(*pv.Color(colors["outline"]).float_rgb)
    rep.GetOutlineProperty().SetLineWidth(2.0)
    rep.GetSelectedOutlineProperty().SetColor(*pv.Color(colors["selected"]).float_rgb)
    rep.GetHandleProperty().SetColor(*pv.Color(colors["handle"]).float_rgb)
    rep.GetSelectedHandleProperty().SetColor(*pv.Color(colors["selected"]).float_rgb)
    widget = vtk.vtkBoxWidget2()
    widget.SetInteractor(plotter.iren.interactor)
    widget.SetCurrentRenderer(plotter.renderer)
    widget.SetRepresentation(rep)
    widget.SetRotationEnabled(True)
    widget.SetTranslationEnabled(True)
    widget.SetScalingEnabled(True)
    set_widget_box(widget, box)
    widget.On()
    widget.AddObserver(vtk.vtkCommand.EndInteractionEvent, lambda w, _e: callback(widget_box(w)))
    widgets = getattr(plotter, "widgets", None)     # pyvista >= 0.48 moved the list
    (widgets.box_widgets if widgets is not None else plotter.box_widgets).append(widget)
    return widget


def set_widget_box(widget, box: dict):
    transform = vtk.vtkTransform()
    transform.SetMatrix(_matrix(box))
    widget.GetRepresentation().SetTransform(transform)


def widget_box(widget) -> dict:
    """The box the widget shows now."""
    transform = vtk.vtkTransform()
    widget.GetRepresentation().GetTransform(transform)
    m = np.array([[transform.GetMatrix().GetElement(i, j) for j in range(4)] for i in range(4)])
    columns = m[:3, :3]
    size = np.linalg.norm(columns, axis=0)
    # Re-orthonormalise (drag rounding) keeping the rotation proper
    u, _, vt = np.linalg.svd(columns / size)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return box_at(m[:3, 3], rotation.T, size / 2.0)
