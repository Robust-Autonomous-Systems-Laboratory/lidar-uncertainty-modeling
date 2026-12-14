"""Locate each target's face from its listed position, without a search box.

The experiment config gives each target's approximate centre, size and nominal range. The
lidar's pose (yaw, pitch) can differ from trial to trial by a few degrees, which moves a
target at 100 m several metres from its listed position, so a fixed search box either misses
the face or catches ground beside it. Instead, every bag is searched in two passes:

1. Pose pass. Each target is searched for in a wide window around its listed direction
   (POSE_* tolerances). The faces found for targets with no other target near them in that
   window (unambiguous) give the trial pose: their lateral and vertical offsets from the
   listed positions are fitted as a constant plus range times the yaw / pitch angle.
2. Final pass. Every target is searched for again in a narrow window around its listed
   position corrected by that pose (FINAL_* tolerances), so neighbouring targets a few
   degrees apart are not confused. Each target keeps its best few candidates, and faces are
   assigned so no two targets take the same one (side-by-side targets).

Within a search window the face is found from its shape on each scan line: a face facing
the sensor crosses a scan line as a short run of points about the target's width at a common
range. Ground and walls cross it as runs much wider than any target and are discarded. Runs
that line up vertically at the same range are grouped (a target with its post and stand), the
face is taken as the top of the group, and the candidate closest to the predicted position,
in range and with the expected width, wins. Its points plus a small margin go on to the plane
fit (target_processing.fit_plane_irls), which trims the edges and drops post lines.
"""
from dataclasses import dataclass, field

import numpy as np
import pyvista as pv
from scipy.ndimage import median_filter

from .target_processing import (adjacent_targets, channel_field, elevation_scan_lines, reflectivity_field,
                                SPLIT_MIN_CONTRAST)

# --- Search windows ----------------------------------------------------------------------
# Pose pass: wide enough for the largest pose change seen between trials (about 2.4 deg yaw
# and 1.7 deg pitch on the VLP-32C) plus the error of the listed target positions.
POSE_RANGE_TOL = 0.75        # m, about the listed range
POSE_LATERAL_DEG = 3.5
POSE_VERTICAL_DEG = 3.0
POSE_MIN_HALF_WINDOW = 1.5   # m; lateral and vertical half window at short range
# A larger turn (a lidar remounted about 5.6 deg off in one Ruby trial) is followed out from the
# near targets, whose windows are widest in angle: when the estimated pose moves a target by
# more than this fraction of its pose window, the pose pass is repeated about that pose
POSE_RECENTRE_FRACTION = 0.5
POSE_MAX_PASSES = 3
# Final pass, about the pose-corrected position. Vertical stays generous: the listed target
# heights are approximate, so the pitch offset carries some per-target error.
FINAL_RANGE_TOL = 0.6        # m
FINAL_LATERAL_DEG = 1.0
FINAL_VERTICAL_DEG = 1.5
FINAL_MIN_HALF_WINDOW = 1.0  # m, plus half the target size
# Once the pose is fitted to at least POSE_MIN_REFS faces, every face lies within about
# POSE_OUTLIER_M of its prediction, so the final vertical half window shrinks to half the
# target height plus this margin. The foot of a target's stand (about 1.4 m below the face)
# then stays out of the window when the face itself is not visible.
FINAL_POSED_VERTICAL_MARGIN = 0.75  # m
POSE_MIN_REFS = 3

# Points kept per bag: a shell of this many metres beyond the widest range tolerance around
# every target's listed range. Also bounds the context view.
SHELL_MARGIN = 2.0

# --- Face detection ----------------------------------------------------------------------
# A lateral gap splits a scan-line run when wider than the largest of these. The range term
# keeps a far target with missing columns in one run (VLP-32C columns are 0.2 deg apart,
# 0.26 m at 75 m; Ouster 2048 columns 0.31 m at 100 m).
RUN_GAP_MIN = 0.15           # m
RUN_GAP_FRACTION = 0.3       # of the target width
RUN_GAP_PER_M = 0.004        # m per metre of range
RUN_MIN_POINTS = 3
# A run is also split where its range steps: a face in front of a fence or vegetation on the
# same scan line. The step is taken on a running median (RUN_DEPTH_MEDIAN_WINDOW points), so
# single noisy returns do not split a run, and must exceed RUN_DEPTH_STEP_K times the run's
# point-to-point range noise and RUN_DEPTH_STEP_MIN: a low-noise sensor splits at 0.1 m, a
# noisy one at 100 m only at much larger steps.
RUN_DEPTH_MEDIAN_WINDOW = 5
RUN_DEPTH_STEP_K = 5.0
RUN_DEPTH_STEP_MIN = 0.1     # m
RUN_SORT_QUANTUM = 0.005     # m
# Some lidars fire at fixed azimuths in every frame (Ruby, Ouster), so a run's points stack in
# columns and its measured width falls short of the surface by up to one column pitch (a
# 0.5 m face at 75 m spans 2 Ruby columns, 0.26 m apart). A run is columnar when its points
# fall in clusters separated by gaps over COLUMN_GAP_MIN and each cluster spans under
# COLUMN_MAX_SPREAD of the pitch; it is then widened by half a pitch at each end when judging
# face rows (the width limits apply to the measured extent, which they were set on). Lidars
# whose firing azimuth drifts between frames (VLP-32C) fill the gaps and are left as measured.
COLUMN_GAP_MIN = 0.02        # m
COLUMN_MAX_SPREAD = 0.25
# On a columnar run, end columns holding fewer than this fraction of the run's median points
# per column are trimmed: a few stray or weak returns are not a face. Without this, a dim
# neighbour that returns a handful of points beside a bright face (a 10% target at 100 m next
# to an 80% one) widens the bright face's run into a "merged pair", and the dim target's
# window is then cut from the bright face. Edge columns partly on a face keep a third or more
# of the points of a full column.
SPARSE_COLUMN_FRACTION = 0.1
# Robust range sigma (1.4826 MAD) above which a run is not one surface (vegetation, a run
# straddling a face and something behind it). Loose enough for a noisy sensor at 100 m.
RUN_MAX_DEPTH_SIGMA = 0.15   # m
MAX_WIDTH_FACTOR = 1.35      # scan-line runs wider than this times the expected width are not a face
# Sparse ground (grass) or a wall breaks a scan line into target-sized pieces at missing
# columns (Ruby: 0.2 deg columns, often missing on grass at 60 m). Runs on one line at a common
# range (CLUSTER_DEPTH_TOL), separated by a real gap (at least the run-splitting gap: pieces
# closer than that are fragments of one noisy run, split on range) up to the larger of these,
# are chained, and every run of
# a chain wider than the width limit is discarded: a target face is isolated on its scan line
# at its range (the line goes on to the background beside it), ground is not.
STRIP_GAP_MIN = 1.0          # m
STRIP_GAP_FACTOR = 3.0       # times the run-splitting gap
# A grouped face may be wider than any one of its runs: rows are offset laterally by edge
# returns and a slightly rolled sensor
CLUSTER_MAX_WIDTH_FACTOR = 1.8
# A target looks wider than it is by about the beam footprint (bright targets most): both
# width limits are widened by this many metres per metre of range (4 mrad)
BEAM_FOOTPRINT_PER_M = 0.004
CLUSTER_DEPTH_TOL = 0.3      # m; runs within this range of each other can join one face
CLUSTER_V_GAP = 0.7          # m; ...if their scan lines are this close vertically
CLUSTER_U_OVERLAP_TOL = 0.1  # m; ...and they overlap laterally (with this tolerance)
FACE_ROW_FRACTION = 0.6      # runs at least this fraction of the face width are face rows (not post)
# A target stands on a post, often with a wide base or ground line below joined to it through
# the post. The face is the top of the group: its highest wide run and the wide runs within
# the target height (plus this tolerance) below it.
FACE_TOP_TOL = 0.15          # m
# A separate candidate this far above another at the same range and lateral position is the
# face, and the lower one its stand's base or the ground (see _drop_covered)
COVER_MIN_RISE = 0.3         # m
COVER_MAX_RISE = 3.0         # m
MAX_CANDIDATE_RUNS = 3000
MAX_OPTIONS = 5              # candidates kept per target for the face assignment
# Only faces at least this fraction of the expected width set the trial pose, and faces
# further than POSE_OUTLIER_M from the fitted pose are dropped from it as wrong candidates
CONFIDENT_WIDTH_FRACTION = 0.6
POSE_OUTLIER_M = 0.4
MIN_FACE_POINTS = 10
# Two targets' candidates are the same face when their centres are closer than this fraction
# of the smaller target width
SAME_FACE_FRACTION = 0.5
# A run split into two adjacent targets' windows must show their listed reflectivity contrast:
# when the listed reflectivities differ by at least SPLIT_MIN_CONTRAST but the median return
# strengths of the two windows do not, the run is one face (e.g. a bright target's run widened by
# blooming and beam footprint, with the dim neighbour unseen) and is not split. Each window needs
# this many points of its own for the comparison; with fewer, the neighbour is not on the run.
PAIR_CONTRAST_MIN_POINTS = 10

# --- Crop handed to the plane fit, and the context view ------------------------------------
CROP_MARGIN = 0.15           # m; added around the face laterally and vertically
CROP_DEPTH = 0.35            # m; range half window about the face
CONTEXT_HALF_SIZE = 1.5      # m; context view is the 3 m cube centred on the face

def _listed_centre(cfg: dict) -> np.ndarray:
    return np.array([cfg["x_target"], cfg["y_target"], cfg["z_target"]], dtype=float)


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _pair_contrast_ok(cfg, cfg_n, mine, theirs, run_u, run_strength) -> bool:
    """False when two targets listed with clearly different reflectivities (ratio at least
    SPLIT_MIN_CONTRAST) show no such return-strength contrast between their windows (lo, hi)
    on a run, or one window has under PAIR_CONTRAST_MIN_POINTS points of its own. True when
    it cannot be judged: no return-strength field, a reflectivity not listed, or similar ones."""
    refl, refl_n = cfg.get("reflectivity"), cfg_n.get("reflectivity")
    if run_strength is None or run_u is None or not refl or not refl_n:
        return True
    if max(refl, refl_n) < SPLIT_MIN_CONTRAST * min(refl, refl_n):
        return True
    in_mine = (run_u >= mine[0]) & (run_u <= mine[1])
    in_theirs = (run_u >= theirs[0]) & (run_u <= theirs[1])
    a, b = run_strength[in_mine & ~in_theirs], run_strength[in_theirs & ~in_mine]
    a, b = a[a > 0], b[b > 0]
    if min(len(a), len(b)) < PAIR_CONTRAST_MIN_POINTS:
        return False
    bright, dim = (np.median(a), np.median(b)) if refl > refl_n else (np.median(b), np.median(a))
    return bool(bright >= SPLIT_MIN_CONTRAST * dim)


def _robust_sigma(values: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


@dataclass
class TargetLocation:
    """Where a target's face was found in one bag. Indices refer to the bag's merged cloud."""
    name: str
    found: bool
    message: str = ""
    crop_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    # Points in the 3 m cube about the face (or, when not found, about the predicted position)
    context_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    face_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    centre: np.ndarray | None = None      # face centre (x, y, z), m
    range_m: float = float("nan")
    width_m: float = float("nan")
    n_rows: int = 0
    offset_m: np.ndarray | None = None    # face centre minus listed centre (x, y, z)
    search: str = ""                      # "final" or "pose" (pass that found the face)
    confident: bool = False               # face rows at least CONFIDENT_WIDTH_FRACTION wide
    cost: float = float("inf")
    size_w: float = float("nan")          # listed target width, m
    face_mid: np.ndarray | None = None    # centre of the face points' bounding box

    def summary(self) -> str:
        if not self.found:
            return self.message
        dx, dy, dz = self.offset_m
        return (f"face at {self.range_m:.2f} m, {self.n_rows} scan line(s), {self.width_m:.2f} m wide; "
                f"offset from listed position dx {dx:+.2f} dy {dy:+.2f} dz {dz:+.2f} m")


@dataclass
class _Candidate:
    idx: np.ndarray          # subset indices of the face rows
    u_min: float             # lateral extent of the face rows (m, left +)
    u_max: float
    v_min: float             # vertical extent of the face rows (m)
    v_max: float
    range_m: float
    width: float             # median face-row width
    u_face: float
    v_face: float
    n_rows: int
    cost: float = 0.0


def _drop_covered(cands: list) -> list:
    """Drop candidates with another candidate above them at the same range and lateral
    position: the base of a target's stand or the ground at its foot, separated from the
    face above it by a scan line with no return on the post."""
    keep = []
    for cd in cands:
        covered = any(
            o is not cd
            and COVER_MIN_RISE <= o.v_face - cd.v_face <= COVER_MAX_RISE
            and abs(o.range_m - cd.range_m) <= CLUSTER_DEPTH_TOL
            and o.u_min <= cd.u_max + CLUSTER_U_OVERLAP_TOL and o.u_max >= cd.u_min - CLUSTER_U_OVERLAP_TOL
            for o in cands)
        if not covered:
            keep.append(cd)
    return keep or cands


def _depth_segments(ranges: np.ndarray) -> list:
    """(start, end) slices of a lateral run (points in lateral order) between range steps."""
    n = len(ranges)
    if n < RUN_DEPTH_MEDIAN_WINDOW:
        return [(0, n)]
    smooth = median_filter(ranges, size=RUN_DEPTH_MEDIAN_WINDOW, mode="nearest")
    noise = 1.4826 * np.median(np.abs(np.diff(ranges))) / np.sqrt(2.0)
    step = max(RUN_DEPTH_STEP_MIN, RUN_DEPTH_STEP_K * noise)
    cuts = np.where(np.abs(np.diff(smooth)) > step)[0] + 1
    bounds = np.concatenate([[0], cuts, [n]])
    return list(zip(bounds[:-1], bounds[1:]))


def _column_pitch(u_sorted: np.ndarray) -> float:
    """Column pitch (m) of a run whose points stack at fixed azimuths, else 0 (see
    COLUMN_GAP_MIN). u_sorted: the run's lateral positions in increasing order."""
    gaps = np.diff(u_sorted)
    cut = np.where(gaps > COLUMN_GAP_MIN)[0]
    if len(cut) == 0:
        return 0.0
    pitch = float(np.median(gaps[cut]))
    bounds = np.concatenate([[0], cut + 1, [len(u_sorted)]])
    spreads = [u_sorted[b - 1] - u_sorted[a] for a, b in zip(bounds[:-1], bounds[1:])]
    return pitch if np.median(spreads) < COLUMN_MAX_SPREAD * pitch else 0.0


def _trim_sparse_end_columns(idx: np.ndarray, u: np.ndarray) -> np.ndarray:
    """idx (points of one columnar run) without end columns holding under
    SPARSE_COLUMN_FRACTION of the run's median points per column."""
    order = np.argsort(u[idx], kind="stable")
    us = u[idx][order]
    bounds = np.concatenate([[0], np.where(np.diff(us) > COLUMN_GAP_MIN)[0] + 1, [len(us)]])
    counts = np.diff(bounds)
    if len(counts) < 2:
        return idx
    floor = SPARSE_COLUMN_FRACTION * np.median(counts)
    first, last = 0, len(counts) - 1
    while first < last and counts[first] < floor:
        first += 1
    while last > first and counts[last] < floor:
        last -= 1
    return idx[order[bounds[first]:bounds[last + 1]]]


def _same_face(a: "TargetLocation", b: "TargetLocation") -> bool:
    """Two targets' candidates are the same face when the centres of their bounding boxes are
    closer than SAME_FACE_FRACTION of the smaller target width. Bounding boxes, not point
    means: adjacent faces may share a densely sampled edge column."""
    return bool(np.linalg.norm(a.face_mid - b.face_mid) < SAME_FACE_FRACTION * min(a.size_w, b.size_w))


class BagTargetLocator:
    """Finds every target of an experiment in one bag's merged cloud (see module docstring)."""

    def __init__(self, cloud: pv.PolyData, targets: dict):
        self.cloud = cloud
        self.targets = targets
        # Trial pose: a target at range r is offset from its listed position by
        # lat0 + r*tan(yaw) to the left and vert0 + r*tan(pitch) upwards (see _estimate_pose)
        self.yaw = self.pitch = 0.0      # rad
        self.lat0 = self.vert0 = 0.0     # m
        self.pose_refs: list = []
        self.pose_note = ""
        self.locations: dict = {}

        pts = np.asarray(cloud.points, dtype=np.float32)
        rng = np.linalg.norm(pts, axis=1)
        keep = np.zeros(len(pts), dtype=bool)
        shell = max(POSE_RANGE_TOL, FINAL_RANGE_TOL) + SHELL_MARGIN
        for cfg in targets.values():
            keep |= np.abs(rng - np.linalg.norm(_listed_centre(cfg))) <= shell
        self.sub_idx = np.where(keep)[0]
        self.pts = pts[keep].astype(float)
        self.rng = rng[keep].astype(float)
        self.az = np.arctan2(self.pts[:, 1], self.pts[:, 0])
        self.el = np.arctan2(self.pts[:, 2], np.hypot(self.pts[:, 0], self.pts[:, 1]))
        ch = channel_field(cloud.point_data.keys())
        self.lines = (np.asarray(cloud.point_data[ch])[keep] if ch
                      else elevation_scan_lines(self.pts))
        strength = reflectivity_field(cloud.point_data.keys())
        self.strength = np.asarray(cloud.point_data[strength], dtype=float)[keep] if strength else None

    # --- public -----------------------------------------------------------------------------
    def locate_all(self) -> dict:
        """{target name: TargetLocation} for every target; sets the trial pose."""
        centre = {name: (0.0, 0.0) for name in self.targets}
        for _ in range(POSE_MAX_PASSES):
            pose_pass = {}
            for name in self.targets:
                options, _ = self._search(name, centre[name], POSE_RANGE_TOL, POSE_LATERAL_DEG,
                                          POSE_VERTICAL_DEG, POSE_MIN_HALF_WINDOW)
                pose_pass[name] = options[0] if options else None
            self._estimate_pose(pose_pass)
            moved = False
            for name, cfg in self.targets.items():
                r = float(np.linalg.norm(_listed_centre(cfg)))
                lat_win = max(POSE_MIN_HALF_WINDOW, r * np.tan(np.radians(POSE_LATERAL_DEG)))
                vert_win = max(POSE_MIN_HALF_WINDOW, r * np.tan(np.radians(POSE_VERTICAL_DEG)))
                new = self.predicted_offset(name)
                if (abs(new[0] - centre[name][0]) > POSE_RECENTRE_FRACTION * lat_win
                        or abs(new[1] - centre[name][1]) > POSE_RECENTRE_FRACTION * vert_win):
                    moved = True
                centre[name] = new
            if not moved:
                break

        # Final pass: ranked options per target; a pose-pass face of a pose reference target
        # is a last resort for it
        options, failures = {}, {}
        for name, cfg in self.targets.items():
            w, h = cfg["size"]
            posed = len(self.pose_refs) >= POSE_MIN_REFS
            opts, failures[name] = self._search(
                name, self.predicted_offset(name), FINAL_RANGE_TOL, FINAL_LATERAL_DEG,
                FINAL_VERTICAL_DEG, FINAL_MIN_HALF_WINDOW, (w / 2.0, h / 2.0),
                vert_half=h / 2.0 + FINAL_POSED_VERTICAL_MARGIN if posed else None)
            for opt in opts:
                opt.search = "final"
            if name in self.pose_refs and pose_pass[name] is not None:
                fallback = pose_pass[name]
                fallback.search, fallback.cost = "pose", float("inf")
                opts.append(fallback)
            options[name] = opts
        self.locations = self._assign(options, failures)
        for name, loc in self.locations.items():
            loc.context_idx = self.context_indices(loc.centre if loc.found else self.predicted_centre(name))
        return self.locations

    def predicted_offset(self, name) -> tuple[float, float]:
        """(lateral, vertical) offset in m of the target from its listed position."""
        r = float(np.linalg.norm(_listed_centre(self.targets[name])))
        return self.lat0 + r * np.tan(self.yaw), self.vert0 + r * np.tan(self.pitch)

    def predicted_centre(self, name) -> np.ndarray:
        """Listed centre of target `name` moved by the trial pose (x, y, z), m."""
        c = _listed_centre(self.targets[name])
        r = float(np.linalg.norm(c))
        d_lat, d_vert = self.predicted_offset(name)
        az = np.arctan2(c[1], c[0]) + d_lat / r
        el = np.arctan2(c[2], np.hypot(c[0], c[1])) + d_vert / r
        return r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])

    def context_indices(self, centre: np.ndarray) -> np.ndarray:
        """Indices (bag cloud) of the points in the CONTEXT_HALF_SIZE cube about centre."""
        inside = np.all(np.abs(self.pts - centre) <= CONTEXT_HALF_SIZE, axis=1)
        return self.sub_idx[np.where(inside)[0]]

    def pose_text(self) -> str:
        if not self.pose_refs:
            return "pose: listed positions used as is" + self.pose_note
        return (f"pose: yaw {np.degrees(self.yaw):+.2f}°, pitch {np.degrees(self.pitch):+.2f}° "
                f"(offsets {self.lat0:+.2f} m lateral, {self.vert0:+.2f} m vertical) "
                f"from {len(self.pose_refs)} target(s){self.pose_note}")

    # --- face assignment --------------------------------------------------------------------
    def _assign(self, options: dict, failures: dict) -> dict:
        """Give each target its best option whose face no other target has taken; options
        are assigned in order of cost across all targets, so the closer fit wins a face."""
        ranked = sorted(((opt.cost, i, name, opt) for name, opts in options.items()
                         for i, opt in enumerate(opts)), key=lambda t: (t[0], t[1]))
        out, claimed_by = {}, {}
        for _, _, name, opt in ranked:
            if name in out:
                continue
            taken = next((other for other, loc in out.items() if _same_face(opt, loc)), None)
            if taken is not None:
                claimed_by.setdefault(name, taken)
                continue
            out[name] = opt
        for name in self.targets:
            if name not in out:
                msg = failures[name] or (f"no target face: the only face found is assigned to "
                                         f"{claimed_by.get(name, 'another target')}, closer to its "
                                         f"predicted position")
                out[name] = TargetLocation(name, False, msg)
        return {name: out[name] for name in self.targets}

    # --- pose -------------------------------------------------------------------------------
    def _unambiguous(self, name) -> bool:
        """No other target within twice the pose-pass window (range and direction)."""
        c = _listed_centre(self.targets[name])
        r, az, el = np.linalg.norm(c), np.arctan2(c[1], c[0]), np.arctan2(c[2], np.hypot(c[0], c[1]))
        for other, cfg in self.targets.items():
            if other == name:
                continue
            o = _listed_centre(cfg)
            if (abs(np.linalg.norm(o) - r) <= 2 * POSE_RANGE_TOL
                    and abs(np.degrees(_wrap(np.arctan2(o[1], o[0]) - az))) <= 2 * POSE_LATERAL_DEG
                    and abs(np.degrees(np.arctan2(o[2], np.hypot(o[0], o[1])) - el)) <= 2 * POSE_VERTICAL_DEG):
                return False
        return True

    def _estimate_pose(self, pose_pass: dict):
        """Fit the trial pose to the faces found for unambiguous targets in the pose pass.

        Each such face gives its lateral and vertical offset (m, at its listed range r) from
        the listed position. Offsets are fitted as a + r*tan(angle): the angle is the sensor's
        yaw or pitch relative to the frame the positions were listed in, and a absorbs a
        sensor shift and the error of the listed positions. The fit starts from the largest
        set of faces that agree on one angle (a wrong candidate, such as ground, then cannot
        pull it); faces more than POSE_OUTLIER_M from the fit are dropped and the fit
        repeated. With faces at fewer than two distinct ranges, only a constant angle is fitted.
        """
        self.yaw = self.pitch = self.lat0 = self.vert0 = 0.0
        self.pose_refs, self.pose_note = [], ""
        rows = []
        for name, loc in pose_pass.items():
            if loc is None or not (loc.confident and self._unambiguous(name)):
                continue
            c = _listed_centre(self.targets[name])
            r = float(np.linalg.norm(c))
            f = loc.centre
            d_lat = r * _wrap(np.arctan2(f[1], f[0]) - np.arctan2(c[1], c[0]))
            d_vert = r * (np.arctan2(f[2], np.hypot(f[0], f[1])) - np.arctan2(c[2], np.hypot(c[0], c[1])))
            rows.append((name, r, d_lat, d_vert))
        if not rows:
            self.pose_note = " (no unambiguous target found)"
            return

        names = np.array([row[0] for row in rows])
        r = np.array([row[1] for row in rows])
        offsets = np.array([[row[2], row[3]] for row in rows])
        # Consensus seed: the angle (lateral, vertical) given by one face that the most other
        # faces agree with, allowing for the constant term (up to POSE_OUTLIER_M each way)
        angles = offsets / r[:, None]
        best = None
        for a in angles:
            resid = np.abs(offsets - np.outer(r, a))
            agree = np.all(resid <= 2 * POSE_OUTLIER_M, axis=1)
            score = (agree.sum(), -resid[agree].sum())
            if best is None or score > best[0]:
                best = (score, agree)
        keep = best[1]
        for _ in range(2):
            intercept, slope = self._fit_offsets(r[keep], offsets[keep])
            resid = offsets - (intercept + np.outer(r, slope))
            new_keep = np.all(np.abs(resid) <= POSE_OUTLIER_M, axis=1)
            if new_keep.sum() < max(1, keep.sum() // 2) or np.array_equal(new_keep, keep):
                break
            keep = new_keep
        (self.lat0, self.vert0), (tan_yaw, tan_pitch) = self._fit_offsets(r[keep], offsets[keep])
        self.yaw, self.pitch = float(np.arctan(tan_yaw)), float(np.arctan(tan_pitch))
        self.pose_refs = list(names[keep])
        if (~keep).any():
            self.pose_note = f" ({(~keep).sum()} inconsistent target(s) ignored: {', '.join(names[~keep])})"

    @staticmethod
    def _fit_offsets(r: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(intercepts, slopes) of offsets (n x 2) against range r; zero intercepts when the
        ranges cannot separate them."""
        if len(np.unique(np.round(r, 1))) >= 2 and len(r) >= 3:
            design = np.column_stack([np.ones_like(r), r])
            coef, *_ = np.linalg.lstsq(design, offsets, rcond=None)
            return coef[0], coef[1]
        return np.zeros(2), np.median(offsets / r[:, None], axis=0)

    # --- search -----------------------------------------------------------------------------
    def _search(self, name, offset, range_tol, lateral_deg, vertical_deg, min_half,
                extra=(0.0, 0.0), vert_half=None) -> tuple[list, str]:
        """Candidate faces of target `name` about its listed position plus offset (lateral,
        vertical; m) within the given half windows (vert_half, m, replaces the vertical one).

        :return: (up to MAX_OPTIONS TargetLocations, best first; reason when there are none)
        """
        cfg = self.targets[name]
        w, h = cfg["size"]
        c = _listed_centre(cfg)
        r0 = float(np.linalg.norm(c))
        az0 = np.arctan2(c[1], c[0])
        el0 = np.arctan2(c[2], np.hypot(c[0], c[1]))
        lat_tol = max(min_half + extra[0], r0 * np.tan(np.radians(lateral_deg)))
        vert_tol = (vert_half if vert_half is not None
                    else max(min_half + extra[1], r0 * np.tan(np.radians(vertical_deg))))
        corrected = bool(offset[0] or offset[1])
        where = (f"±{lat_tol:.1f} m lateral, ±{vert_tol:.1f} m vertical, ±{range_tol:.2f} m range "
                 f"of the {'pose-corrected' if corrected else 'listed'} position")

        # u, v: lateral (left +) and vertical offsets (m, at range r0) from the prediction
        sel_idx = np.where(np.abs(self.rng - r0) <= range_tol)[0]
        u = r0 * _wrap(self.az[sel_idx] - az0) - offset[0]
        v = r0 * (self.el[sel_idx] - el0) - offset[1]
        n_window = int(((np.abs(u) <= lat_tol) & (np.abs(v) <= vert_tol)).sum())
        if n_window < MIN_FACE_POINTS:
            return [], f"no target face: only {n_window} points within {where}"

        # Expected width: this target's, or the merged width of an adjacent pair on one run
        neighbours = adjacent_targets(self.targets, name)
        pair_w = w
        for other in neighbours:
            o = self.targets[other]
            lateral = r0 * abs(_wrap(np.arctan2(o["y_target"], o["x_target"]) - az0))
            pair_w = max(pair_w, lateral + (w + o["size"][0]) / 2.0)
        footprint = BEAM_FOOTPRINT_PER_M * r0
        max_w = MAX_WIDTH_FACTOR * pair_w + footprint
        cluster_max_w = max(CLUSTER_MAX_WIDTH_FACTOR * w + footprint, max_w)

        # Scan lines are followed beyond the window laterally, so ground or a wall is
        # recognised as such however the window edge cuts it (see STRIP_GAP_MIN)
        strip_margin = max_w + max(STRIP_GAP_MIN, STRIP_GAP_FACTOR * self._run_gap(w, r0))
        inside = (np.abs(u) <= lat_tol + strip_margin) & (np.abs(v) <= vert_tol)
        sel_idx, u, v = sel_idx[inside], u[inside], v[inside]
        cands = self._candidates(sel_idx, u, v, w, h, r0, max_w, cluster_max_w, lat_tol)
        if not cands:
            return [], (f"no target face: no scan-line run up to {max_w:.2f} m wide at a common "
                        f"range within {where}")
        cands = _drop_covered(cands)
        s_lat, s_vert, s_rng = lat_tol / 2.0, vert_tol / 2.0, range_tol / 2.0
        for cd in cands:
            w_exp = pair_w if (cd.width > 1.5 * w and pair_w > w) else w
            narrow = max(0.0, w_exp - cd.width) / (0.3 * w_exp)
            cd.cost = ((cd.u_face / s_lat) ** 2 + (cd.v_face / s_vert) ** 2
                       + ((cd.range_m - r0) / s_rng) ** 2 + min(narrow ** 2, 9.0))
        cands.sort(key=lambda cd: cd.cost)
        return [self._location(name, cd, sel_idx, u, v, neighbours, pair_w)
                for cd in cands[:MAX_OPTIONS]], ""

    def _location(self, name, cd: _Candidate, sel_idx, u, v, neighbours, pair_w) -> TargetLocation:
        """TargetLocation for candidate cd: the crop handed to the plane fit and the context."""
        cfg = self.targets[name]
        w = cfg["size"][0]
        # Adjacent targets merged on one run: keep the target-wide window of the run nearest
        # the predicted centre (u = 0; the pose-corrected position is far more precise than
        # the pair's width). If that window and the neighbour's (placed the same way) overlap,
        # the run does not hold both faces whole: it is kept as one face, so the assignment
        # gives it to one target only. The reflectivity split then removes any neighbour left
        # in the crop.
        u_lo, u_hi = cd.u_min, cd.u_max
        face_idx = cd.idx
        if neighbours and u_hi - u_lo > 1.5 * w:
            on_run = np.isin(sel_idx, cd.idx)
            window = self._pair_window(name, neighbours, u_lo, u_hi, u[on_run],
                                       None if self.strength is None else self.strength[sel_idx[on_run]])
            if window is not None:
                u_lo, u_hi = window
                on_end = np.isin(sel_idx, cd.idx) & (u >= u_lo) & (u <= u_hi)
                face_idx = sel_idx[on_end] if on_end.any() else cd.idx

        crop = ((u >= u_lo - CROP_MARGIN) & (u <= u_hi + CROP_MARGIN)
                & (v >= cd.v_min - CROP_MARGIN) & (v <= cd.v_max + CROP_MARGIN)
                & (np.abs(self.rng[sel_idx] - cd.range_m) <= CROP_DEPTH))
        face_pts = self.pts[face_idx]
        centre = face_pts.mean(axis=0)
        w_exp = pair_w if (cd.width > 1.5 * w and pair_w > w) else w
        return TargetLocation(
            name, True, crop_idx=self.sub_idx[sel_idx[crop]],
            face_idx=self.sub_idx[face_idx], centre=centre, range_m=cd.range_m, width_m=cd.width,
            n_rows=cd.n_rows, offset_m=centre - _listed_centre(cfg),
            confident=cd.width >= CONFIDENT_WIDTH_FRACTION * w_exp, cost=cd.cost, size_w=w,
            face_mid=(face_pts.min(axis=0) + face_pts.max(axis=0)) / 2.0)

    def _pair_window(self, name, neighbours, u_lo, u_hi, run_u=None,
                     run_strength=None) -> tuple[float, float] | None:
        """(lo, hi) lateral window of target `name` on a run [u_lo, u_hi] holding it and an
        adjacent target side by side: target-wide, centred as near its predicted centre (u = 0)
        as the run allows. None when the nearest neighbour's window, placed the same way about
        its own predicted position, overlaps it by over SAME_FACE_FRACTION of the smaller width:
        the run is too narrow to hold both faces (e.g. a bright face plus a few returns from a
        dim neighbour). Also None when the two windows' return strengths lack the targets'
        listed reflectivity contrast (see _pair_contrast_ok): one face spans the run.

        :param run_u, run_strength: lateral offset and return strength of the run's points"""
        cfg = self.targets[name]
        w = cfg["size"][0]
        c = _listed_centre(cfg)
        r0 = float(np.linalg.norm(c))
        az0 = np.arctan2(c[1], c[0])

        def window(centre, width):
            centre = float(np.clip(centre, u_lo + width / 2.0, u_hi - width / 2.0))
            return centre - width / 2.0, centre + width / 2.0

        # Neighbour's predicted lateral position relative to this target (the pose moves both alike)
        lateral = {}
        for other in neighbours:
            o = _listed_centre(self.targets[other])
            lateral[other] = r0 * _wrap(np.arctan2(o[1], o[0]) - az0)
        nearest = min(lateral, key=lambda k: abs(lateral[k]))
        w_n = self.targets[nearest]["size"][0]
        mine, theirs = window(0.0, w), window(lateral[nearest], w_n)
        overlap = min(mine[1], theirs[1]) - max(mine[0], theirs[0])
        if overlap > SAME_FACE_FRACTION * min(w, w_n):
            return None
        if not _pair_contrast_ok(cfg, self.targets[nearest], mine, theirs, run_u, run_strength):
            return None
        return mine

    @staticmethod
    def _strip_segments(segs: list, run_gap: float, strip_gap: float, max_w: float) -> np.ndarray:
        """Flags segments that belong to a strip: pieces of one scan line at a common range
        (CLUSTER_DEPTH_TOL), chained across gaps from run_gap to strip_gap, spanning more
        than max_w (see STRIP_GAP_MIN)."""
        flags = np.zeros(len(segs), dtype=bool)
        by_line = {}
        for k, sg in enumerate(segs):
            by_line.setdefault(sg[0], []).append(k)
        for ks in by_line.values():
            if len(ks) < 2:
                flags[ks] = (segs[ks[0]][2] - segs[ks[0]][1]) > max_w
                continue
            ks = sorted(ks, key=lambda k: segs[k][1])
            parent = {k: k for k in ks}

            def find(k):
                while parent[k] != k:
                    parent[k] = parent[parent[k]]
                    k = parent[k]
                return k

            for i, a in enumerate(ks):
                for b in ks[i + 1:]:
                    if segs[b][1] - segs[a][2] > strip_gap and segs[b][1] - segs[a][1] > strip_gap + max_w:
                        break  # sorted by start: later pieces are further still
                    if (run_gap <= segs[b][1] - segs[a][2] <= strip_gap
                            and abs(segs[b][3] - segs[a][3]) <= CLUSTER_DEPTH_TOL):
                        parent[find(b)] = find(a)
            extent = {}
            for k in ks:
                root = find(k)
                lo, hi = extent.get(root, (np.inf, -np.inf))
                extent[root] = (min(lo, segs[k][1]), max(hi, segs[k][2]))
            for k in ks:
                lo, hi = extent[find(k)]
                flags[k] = hi - lo > max_w
        return flags

    @staticmethod
    def _run_gap(w, r0) -> float:
        """Lateral gap (m) that splits a scan-line run (see RUN_GAP_MIN)."""
        return max(RUN_GAP_MIN, RUN_GAP_FRACTION * w, RUN_GAP_PER_M * r0)

    def _candidates(self, sel_idx, u, v, w, h, r0, max_w, cluster_max_w, lat_tol) -> list:
        """Candidate faces: scan-line runs no wider than max_w, grouped across lines, with
        face rows spanning no more than cluster_max_w. A candidate's width is its median face-row width,
        and its extent covers only its face rows (see FACE_TOP_TOL). Points may extend beyond
        the lateral window (lat_tol) for the strip test; only runs centred inside it are kept."""
        lines = self.lines[sel_idx]
        rng = self.rng[sel_idx]
        # Sort along each line by lateral position quantised to RUN_SORT_QUANTUM: points of one
        # fixed beam direction then stay in frame order. Sorting on the exact value would order
        # them by range (float32 rounding ties azimuth to range), which the depth split reads
        # as a range step and a zero noise level.
        order = np.lexsort((np.round(u / RUN_SORT_QUANTUM), lines))
        lines_o, u_o = lines[order], u[order]
        gap = self._run_gap(w, r0)
        brk = np.where((np.diff(lines_o) != 0) | (np.diff(u_o) > gap))[0] + 1
        starts = np.concatenate([[0], brk])
        ends = np.concatenate([brk, [len(order)]])

        segs = []  # (line, lo, hi, median range, idx) of every range-coherent piece of a line
        for s, e in zip(starts, ends):
            if e - s < RUN_MIN_POINTS:
                continue
            for a, b in _depth_segments(rng[order[s:e]]):
                a, b = s + a, s + b
                if b - a < RUN_MIN_POINTS:
                    continue
                idx = order[a:b]
                us = np.sort(u[idx])
                pitch = _column_pitch(us)
                if pitch > 0:
                    idx = _trim_sparse_end_columns(idx, u)
                    us = np.sort(u[idx])
                segs.append((lines_o[a], float(us[0]), float(us[-1]),
                             float(np.median(rng[idx])), idx, 0.5 * min(pitch, gap)))
        strip = self._strip_segments(segs, gap, max(STRIP_GAP_MIN, STRIP_GAP_FACTOR * gap), max_w)
        runs = []
        for k, (_, lo, hi, med_r, idx, half) in enumerate(segs):
            if strip[k] or hi - lo > max_w:
                continue  # ground, wall or vegetation: wider than any target
            if abs(lo + hi) / 2.0 > lat_tol:
                continue  # outside the search window (followed only for the strip test)
            if _robust_sigma(rng[idx]) > RUN_MAX_DEPTH_SIGMA:
                continue
            runs.append((lo - half, hi + half, float(np.median(v[idx])), med_r, idx))
        if not runs:
            return []
        if len(runs) > MAX_CANDIDATE_RUNS:  # keep the most populated runs
            runs = sorted(runs, key=lambda r: -len(r[4]))[:MAX_CANDIDATE_RUNS]

        # Group runs (union-find): lateral overlap, similar range, nearby lines
        n = len(runs)
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        ulo = np.array([r[0] for r in runs]); uhi = np.array([r[1] for r in runs])
        vv = np.array([r[2] for r in runs]); rr = np.array([r[3] for r in runs])
        for i in range(n):
            ok = ((ulo <= uhi[i] + CLUSTER_U_OVERLAP_TOL) & (uhi >= ulo[i] - CLUSTER_U_OVERLAP_TOL)
                  & (np.abs(rr - rr[i]) <= CLUSTER_DEPTH_TOL) & (np.abs(vv - vv[i]) <= CLUSTER_V_GAP))
            for j in np.where(ok)[0]:
                if j > i:
                    a, b = find(i), find(j)
                    if a != b:
                        parent[b] = a

        groups = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(i)
        cands = []
        for members in groups.values():
            members = np.array(members)
            if sum(len(runs[m][4]) for m in members) < MIN_FACE_POINTS:
                continue
            # Face rows: the top wide run and the wide runs within the target height below it;
            # narrower runs are the post or edge clips, lower wide runs a base or the ground.
            # "Wide" is judged against the target's width, not the widest run: a sensor with
            # coarse columns sees a far face narrower than a stand base or ground piece below it
            widths = uhi[members] - ulo[members]
            v_top = vv[members[widths >= FACE_ROW_FRACTION * min(widths.max(), w)]].max()
            top = members[vv[members] >= v_top - h - FACE_TOP_TOL]
            if uhi[top].max() - ulo[top].min() > cluster_max_w:
                continue  # the width limit applies to the face, not to ground joined below it
            top_w = uhi[top] - ulo[top]
            face = top[top_w >= FACE_ROW_FRACTION * top_w.max()]
            idx = sel_idx[np.concatenate([runs[m][4] for m in face])]
            cands.append(_Candidate(
                idx=idx, u_min=float(ulo[top].min()), u_max=float(uhi[top].max()),
                v_min=float(vv[face].min()), v_max=float(vv[face].max()),
                range_m=float(np.median(self.rng[idx])), width=float(np.median(uhi[face] - ulo[face])),
                u_face=float((ulo[face].min() + uhi[face].max()) / 2.0),
                v_face=float(np.median(vv[face])), n_rows=len(face)))
        return cands
