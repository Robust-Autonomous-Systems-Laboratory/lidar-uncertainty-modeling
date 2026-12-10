"""Protocol §1: reduce each saved trial (one lidar, one target, one bag) to one summary row.

Raw points are never used directly in between-trial statistics (that would be
pseudoreplication). Each trial i contributes its unweighted mean range x̄_i and its
within-trial standard deviation s_i, plus n_i and the acquisition day for the drift check.
"""
import datetime
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from src.target_processing import (
    target_range_residuals, plane_conditioning, channel_field, TargetFitError,
    FIT_METHOD_PLANE, FIT_METHOD_RING_LINE, FIT_METHOD_BEAM,
)
from src.mount_offsets import offset_for, has_offset, plate_ranges

# sr_basis recorded per trial for each fit method (plane residuals refitted from saved points
# are "refit_plane_beam")
SR_BASIS = {FIT_METHOD_PLANE: "irls_plane_beam", FIT_METHOD_RING_LINE: "ring_line_beam",
            FIT_METHOD_BEAM: "fixed_beam"}

TRIAL_COLUMNS = ["lidar_id", "target", "trial_id", "day", "n_points", "trial_mean_m", "within_trial_sd_m",
                 "range_spread_m", "range_reference", "fit_method", "sr_basis", "file_path"]
FAILURE_COLUMNS = ["target", "lidar_id", "trial_id", "failure_kind", "reason", "file_path"]

# Two targets' saved faces in one bag (same lidar and trial) that share at least this fraction
# of the smaller face's points are the same face saved twice (e.g. a dim target's window cut
# from its bright neighbour's face). Both trials are excluded: which target owns the face
# cannot be told from the saved points. Points match when equal to SHARED_POINT_DECIMALS.
SHARED_POINTS_MAX_FRACTION = 0.1
SHARED_POINT_DECIMALS = 5
SHARED_POINTS_KIND = "shared_points"

# Columns holding per-point acquisition time (seconds since the Unix epoch), in order of preference
TIMESTAMP_COLUMNS = ["timestamp"]
UNKNOWN_DAY = "unknown"


def acquisition_day(data: pd.DataFrame) -> str:
    """Local calendar date the trial was recorded, from the earliest point timestamp."""
    for column in TIMESTAMP_COLUMNS:
        if column in data.columns:
            stamps = pd.to_numeric(data[column], errors="coerce").dropna()
            stamps = stamps[stamps > 1e8]  # ignore relative / per-scan offsets
            if not stamps.empty:
                return datetime.datetime.fromtimestamp(float(stamps.min())).strftime("%Y-%m-%d")
    return UNKNOWN_DAY


def _point_keys(path: str) -> np.ndarray:
    """Sorted unique rows of a saved face's x, y, z rounded to SHARED_POINT_DECIMALS."""
    xyz = pd.read_csv(path, usecols=["x", "y", "z"]).to_numpy(dtype=float)
    return np.unique(np.round(xyz, SHARED_POINT_DECIMALS), axis=0)


def _shared_count(a: np.ndarray, b: np.ndarray) -> int:
    """Number of rows common to two sorted unique (n x 3) arrays."""
    if len(a) == 0 or len(b) == 0:
        return 0
    view = np.dtype((np.void, a.dtype.itemsize * 3))
    return len(np.intersect1d(np.ascontiguousarray(a).view(view), np.ascontiguousarray(b).view(view)))


def shared_face_trials(trials: pd.DataFrame) -> list:
    """Failure rows for trials whose saved face shares points with another target's face from
    the same lidar and trial (see SHARED_POINTS_MAX_FRACTION). Only faces whose bounding boxes
    overlap are compared."""
    out = []
    for (lidar, trial), group in trials.groupby(["lidar_id", "trial_id"], sort=False):
        rows = list(group.itertuples())
        keys = {}
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                if (np.any(np.array(a.bbox_max) < np.array(b.bbox_min))
                        or np.any(np.array(b.bbox_max) < np.array(a.bbox_min))):
                    continue
                for r in (a, b):
                    if r.Index not in keys:
                        keys[r.Index] = _point_keys(r.file_path)
                shared = _shared_count(keys[a.Index], keys[b.Index])
                smaller = min(len(keys[a.Index]), len(keys[b.Index]))
                if smaller and shared >= SHARED_POINTS_MAX_FRACTION * smaller:
                    for this, other in ((a, b), (b, a)):
                        out.append({
                            "target": this.target, "lidar_id": lidar, "trial_id": trial,
                            "failure_kind": SHARED_POINTS_KIND,
                            "reason": (f"saved face shares {shared} of its {len(keys[this.Index])} points with "
                                       f"{other.target} in the same bag: one face was saved for both targets"),
                            "file_path": this.file_path})
    return out


class TrialAggregator:
    """Scan a results/<experiment>/ directory and build the trial table."""

    def __init__(self, root_dir, range_column="calculated_range", residual_column="range_residual",
                 mount_offsets=None):
        """
        :param mount_offsets: {lidar: offset} from mount_offsets.load_mount_offsets. Lidars with a
            non-zero translation have their ranges measured from the plate reference point
            (recomputed from the saved x, y, z); others keep range_column.
        """
        self.root_dir = str(root_dir)
        self.range_column = range_column
        self.residual_column = residual_column
        self.mount_offsets = mount_offsets or {}

    def _ranges_for(self, data: pd.DataFrame, lidar_id: str) -> tuple[pd.Series, str]:
        """(per-point ranges, "plate" or "lidar") for one trial's points."""
        entry = offset_for(self.mount_offsets, lidar_id)
        if has_offset(entry):
            if not {"x", "y", "z"} <= set(data.columns):
                raise ValueError(f"{lidar_id}: mount offset given but the saved points have no x, y, z columns")
            return pd.Series(plate_ranges(data[["x", "y", "z"]].to_numpy(dtype=float), entry),
                             index=data.index), "plate"
        return data[self.range_column].astype(float), "lidar"

    def _residuals_for(self, data: pd.DataFrame) -> tuple[np.ndarray, str, str]:
        """(range residuals, fit method, sr_basis) for one saved trial.

        Files saved with a fit_method column already hold residuals from the chosen method.
        Older files are re-checked: stored plane residuals are kept only if the saved points
        are well conditioned; otherwise (or with no stored residuals) the plane > ring line
        fallback is applied to the saved points. Raises TargetFitError if nothing fits.
        """
        if "fit_method" in data.columns and self.residual_column in data.columns:
            method = str(data["fit_method"].iloc[0])
            basis = SR_BASIS.get(method, SR_BASIS[FIT_METHOD_PLANE])
            return data[self.residual_column].to_numpy(dtype=float), method, basis

        xyz = data[["x", "y", "z"]].to_numpy(dtype=float)
        if self.residual_column in data.columns and plane_conditioning(xyz)[0]:
            return data[self.residual_column].to_numpy(dtype=float), FIT_METHOD_PLANE, "irls_plane_beam"

        field = channel_field(data.columns)
        channels = data[field].to_numpy() if field else None
        residuals, method, _ = target_range_residuals(xyz, channels)
        basis = "refit_plane_beam" if method == FIT_METHOD_PLANE else SR_BASIS[method]
        return residuals, method, basis

    def _load_failure_records(self) -> list:
        """fit_failure_<trial>.json records written by the GUI when no target was extracted."""
        rows = []
        for path in glob.glob(os.path.join(self.root_dir, "**", "fit_failure_*.json"), recursive=True):
            norm_path = path.replace("\\", "/")
            parts = norm_path.split("/")
            try:
                with open(path) as f:
                    record = json.load(f)
            except (OSError, ValueError) as e:
                print(f"Error reading {path}: {e}")
                continue
            match = re.search(r"fit_failure_(\d+)\.json$", norm_path)
            rows.append({
                "target": str(record.get("target", parts[-2])),
                "lidar_id": str(record.get("lidar_id", parts[-3])),
                "trial_id": str(record.get("trial", match.group(1) if match else "")),
                "failure_kind": record.get("failure_kind", ""),
                "reason": record.get("reason", ""),
                "file_path": norm_path,
                "mtime": os.path.getmtime(path),
            })
        return rows

    def scan(self, progress=None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Build (trials, failures) from every saved target-points CSV under root_dir.

        Layout: <root>/<lidar>/<target>/inner_planar_target_points_<trial>.csv. When a trial
        has both saved points and a failure record (reprocessed), the newer file wins.

        :param progress: optional callable(done, total) for UI updates
        """
        records, failures = [], []
        csv_files = sorted(glob.glob(os.path.join(self.root_dir, "**", "*target_points_*.csv"), recursive=True))

        for index, filepath in enumerate(csv_files):
            if progress:
                progress(index, len(csv_files))
            norm_path = filepath.replace("\\", "/")
            parts = norm_path.split("/")
            if len(parts) < 3:
                continue
            target, lidar_id = parts[-2], parts[-3]
            trial_match = re.search(r"target_points_(\d+)\.csv$", parts[-1])
            trial_id = trial_match.group(1) if trial_match else parts[-1].replace(".csv", "")

            try:
                data = pd.read_csv(filepath)
            except Exception as e:  # unreadable file: report and move on
                print(f"Error reading {filepath}: {e}")
                continue
            if self.range_column not in data.columns:
                continue
            data = data.dropna(subset=[self.range_column])
            if data.empty:
                continue

            try:
                residuals, fit_method, sr_basis = self._residuals_for(data)
            except TargetFitError as e:
                failures.append({"target": target, "lidar_id": lidar_id, "trial_id": trial_id,
                                 "failure_kind": "fit_failed", "reason": str(e), "file_path": norm_path,
                                 "mtime": os.path.getmtime(filepath)})
                continue

            valid = ~np.isnan(residuals)
            data, residuals = data[valid], residuals[valid]
            n = len(data)
            if n < 2:
                continue

            # Residuals are along-beam offsets from the fitted target. A lever arm of a few cm
            # does not change the scatter, so only the range itself is re-referenced.
            ranges, range_reference = self._ranges_for(data, lidar_id)
            xyz = data[["x", "y", "z"]].to_numpy(dtype=float) if {"x", "y", "z"} <= set(data.columns) else None
            records.append({
                "lidar_id": lidar_id,
                "target": target,
                "trial_id": trial_id,
                "day": acquisition_day(data),
                "n_points": n,
                "trial_mean_m": float(ranges.mean()),                 # x̄_i (unweighted)
                "within_trial_sd_m": float(np.std(residuals, ddof=1)),  # s_i
                "range_spread_m": float(ranges.std(ddof=1)),
                "range_reference": range_reference,
                "fit_method": fit_method,
                "sr_basis": sr_basis,
                "file_path": norm_path,
                "mtime": os.path.getmtime(filepath),
                "bbox_min": tuple(xyz.min(axis=0)) if xyz is not None else None,
                "bbox_max": tuple(xyz.max(axis=0)) if xyz is not None else None,
            })

        trials = pd.DataFrame(records, columns=TRIAL_COLUMNS + ["mtime", "bbox_min", "bbox_max"])
        fails = pd.DataFrame(failures + self._load_failure_records(), columns=FAILURE_COLUMNS + ["mtime"])

        key = ["target", "lidar_id", "trial_id"]
        if not trials.empty and not fails.empty:
            for df in (trials, fails):
                df["trial_id"] = df["trial_id"].astype(str)
            latest_fail = fails.groupby(key)["mtime"].max().rename("fail_mtime")
            latest_ok = trials.groupby(key)["mtime"].max().rename("ok_mtime")
            trials = trials.join(latest_fail, on=key)
            trials = trials[~(trials["fail_mtime"] > trials["mtime"])].drop(columns="fail_mtime")
            fails = fails.join(latest_ok, on=key)
            fails = fails[~(fails["ok_mtime"] >= fails["mtime"])].drop(columns="ok_mtime")

        trials = trials.drop(columns="mtime").reset_index(drop=True)
        trials["trial_id"] = trials["trial_id"].astype(str)

        # Same face saved for two targets: exclude both (after the newer-file rule above, so
        # superseded files cannot trigger it)
        with_bbox = trials[trials["bbox_min"].notna()]
        shared = pd.DataFrame(shared_face_trials(with_bbox), columns=FAILURE_COLUMNS)
        if not shared.empty:
            drop = pd.MultiIndex.from_frame(shared[key])
            trials = trials[~pd.MultiIndex.from_frame(trials[key]).isin(drop)].reset_index(drop=True)
            fails = pd.concat([fails, shared], ignore_index=True)
        trials = trials.drop(columns=["bbox_min", "bbox_max"])
        fails = fails.drop(columns="mtime", errors="ignore").reindex(columns=FAILURE_COLUMNS).reset_index(drop=True)
        if not fails.empty:
            print(f"{len(fails)} trial(s) with no usable fit in {self.root_dir}")
        return trials, fails
