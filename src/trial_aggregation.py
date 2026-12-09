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

# sr_basis recorded per trial for each fit method (plane residuals refitted from saved points
# are "refit_plane_beam")
SR_BASIS = {FIT_METHOD_PLANE: "irls_plane_beam", FIT_METHOD_RING_LINE: "ring_line_beam",
            FIT_METHOD_BEAM: "fixed_beam"}

TRIAL_COLUMNS = ["lidar_id", "target", "trial_id", "day", "n_points", "trial_mean_m", "within_trial_sd_m",
                 "range_spread_m", "fit_method", "sr_basis", "file_path"]
FAILURE_COLUMNS = ["target", "lidar_id", "trial_id", "failure_kind", "reason", "file_path"]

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


class TrialAggregator:
    """Scan a results/<experiment>/ directory and build the trial table."""

    def __init__(self, root_dir, range_column="calculated_range", residual_column="range_residual"):
        self.root_dir = str(root_dir)
        self.range_column = range_column
        self.residual_column = residual_column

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

            ranges = data[self.range_column].astype(float)
            records.append({
                "lidar_id": lidar_id,
                "target": target,
                "trial_id": trial_id,
                "day": acquisition_day(data),
                "n_points": n,
                "trial_mean_m": float(ranges.mean()),                 # x̄_i (unweighted)
                "within_trial_sd_m": float(np.std(residuals, ddof=1)),  # s_i
                "range_spread_m": float(ranges.std(ddof=1)),
                "fit_method": fit_method,
                "sr_basis": sr_basis,
                "file_path": norm_path,
                "mtime": os.path.getmtime(filepath),
            })

        trials = pd.DataFrame(records, columns=TRIAL_COLUMNS + ["mtime"])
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
        fails = fails.drop(columns="mtime").reindex(columns=FAILURE_COLUMNS).reset_index(drop=True)
        if not fails.empty:
            print(f"{len(fails)} trial(s) with no usable fit in {self.root_dir}")
        return trials, fails
