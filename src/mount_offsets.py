"""Static lidar mount offsets: re-reference point ranges to a common point on the tripod plate.

Each lidar's offset (cfg/lidar_mount_offsets.yaml) gives its point-cloud origin in the plate
frame, translation t, and its axes' orientation, R (roll, pitch, yaw). A point p measured in
the lidar frame lies at R·p + t in the plate frame, so its range from the plate reference
point (the plate frame's origin) is |R·p + t| = |p + Rᵀt|. Only the lever arm Rᵀt matters,
which is why rotation alone never changes a range.

Per-trial tripod pose changes (see target_locator) rotate the plate and lidar together, so the
static offset still holds in every trial.
"""
import os

import numpy as np
import yaml

ZERO = (0.0, 0.0, 0.0)


class MountOffsetError(ValueError):
    pass


def _vector(entry: dict, key: str, lidar: str) -> np.ndarray:
    value = entry.get(key)
    if value is None:
        return np.zeros(3)
    try:
        vec = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise MountOffsetError(f"{lidar}.{key} must be a list of 3 numbers, got {value!r}") from None
    if vec.shape != (3,) or not np.all(np.isfinite(vec)):
        raise MountOffsetError(f"{lidar}.{key} must be a list of 3 numbers, got {value!r}")
    return vec


def rotation_from_rpy(rpy_deg) -> np.ndarray:
    """R = Rz(yaw) · Ry(pitch) · Rx(roll), angles in degrees."""
    roll, pitch, yaw = np.radians(np.asarray(rpy_deg, dtype=float))
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def load_mount_offsets(path) -> dict:
    """{lidar: {"translation_m": (3,), "rotation_rpy_deg": (3,)}} from a YAML file.

    A 'default' entry applies to lidars not listed. Missing file or path None -> {}.
    Raises MountOffsetError for malformed entries.
    """
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    out = {}
    for name, entry in data.items():
        entry = entry or {}
        if not isinstance(entry, dict):
            raise MountOffsetError(f"{name}: expected translation_m / rotation_rpy_deg, got {entry!r}")
        out[str(name)] = {"translation_m": _vector(entry, "translation_m", str(name)),
                          "rotation_rpy_deg": _vector(entry, "rotation_rpy_deg", str(name))}
    return out


def offset_for(offsets: dict, lidar: str) -> dict:
    """The lidar's entry, else 'default', else no offset."""
    entry = offsets.get(str(lidar)) or offsets.get("default")
    if entry is None:
        return {"translation_m": np.zeros(3), "rotation_rpy_deg": np.zeros(3)}
    return entry


def lever_arm(entry: dict) -> np.ndarray:
    """Rᵀt: the vector added to each lidar-frame point to measure its range from the plate point."""
    return rotation_from_rpy(entry["rotation_rpy_deg"]).T @ np.asarray(entry["translation_m"], dtype=float)


def has_offset(entry: dict) -> bool:
    return bool(np.any(np.asarray(entry["translation_m"], dtype=float) != 0.0))


def plate_ranges(xyz: np.ndarray, entry: dict) -> np.ndarray:
    """Range of each lidar-frame point (N×3) from the plate reference point."""
    return np.linalg.norm(np.asarray(xyz, dtype=float) + lever_arm(entry), axis=1)
