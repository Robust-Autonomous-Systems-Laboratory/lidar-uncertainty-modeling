import os
import json
import time
import datetime
import threading
from dataclasses import dataclass, field
import yaml
import numpy as np
import pandas as pd
import pyvista as pv
from PyQt5 import QtWidgets, QtCore
from pyvistaqt import QtInteractor
from pathlib import Path

from .target_processing import (fit_plane_irls, fit_selected_points, TargetFitError, FIT_METHOD_LABELS,
                                adjacent_target_reflectivities, separate_by_reflectivity,
                                reflectivity_field, detect_range_step, range_step_text, adjacent_targets)
from .target_locator import BagTargetLocator
from .rosbag_loader import ROSPointCloudLoader
from .export_results import save_data
from . import review_box
from .repeatability_processor import LiDARRepeatabilityAnalyzer
from .comparison_processor import ExperimentComparisonAnalyzer
from .bag_discovery import discover_bags, TrialBag

# Fewer points than this in a target's crop is treated as "target not seen"
MIN_TARGET_POINTS = 10

# Target view: the face points coloured by return strength, over the surrounding 3 m cube in grey
FACE_CMAP = "turbo"
CONTEXT_COLOR = "lightgrey"
CONTEXT_OPACITY = 0.6
# Camera distance (m) in front of the face, on the sensor's side, looking at it along the beam
VIEW_DISTANCE = 6.0
# Colour of the range step warning (see target_processing.detect_range_step)
RANGE_STEP_COLOR = "#c0392b"

# Manual box review. Targets that need it (a side-by-side pair, whose faces can merge on one
# scan line, or a face with a range step; a target's `manual_review: true/false` in the
# experiment YAML overrides this) are set aside by auto-process and reviewed at the end. For
# each, the points within REVIEW_HALF_SIZE (m) of the face (or of its predicted position) are
# kept (in memory and on disk, see REVIEW_PENDING_NAME), so the review does not read the bag again.
REVIEW_HALF_SIZE = 2.5
REVIEW_BOX_PAD = 0.1        # m added around the auto-selected face for the starting box
REVIEW_BOX_DEPTH = 0.3      # m half depth of the starting box when no face was found
# The starting box is turned to the auto-selected face's plane only when the face points lie
# within this RMS (m) of it; noisier faces start square-on to the line of sight
REVIEW_ALIGN_MAX_RMS = 0.015
REVIEW_FACE_COLOR = "magenta"
REVIEW_BOX_COLOR = "black"
REVIEW_HANDLE_COLOR = "darkorange"   # drag handles: one per box face, plus the centre one
REVIEW_HANDLE_PIXELS = 6.0           # handle size in screen pixels (radius about 1.5x this)
REVIEW_SCALE_COLOR = "black"         # distance scale on the left and bottom of the view
REVIEW_SCALE_ACTOR = "_vtkLegendScaleActor"   # the name pyvista's add_legend_scale gives it
# A set-aside target is stored next to its results as review_pending_<trial>.json (why, the
# starting box, what auto-process found) and review_pending_<trial>.vtu (the points around it),
# so the review can be resumed after the GUI is closed: loading the experiment reads them back.
# They are removed once the target is saved or skipped (by review or by processing it again).
REVIEW_PENDING_NAME = "review_pending"

# Long steps (reading a bag, locating and fitting targets, saving, statistics) run in a worker
# thread while the window keeps handling events every this many milliseconds, so the desktop
# does not report the application as not responding
BUSY_POLL_MS = 50

# Lidars plotted in the report's per-target charts (legend order). Tables always include
# every lidar. Set to None to chart every lidar.
REPORT_CHART_LIDARS = ["ouster_2048x10", "vlp32_strongest", "ruby", "iris"]

# Folders the file dialogs open in. If a folder is missing, the dialog falls back to
# the project directory.
PROJECT_DIR = Path(__file__).resolve().parent.parent
EXPERIMENT_START_DIR = PROJECT_DIR / "cfg"
RESULTS_START_DIR = Path.cwd() / "results"

# Per-lidar Type B inputs (manufacturer accuracy, range resolution) for the GUM budget
TYPE_B_FILE = PROJECT_DIR / "cfg" / "lidar_type_b_uncertainty.yaml"
# Per-lidar static offsets from each lidar's origin to the common tripod plate reference point
MOUNT_OFFSETS_FILE = PROJECT_DIR / "cfg" / "lidar_mount_offsets.yaml"
BAG_START_DIR = Path.home() / "data" / "12_target_test"


def _start_dir(preferred: Path) -> str:
    return str(preferred if preferred.is_dir() else PROJECT_DIR)


@dataclass
class ReviewItem:
    """A target set aside for manual box selection, with the points around it."""
    bag: object                  # TrialBag
    target: str
    target_index: int
    reasons: list
    cloud: pv.PolyData           # bag points within REVIEW_HALF_SIZE of the face or prediction
    start_box: dict              # starting box (see review_box): about the face, or the prediction
    pose_text: str = ""
    auto_result: str = ""        # what auto-process found, for the review text
    status: str = "pending"      # pending / saved / skipped
    box: dict = field(default_factory=dict)  # box the user accepted


class LidarUncertaintyGUI(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()

        self.experiment_file = ""
        self.bag_dir = ""
        self.bag_groups = {}      # {lidar_name: [TrialBag, ...]}, trials ascending
        self.lidar_topics = {}    # {lidar_name: PointCloud2 topic}
        self.lidar_topic_options = {}  # {lidar_name: [topics]} for lidars with several topics
        self.bag_queue = []       # every TrialBag to process, grouped by lidar
        self.bag_index = 0
        self.current_target_index = 0
        self.processed_cloud = None
        self.context_cloud = None  # points in the 3 m cube about the current target face
        self.fit_method = self.fit_detail = ""                   # how the current target was fitted
        self.extract_message = self.extract_failure_kind = ""    # why extraction failed, if it did
        self.range_step = None    # detect_range_step() result for the current face, if it has a step
        # Manual box review (see ReviewItem): targets set aside by auto-process, the one shown,
        # the box as the user last left it, and whether to go on to the next target afterwards
        self.review_queue: list[ReviewItem] = []
        self.review_index = None
        self._review_items: list[ReviewItem] = []   # the items of the review in progress
        self._review_box = None
        self._review_widget = None
        self._review_fitted = False
        self._review_from_manual = False
        self._cloud_cache = None  # (bag path, topic, merged cloud) for the current bag
        self._locator = None      # BagTargetLocator for the cached bag (target faces and trial pose)
        self.location = None      # TargetLocation of the current target
        # Background work (see _run_busy): nesting depth, button states to restore, the
        # worker's progress note for the status line, and a close requested meanwhile
        self._busy_depth = 0
        self._busy_saved_enabled = {}
        self._busy_note = ""
        self._close_requested = False

        self.setWindowTitle("Lidar Uncertainty Experiment Processor")
        self.resize(1000, 700)

        # Central widget and main layout
        central_widget = QtWidgets.QWidget(self)
        self.setCentralWidget(central_widget)
        main_layout = QtWidgets.QHBoxLayout(central_widget)

        # Left side: PyVista 3D Plotting Window
        self.plotter = QtInteractor(self)
        main_layout.addWidget(self.plotter.interactor, stretch=4)

        # Right side: Control panel
        control_layout = QtWidgets.QVBoxLayout()
        main_layout.addLayout(control_layout, stretch=1)

        label = QtWidgets.QLabel("<b>Control Panel</b>")
        control_layout.addWidget(label)

        # Buttons
        self.btn_load_experiment = QtWidgets.QPushButton("Load Experiment")
        self.btn_load_experiment.clicked.connect(self.load_experiment_file)
        control_layout.addWidget(self.btn_load_experiment)

        self.btn_load_bag = QtWidgets.QPushButton("Load Bag Directory")
        self.btn_load_bag.clicked.connect(self.load_bag_directory)
        control_layout.addWidget(self.btn_load_bag)

        self.btn_select_topic = QtWidgets.QPushButton("Select Topic")
        self.btn_select_topic.clicked.connect(self.select_topic)
        control_layout.addWidget(self.btn_select_topic)

        self.btn_start = QtWidgets.QPushButton("Start")
        self.btn_start.clicked.connect(self.process_targets)
        control_layout.addWidget(self.btn_start)

        self.btn_next_target = QtWidgets.QPushButton("Next Target")
        self.btn_next_target.clicked.connect(self.next_target)
        control_layout.addWidget(self.btn_next_target)

        # Saves every remaining target without stopping for review; doubles as Stop
        self.btn_auto_process = QtWidgets.QPushButton("Auto-Process Remaining")
        self.btn_auto_process.clicked.connect(self.toggle_auto_process)
        control_layout.addWidget(self.btn_auto_process)
        self.auto_running = False
        self.auto_stop_requested = False

        # Live preview of each target while auto-processing (can be toggled mid-run)
        self.chk_auto_preview = QtWidgets.QCheckBox("Show targets during auto-process")
        self.chk_auto_preview.setChecked(True)
        control_layout.addWidget(self.chk_auto_preview)

        # Targets needing a manual box are set aside and reviewed after the run (can be toggled mid-run)
        self.chk_defer_review = QtWidgets.QCheckBox("Set aside flagged targets for manual box review")
        self.chk_defer_review.setToolTip(
            "Side-by-side target pairs and faces with a range step are not saved during auto-process.\n"
            "When every bag is done, each is shown for you to draw its bounding box.")
        self.chk_defer_review.setChecked(True)
        control_layout.addWidget(self.chk_defer_review)

        # Draw the current target's box by hand (manual stepping), or resume a set-aside review
        self.btn_manual_box = QtWidgets.QPushButton("Select Box Manually")
        self.btn_manual_box.setToolTip("Draw the bounding box of the current target's face by hand")
        self.btn_manual_box.clicked.connect(self.review_current_target)
        control_layout.addWidget(self.btn_manual_box)
        self.btn_review = QtWidgets.QPushButton("Review Set-Aside Targets")
        self.btn_review.clicked.connect(self.start_review)
        control_layout.addWidget(self.btn_review)

        # Shown only while reviewing: refit inside the box, save it, or skip the target
        self.review_panel = QtWidgets.QGroupBox("Manual box review")
        review_layout = QtWidgets.QVBoxLayout(self.review_panel)
        review_layout.addWidget(QtWidgets.QLabel(
            "<small>Drag an orange handle to move that face of the box, or the centre handle to "
            "move the whole box. Drag a face of the box (not a handle) to rotate it; right-drag "
            "scales it. Keep only the target's face inside it.</small>", wordWrap=True))
        self.btn_review_align = QtWidgets.QPushButton("Align Box to Face")
        self.btn_review_align.setToolTip("Turn the box so its depth is along the normal of the plane "
                                         "through the points inside it, keeping its size")
        self.btn_review_align.clicked.connect(self.review_align)
        self.btn_review_fit = QtWidgets.QPushButton("Fit Box")
        self.btn_review_fit.setToolTip("Fit the target to the points inside the box and show the result")
        self.btn_review_fit.clicked.connect(self.review_fit)
        self.btn_review_accept = QtWidgets.QPushButton("Accept && Save")
        self.btn_review_accept.setToolTip("Save the face fitted inside the box and go to the next target")
        self.btn_review_accept.clicked.connect(self.review_accept)
        self.btn_review_skip = QtWidgets.QPushButton("Skip Target")
        self.btn_review_skip.setToolTip("Save nothing for this target (recorded as skipped in review)")
        self.btn_review_skip.clicked.connect(self.review_skip)
        self.btn_review_stop = QtWidgets.QPushButton("Stop Review")
        self.btn_review_stop.setToolTip("Leave the rest for later (Review Set-Aside Targets resumes)")
        self.btn_review_stop.clicked.connect(self.review_stop)
        for button in (self.btn_review_align, self.btn_review_fit, self.btn_review_accept,
                       self.btn_review_skip, self.btn_review_stop):
            review_layout.addWidget(button)
        self.review_panel.setVisible(False)
        control_layout.addWidget(self.review_panel)
        self._update_review_button()

        # Statistics: baseline repeatability of repeated trials, and changed-condition comparison
        control_layout.addSpacing(8)
        control_layout.addWidget(QtWidgets.QLabel("<b>Statistics</b>"))
        self.btn_process_repeatability = QtWidgets.QPushButton("Evaluate Repeatability")
        self.btn_process_repeatability.setToolTip(
            "Repeatability and GUM uncertainty of the loaded experiment's repeated trials")
        self.btn_process_repeatability.clicked.connect(self.process_repeatability)
        control_layout.addWidget(self.btn_process_repeatability)

        self.btn_compare = QtWidgets.QPushButton("Compare to Baseline")
        self.btn_compare.setToolTip(
            "Test whether a changed experiment shifts the measured range or changes its uncertainty")
        self.btn_compare.clicked.connect(self.compare_to_baseline)
        control_layout.addWidget(self.btn_compare)

        # Progress / status read-out
        self.status_label = QtWidgets.QLabel("No bag directory loaded")
        self.status_label.setWordWrap(True)
        self.status_label.setAlignment(QtCore.Qt.AlignTop)
        control_layout.addWidget(self.status_label)

        control_layout.addStretch()

    def closeEvent(self, event):
        """Ensure PyVista/VTK interactor releases resources on app close. While a step is
        running in the background (or auto-process is on), the close is deferred until it
        finishes, so the plotter is not torn down under the running code."""
        if self._busy_depth or self.auto_running:
            self._close_requested = True
            self.auto_stop_requested = True
            self.status_label.setText(self.status_label.text()
                                      + "<br><b>Closing when the current step finishes...</b>")
            event.ignore()
            return
        if hasattr(self, "plotter") and self.plotter is not None:
            self.plotter.clear()
            self.plotter.close()
        event.accept()

    # --- background work ------------------------------------------------------------------
    def _action_buttons(self) -> tuple:
        return (self.btn_load_experiment, self.btn_load_bag, self.btn_select_topic, self.btn_start,
                self.btn_next_target, self.btn_auto_process, self.btn_process_repeatability,
                self.btn_compare, self.btn_manual_box, self.btn_review, self.btn_review_align, self.btn_review_fit,
                self.btn_review_accept, self.btn_review_skip, self.btn_review_stop)

    def _set_busy(self, busy: bool):
        """Disable the buttons while background work runs (Stop stays live during
        auto-process) and restore them afterwards. Calls may nest."""
        if busy:
            self._busy_depth += 1
            if self._busy_depth == 1:
                self._busy_saved_enabled = {b: b.isEnabled() for b in self._action_buttons()}
                for button in self._action_buttons():
                    button.setEnabled(button is self.btn_auto_process and self.auto_running)
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.BusyCursor)
            return
        self._busy_depth -= 1
        if self._busy_depth == 0:
            for button, enabled in self._busy_saved_enabled.items():
                button.setEnabled(enabled)
            QtWidgets.QApplication.restoreOverrideCursor()
            self._maybe_close()

    def _maybe_close(self):
        """Close the window if a close was requested while work was running."""
        if self._close_requested and not self._busy_depth and not self.auto_running:
            QtCore.QTimer.singleShot(0, self.close)

    def _run_busy(self, fn, *args, **kwargs):
        """Run fn(*args, **kwargs) in a worker thread and return its result (or raise its
        exception), handling window events meanwhile so the window repaints, Stop responds
        and the desktop does not report the application as not responding.

        fn must not touch Qt widgets. It may set self._busy_note, which is shown under the
        status text with the elapsed time.
        """
        outcome = {}

        def work():
            try:
                outcome["value"] = fn(*args, **kwargs)
            except BaseException as e:  # re-raised in the GUI thread below
                outcome["error"] = e

        base_text = self.status_label.text()
        self._busy_note = ""
        worker = threading.Thread(target=work, name="lidar-gui-worker", daemon=True)
        start = time.monotonic()
        self._set_busy(True)
        try:
            worker.start()
            shown = None
            while worker.is_alive():
                QtWidgets.QApplication.processEvents(QtCore.QEventLoop.AllEvents, BUSY_POLL_MS)
                worker.join(BUSY_POLL_MS / 1000.0)
                elapsed = int(time.monotonic() - start)
                note = f"{self._busy_note} ({elapsed} s)" if self._busy_note else ""
                if note != shown and elapsed >= 1:
                    self.status_label.setText(f"{base_text}<br><i>{note}</i>" if note else base_text)
                    shown = note
        finally:
            self._set_busy(False)
        if shown:
            self.status_label.setText(base_text)
        if "error" in outcome:
            raise outcome["error"]
        return outcome.get("value")

    def load_experiment_file(self):
        options = QtWidgets.QFileDialog.Options()
        options |= QtWidgets.QFileDialog.DontUseNativeDialog
        fileName, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Experiment YAML",
            _start_dir(EXPERIMENT_START_DIR),
            "YAML Files (*.yaml);;All Files (*)",
            options=options,
        )
        if not fileName:
            return
        self.experiment_file = fileName
        print(f"Loaded experiment file: {fileName}")
        self._load_targets()
        self.review_queue = self._run_busy(self._load_pending_reviews)
        self._update_review_button()
        n = len(self.review_queue)
        if n:
            by_lidar = pd.Series([i.bag.lidar_name for i in self.review_queue]).value_counts().sort_index()
            self.status_label.setText(
                f"<b>{Path(fileName).stem}</b><br>{n} target(s) set aside earlier still need a manual box "
                f"({', '.join(f'{k}: {v}' for k, v in by_lidar.items())}).<br>"
                f"Review Set-Aside Targets resumes them (no bags needed).")

    def _load_targets(self):
        """Read the experiment's targets (name, size, reflectivity, ...) from its YAML."""
        with open(self.experiment_file, "r") as yaml_file:
            yaml_data = yaml.safe_load(yaml_file)
            self.key_name, self.targets = next(iter(yaml_data.items()))
            self.num_targets = len(self.targets)

    def _results_root(self) -> Path:
        return Path.cwd() / "results" / Path(self.experiment_file).stem

    def _pending_paths(self, bag, target) -> tuple[Path, Path]:
        target_dir = self._target_dir(bag, target)
        return (target_dir / f"{REVIEW_PENDING_NAME}_{bag.trial}.json",
                target_dir / f"{REVIEW_PENDING_NAME}_{bag.trial}.vtu")

    def _store_review_item(self, item: ReviewItem):
        """Write a set-aside target to disk (see REVIEW_PENDING_NAME) and remove any face or
        failure record an earlier run saved for it, so the report cannot use a stale result
        while it waits for review. Worker thread."""
        json_path, cloud_path = self._pending_paths(item.bag, item.target)
        target_dir = json_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        trial = item.bag.trial
        for stale in (f"inner_planar_target_points_{trial}.csv", f"inner_planar_target_points_{trial}.vtk",
                      f"point_counts_per_scan_{trial}.csv", f"fit_failure_{trial}.json",
                      f"manual_box_{trial}.json"):
            if (target_dir / stale).exists():
                (target_dir / stale).unlink()
                print(f"Removed {stale} for {item.bag.lidar_name} {item.target}: set aside for review")
        item.cloud.save(cloud_path)
        with open(json_path, "w") as f:
            json.dump({"lidar_id": item.bag.lidar_name, "trial": trial, "target": str(item.target),
                       "target_index": item.target_index, "reasons": item.reasons,
                       "start_box": {k: np.asarray(v).tolist() for k, v in item.start_box.items()},
                       "pose_text": item.pose_text, "auto_result": item.auto_result,
                       "bag": str(item.bag.path),
                       "set_aside": datetime.datetime.now().isoformat(timespec="seconds")}, f, indent=2)

    def _load_pending_reviews(self) -> list:
        """ReviewItems for every target of the loaded experiment still set aside on disk,
        ordered by lidar, trial and target. Worker thread."""
        items = []
        order = {str(t): i for i, t in enumerate(self.targets)}
        for json_path in sorted(self._results_root().glob(f"*/*/{REVIEW_PENDING_NAME}_*.json")):
            cloud_path = json_path.with_suffix(".vtu")
            try:
                with open(json_path) as f:
                    rec = json.load(f)
                cloud = pv.read(cloud_path)
            except (OSError, ValueError) as e:
                print(f"Cannot resume review of {json_path}: {e}")
                continue
            if rec["target"] not in order:
                print(f"Skipping {json_path}: {rec['target']} is not in {Path(self.experiment_file).name}")
                continue
            bag = TrialBag(path=Path(rec["bag"]), trial=int(rec["trial"]), lidar_name=rec["lidar_id"])
            items.append(ReviewItem(
                bag=bag, target=rec["target"], target_index=order[rec["target"]], reasons=rec["reasons"],
                cloud=cloud, start_box={k: np.array(v, dtype=float) for k, v in rec["start_box"].items()},
                pose_text=rec.get("pose_text", ""), auto_result=rec.get("auto_result", "")))
        items.sort(key=lambda i: (i.bag.lidar_name, i.bag.trial, i.target_index))
        if items:
            print(f"{len(items)} target(s) set aside for manual box review in {self._results_root()}")
        return items

    def _same_target(self, item: ReviewItem, bag, target) -> bool:
        return (item.bag.lidar_name == bag.lidar_name and item.bag.trial == bag.trial
                and str(item.target) == str(target))

    def _queue_review(self, item: ReviewItem):
        """Add a newly set-aside target, replacing any earlier one for the same target."""
        self.review_queue = [i for i in self.review_queue if not self._same_target(i, item.bag, item.target)]
        self.review_queue.append(item)

    def load_bag_directory(self):
        """Select a directory of 'test##_lidar_name.bag' files and group them by lidar."""
        options = QtWidgets.QFileDialog.Options()
        options |= QtWidgets.QFileDialog.DontUseNativeDialog
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Bag Directory", _start_dir(BAG_START_DIR), options=options
        )
        if not directory:
            return

        groups, skipped, warnings = discover_bags(directory)
        for path in skipped:
            print(f"Skipping bag not named 'test##_lidar_name.bag': {path}")
        for warning in warnings:
            print(f"Warning: {warning}")

        if not groups:
            self.status_label.setText("No 'test##_lidar_name.bag' files found in the selected directory")
            return

        self.bag_dir = directory
        self.bag_groups = groups
        self.bag_queue = []
        self._cloud_cache = None

        # Pick each lidar's PointCloud2 topic from its first bag; lidars publishing
        # several topics are resolved with "Select Topic" (asked once per lidar).
        self.lidar_topics = {}
        self.lidar_topic_options = {}
        for lidar_name, bags in groups.items():
            topics = ROSPointCloudLoader(str(bags[0].path)).get_pc2_topics()
            if len(topics) == 1:
                self.lidar_topics[lidar_name] = topics[0]
            elif topics:
                self.lidar_topic_options[lidar_name] = topics
            else:
                print(f"Warning: no PointCloud2 topic in {bags[0].path.name}; {lidar_name} will be skipped")

        print(f"Loaded bag directory: {directory}")
        for lidar_name, bags in groups.items():
            topic = self.lidar_topics.get(lidar_name, "topic not selected")
            print(f"  {lidar_name}: {len(bags)} trial(s) {[b.trial for b in bags]} on {topic}")

        lines = [f"<b>{len(groups)} lidar(s), {sum(len(b) for b in groups.values())} bags</b>"]
        lines += [f"{name}: {len(bags)} trials" for name, bags in groups.items()]
        if self.lidar_topic_options:
            lines.append("<i>Select Topic needed for: " + ", ".join(self.lidar_topic_options) + "</i>")
        if skipped:
            lines.append(f"Skipped {len(skipped)} file(s) not matching test##_lidar_name.bag")
        self.status_label.setText("<br>".join(lines))

    def select_topic(self):
        """Choose a topic for each lidar that publishes more than one PointCloud2 topic."""
        if not self.bag_groups:
            print("Please load a bag directory first.")
            return
        if not self.lidar_topic_options:
            print("Every lidar has a single PointCloud2 topic; nothing to select.")
            return

        for lidar_name, topics in self.lidar_topic_options.items():
            current = self.lidar_topics.get(lidar_name)
            item, ok = QtWidgets.QInputDialog.getItem(
                self,
                "Select Topic",
                f"Choose the PointCloud2 topic for '{lidar_name}':",
                topics,
                topics.index(current) if current in topics else 0,
                False,
            )
            if ok and item:
                print(f"{lidar_name}: using topic {item}")
                self.lidar_topics[lidar_name] = str(item)

    def _prepare_queue(self) -> bool:
        """Load the experiment targets and queue every bag, grouped by lidar."""
        if not self.experiment_file:
            print("Please select an experiment YAML file first.")
            return False
        if not self.bag_groups:
            print("Please load a bag directory first.")
            return False

        if any(name not in self.lidar_topics for name in self.lidar_topic_options):
            self.select_topic()

        self._load_targets()

        # Process all trials of one lidar before moving on to the next lidar
        self.bag_queue = []
        for lidar_name, bags in self.bag_groups.items():
            if lidar_name not in self.lidar_topics:
                print(f"Skipping {lidar_name}: no topic selected")
                continue
            self.bag_queue.extend(bags)

        self.bag_index = 0
        self.current_target_index = 0
        # Targets set aside earlier stay queued (they are on disk); one processed again is
        # replaced when it is set aside again, or dropped when it is saved
        self._update_review_button()
        self._cloud_cache = self._locator = None  # target faces depend on the experiment loaded
        return bool(self.bag_queue)

    def process_targets(self):
        if self.auto_running:
            return
        if self._prepare_queue():
            self.plot_current_target()

    def next_target(self):
        if self.auto_running or not self.bag_queue or self.bag_index >= len(self.bag_queue):
            return
        self._run_busy(self._save_current_target)
        self._advance()
        self.plot_current_target()

    def _save_current_target(self) -> bool:
        """Save the current target's extracted points (see _save_target)."""
        return self._save_target(self.bag_queue[self.bag_index], self.target,
                                 self._locator.pose_text() if self._locator else "")

    def _target_dir(self, bag, target) -> Path:
        return (Path.cwd() / "results" / Path(self.experiment_file).stem / bag.lidar_name
                / str(target).strip("/\\"))

    def _save_target(self, bag, target, pose_text: str, review: "ReviewItem | None" = None) -> bool:
        """Save self.processed_cloud as `target`'s face in `bag`; returns False if there was none.

        When nothing was extracted, a fit_failure_<trial>.json record with the reason is
        written instead so the repeatability report can list the failure. A face saved from a
        manual box review also gets a manual_box_<trial>.json record of the box; a face saved
        otherwise removes any such record left from an earlier review.
        """
        target_dir = self._target_dir(bag, target)
        target_dir.mkdir(parents=True, exist_ok=True)
        box_record = target_dir / f"manual_box_{bag.trial}.json"
        if box_record.exists():
            box_record.unlink()
        # The target is decided (saved, or recorded as not extracted/skipped): no longer set aside
        for path in self._pending_paths(bag, target):
            if path.exists():
                path.unlink()
        self.review_queue = [i for i in self.review_queue
                             if i is review or not self._same_target(i, bag, target)]

        if self.processed_cloud is None:
            print(f"No points saved for {bag.lidar_name} trial {bag.trial} {target}")
            record = {
                "lidar_id": bag.lidar_name,
                "target": str(target),
                "trial": bag.trial,
                "failure_kind": self.extract_failure_kind,
                "reason": self.extract_message,
                "trial_pose": pose_text,
                "bag": str(bag.path),
                "recorded": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            with open(target_dir / f"fit_failure_{bag.trial}.json", "w") as f:
                json.dump(record, f, indent=2)
            return False

        # Save the filtered target inliers, numbered by the bag's trial number. The fit
        # method used for the range residuals is stored on every row for the report.
        save_data(
            pointcloud=self.processed_cloud,
            output_dir=target_dir,
            name="inner_planar_target_points",
            trial_num=bag.trial,
            extra_columns={"fit_method": self.fit_method},
        )
        if review is not None:
            with open(box_record, "w") as f:
                json.dump({"lidar_id": bag.lidar_name, "target": str(target), "trial": bag.trial,
                           **review_box.to_record(review.box),
                           "flagged_for": review.reasons, "points": int(self.processed_cloud.n_points),
                           "fit_method": self.fit_method, "fit_detail": self.fit_detail,
                           "trial_pose": pose_text, "bag": str(bag.path),
                           "recorded": datetime.datetime.now().isoformat(timespec="seconds")}, f, indent=2)
        return True

    def _advance(self):
        self.current_target_index += 1
        if self.current_target_index >= self.num_targets:
            self.current_target_index = 0
            self.bag_index += 1

    def _locked_during_auto(self) -> tuple:
        return (self.btn_load_experiment, self.btn_load_bag, self.btn_select_topic, self.btn_start,
                self.btn_next_target, self.btn_process_repeatability, self.btn_compare,
                self.btn_manual_box, self.btn_review)

    def toggle_auto_process(self):
        if self.auto_running:
            # Stop takes effect after the current target finishes
            self.auto_stop_requested = True
            self.btn_auto_process.setText("Stopping...")
            return
        self.auto_process()

    def auto_process(self):
        """Save every remaining target without review, from the current position onward.

        Targets that need a manual box (see _review_reasons) are set aside instead, when that
        option is on, and reviewed after the last bag (see start_review), so the run does not
        wait for the user. A per-target log (saved / skipped / set aside and why) is written
        next to the results so unreviewed extractions can be audited afterwards.
        """
        finished = not self.bag_queue or self.bag_index >= len(self.bag_queue)
        if finished and not self._prepare_queue():
            return

        self.auto_running = True
        self.auto_stop_requested = False
        self.btn_auto_process.setText("Stop Auto-Process")
        for button in self._locked_during_auto():
            button.setEnabled(False)

        log_rows = []
        step_rows = []      # saved faces with a range step, for the end-of-run notice
        n_set_aside = 0
        try:
            while self.bag_index < len(self.bag_queue) and not self.auto_stop_requested:
                bag = self.bag_queue[self.bag_index]
                QtWidgets.QApplication.processEvents()  # keep the window responsive / see Stop
                ok, message = self._extract_current_target()
                if self.chk_auto_preview.isChecked():
                    self._render_current_target(ok, message, spheres=False)
                    self.plotter.render()
                QtWidgets.QApplication.processEvents()
                reasons = self._review_reasons(ok)
                step = self.range_step if ok else None
                if reasons and self.chk_defer_review.isChecked():
                    item = self._run_busy(self._make_review_item, bag, reasons, ok, message)
                    self._run_busy(self._store_review_item, item)
                    self._queue_review(item)
                    self._update_review_button()
                    n_set_aside += 1
                    status, detail = "set_aside", "manual box review: " + "; ".join(reasons)
                    print(f"Set aside for review: {bag.lidar_name} trial {bag.trial} {self.target} "
                          f"({'; '.join(reasons)})")
                else:
                    saved = self._run_busy(self._save_current_target)  # records the failure when not ok
                    status, detail = ("saved", self.fit_detail) if saved else ("skipped", message)
                    if saved and step:
                        where = f"{bag.lidar_name} trial {bag.trial} {self.target}"
                        step_rows.append(f"{where}: {range_step_text(step)}")
                        print(f"Range step on {where}: {range_step_text(step)}")
                        if not self.chk_auto_preview.isChecked():
                            self.status_label.setText(self.status_label.text() + self._range_step_html(step))
                log_rows.append({
                    "lidar_name": bag.lidar_name,
                    "trial": bag.trial,
                    "target": self.target,
                    "status": status,
                    "points": self.processed_cloud.n_points if status == "saved" else 0,
                    "fit_method": self.fit_method if status == "saved" else "",
                    "detail": detail,
                    "range_step_cm": round(step["step_m"] * 100, 2) if step else "",
                    "range_step_detail": range_step_text(step) if step else "",
                    **self._location_log_fields(),
                    "bag": str(bag.path),
                })
                self._advance()
        finally:
            self.auto_running = False
            self.btn_auto_process.setText("Auto-Process Remaining")
            for button in self._locked_during_auto():
                button.setEnabled(True)
            self.btn_auto_process.setEnabled(True)
            self._update_review_button()

        stopped = self.auto_stop_requested and self.bag_index < len(self.bag_queue)
        n_saved = sum(r["status"] == "saved" for r in log_rows)
        n_skipped = sum(r["status"] == "skipped" for r in log_rows)
        summary = f"Auto-process {'stopped' if stopped else 'finished'}: {n_saved} saved, {n_skipped} skipped"
        if n_set_aside:
            summary += f", {n_set_aside} set aside for manual box review"
        if step_rows:
            summary += f", {len(step_rows)} saved with a range step"

        if log_rows:
            log_dir = Path.cwd() / "results" / Path(self.experiment_file).stem
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"auto_process_log_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"
            pd.DataFrame(log_rows).to_csv(log_path, index=False)
            summary += f"\nLog: {log_path}"
        print(summary)

        if self._close_requested:
            self._maybe_close()
            return
        if step_rows:
            self._notify_range_steps(step_rows)
        pending = self._pending_review()
        if not stopped and pending:
            # Every bag is done: go back to the targets that need a box, before the report
            QtWidgets.QMessageBox.information(
                self, "Manual box review",
                f"Auto-process finished. {len(pending)} target(s) need their bounding box drawn by hand; "
                f"they are shown one at a time now.\n\nStop Review leaves the rest for later "
                f"(Review Set-Aside Targets resumes).")
            self.start_review()
            return
        # Show where processing paused (or the finished screen) for manual review
        self.plot_current_target()
        if stopped:
            self.status_label.setText(self.status_label.text() + "<br><i>Auto-process stopped here</i>")
        if pending:
            self.status_label.setText(self.status_label.text()
                                      + f"<br><i>{len(pending)} target(s) set aside for manual box review</i>")

    def _range_step_html(self, step: dict) -> str:
        return f'<br><b><font color="{RANGE_STEP_COLOR}">Range step {range_step_text(step)}</font></b>'

    def _notify_range_steps(self, step_rows: list):
        """Message box listing the auto-saved targets whose faces have a range step (when they
        are not set aside for review)."""
        shown = step_rows[-20:]
        more = f"\n...and {len(step_rows) - len(shown)} earlier (see the auto-process log)" \
            if len(step_rows) > len(shown) else ""
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "Range step detected",
                                    f"{len(step_rows)} saved target face(s) have a range step:\n\n"
                                    + "\n".join(shown) + more, parent=self)
        box.setInformativeText("Part of each face sits at a different range from the rest. The points were "
                               "saved unchanged; the range_step columns of the auto-process log list them.")
        box.exec_()

    # --- manual box review ------------------------------------------------------------------
    def _review_reasons(self, ok: bool) -> list:
        """Why the current target needs its box drawn by hand (empty if it does not): it sits
        side by side with another target, or its face has a range step. A target's
        `manual_review: true/false` in the experiment YAML forces it on or off."""
        cfg = self.targets[self.target]
        override = cfg.get("manual_review")
        if override is False:
            return []
        reasons = ["marked manual_review in the experiment file"] if override else []
        neighbours = adjacent_targets(self.targets, self.target)
        if neighbours:
            reasons.append(f"side by side with {', '.join(map(str, neighbours))}")
        if ok and self.range_step:
            reasons.append(f"range step {range_step_text(self.range_step)}")
        return reasons

    def _make_review_item(self, bag, reasons: list, ok: bool, message: str) -> ReviewItem:
        """ReviewItem for the current target of the loaded bag: the points within
        REVIEW_HALF_SIZE of its face and of its predicted position, and a starting box about
        the face (or the predicted position). Worker thread: no widget access."""
        cloud = self._cloud_cache[2]
        pts = np.asarray(cloud.points)
        loc = self.location
        if ok:
            face = np.asarray(self.processed_cloud.points)
        elif loc is not None and loc.found and len(loc.face_idx):
            face = pts[loc.face_idx]
        else:
            face = None
        predicted = self._locator.predicted_centre(self.target)
        w, h = self.targets[self.target]["size"]
        if face is not None:
            # Box square-on to the face's plane when the face is a clean plane; else (one scan
            # line, or a noisy or stepped face, whose plane can be tilted by the scatter) square-on
            # to the line of sight
            normal, rms = review_box.plane_normal(face)
            axes = (review_box.frame_from_normal(normal, face.mean(axis=0))
                    if normal is not None and rms <= REVIEW_ALIGN_MAX_RMS
                    else review_box.beam_frame(face.mean(axis=0)))
            start_box = review_box.box_around(face, axes, REVIEW_BOX_PAD)
        else:
            start_box = review_box.box_at(predicted, review_box.beam_frame(predicted),
                                          [REVIEW_BOX_DEPTH, w / 2.0 + REVIEW_BOX_PAD, h / 2.0 + REVIEW_BOX_PAD])
        centres = [predicted] + ([face.mean(axis=0)] if face is not None else [])
        near = np.zeros(len(pts), dtype=bool)
        for c in centres:
            near |= np.all(np.abs(pts - c) <= REVIEW_HALF_SIZE, axis=1)
        if ok:
            auto = (f"Auto-process: {FIT_METHOD_LABELS.get(self.fit_method, self.fit_method)} fit, "
                    f"{self.processed_cloud.n_points} pts ({loc.summary()})")
        else:
            auto = f"Auto-process: nothing saved ({message})"
        return ReviewItem(bag=bag, target=self.target, target_index=self.current_target_index,
                          reasons=list(reasons), cloud=cloud.extract_points(np.where(near)[0], adjacent_cells=False),
                          start_box=start_box,
                          pose_text=self._locator.pose_text(), auto_result=auto)

    def _pending_review(self) -> list:
        return [item for item in self.review_queue if item.status == "pending"]

    def _update_review_button(self):
        n = len(self._pending_review())
        self.btn_review.setText(f"Review Set-Aside Targets ({n})")
        self.btn_review.setEnabled(bool(n) and not self.auto_running and self.review_index is None)

    def start_review(self):
        """Show each target set aside by auto-process for its box to be drawn (see ReviewItem)."""
        items = self._pending_review()
        if not items:
            self.status_label.setText("No targets are waiting for manual box review")
            return
        self._review_items, self._review_from_manual = items, False
        self._enter_review(True)
        self._show_review_item()

    def review_current_target(self):
        """Draw the current target's box by hand (manual stepping with Start / Next Target)."""
        if (self.auto_running or self.review_index is not None or not self.bag_queue
                or self.bag_index >= len(self.bag_queue) or self._locator is None):
            return
        bag = self.bag_queue[self.bag_index]
        ok = self.processed_cloud is not None
        reasons = self._review_reasons(ok) or ["selected by hand"]
        item = self._run_busy(self._make_review_item, bag, reasons, ok, self.extract_message)
        self._review_items, self._review_from_manual = [item], True
        self._enter_review(True)
        self._show_review_item()

    def _enter_review(self, on: bool):
        """Show the review panel and lock the other controls while reviewing (or undo that)."""
        self.review_index = 0 if on else None
        self.review_panel.setVisible(on)
        for button in self._locked_during_auto() + (self.btn_auto_process,):
            button.setEnabled(not on)
        if not on:
            self.plotter.clear_box_widgets()
            self.plotter.remove_actor(REVIEW_SCALE_ACTOR)
            self.plotter.disable_parallel_projection()
        self._update_review_button()

    def _review_item(self) -> ReviewItem:
        return self._review_items[self.review_index]

    def _show_review_item(self):
        """Draw the current review item's points coloured by return strength, with its box."""
        item = self._review_item()
        self.processed_cloud = None
        self._review_fitted = False
        self._review_box = {k: np.array(v, dtype=float) for k, v in item.start_box.items()}
        self.plotter.clear_box_widgets()
        self.plotter.clear()
        field = reflectivity_field(item.cloud.point_data.keys())
        self.plotter.add_mesh(item.cloud, scalars=field, cmap=FACE_CMAP, point_size=3.0,
                              render_points_as_spheres=False, name="review_points",
                              color=None if field else CONTEXT_COLOR,
                              scalar_bar_args={"title": field or "", "vertical": True} if field else None,
                              show_scalar_bar=bool(field))
        self._review_widget = review_box.make_widget(
            self.plotter, self._review_box, self._on_review_box,
            {"outline": REVIEW_BOX_COLOR, "handle": REVIEW_HANDLE_COLOR, "selected": REVIEW_FACE_COLOR},
            REVIEW_HANDLE_PIXELS)
        self._review_text("Drag the box to enclose only the target's face, then Fit Box or Accept & Save.")
        # Parallel projection: one distance scale holds across the view (no perspective)
        self.plotter.enable_parallel_projection()
        self._look_at(self._review_box["centre"])
        self.plotter.parallel_scale = 1.5 * float(np.max(self._review_box["half"][1:])) + 0.3
        self._add_review_scale()
        bag = item.bag
        self.status_label.setText(
            f"<b>Manual box review {self.review_index + 1}/{len(self._review_items)}</b><br>"
            f"<b>{bag.lidar_name}</b> trial {bag.trial} — {item.target}<br>"
            f"<font color='{RANGE_STEP_COLOR}'>Flagged: {'; '.join(item.reasons)}</font><br>"
            f"<small>{item.auto_result}</small>")

    def _add_review_scale(self):
        """Distance scale on the left and bottom of the view (and a scale bar), which follows
        the zoom."""
        self.plotter.remove_actor(REVIEW_SCALE_ACTOR)
        self.plotter.add_legend_scale(
            left_border_offset=70, bottom_border_offset=45, right_axis_visibility=False,
            top_axis_visibility=False, legend_visibility=False, color=REVIEW_SCALE_COLOR, number_minor_ticks=4,
            label_format="%.2f m", render=False)

    def _review_text(self, note: str):
        item = self._review_item()
        n_in = int(review_box.inside(np.asarray(item.cloud.points), self._review_box).sum())
        size = f"{review_box.describe(self._review_box)}; {n_in} pts inside"
        self.plotter.add_text(
            f"{item.bag.lidar_name} trial {item.bag.trial} {item.target} "
            f"({self.review_index + 1}/{len(self._review_items)}) - flagged: {'; '.join(item.reasons)}\n"
            f"{item.auto_result}\n{size}\n{note}",
            position="upper_left", font_size=9, name="review_text")

    def _look_at(self, focus: np.ndarray):
        """Camera on the sensor's side of `focus`, a little to the side and above, so the box
        depth (along the beam) can be seen and dragged."""
        beam = focus / np.linalg.norm(focus)
        side = np.cross([0.0, 0.0, 1.0], beam)
        side = side / np.linalg.norm(side) if np.linalg.norm(side) > 0 else np.array([0.0, 1.0, 0.0])
        eye = focus - VIEW_DISTANCE * beam + 0.5 * VIEW_DISTANCE * side + 0.35 * VIEW_DISTANCE * np.array([0, 0, 1.0])
        self.plotter.camera_position = [tuple(eye), tuple(focus), (0.0, 0.0, 1.0)]
        self.plotter.reset_camera_clipping_range()

    def _on_review_box(self, box):
        """Box widget moved or resized: remember it; the previous fit no longer applies."""
        self._review_box = box
        self._review_fitted = False
        self.plotter.remove_actor("review_face")
        self._review_text("Box changed: Fit Box to see the face it gives.")

    def _fit_review_box(self) -> tuple[bool, str]:
        """Fit the current review target to the points inside the box (worker thread)."""
        item = self._review_item()
        pts = np.asarray(item.cloud.points)
        inside = review_box.inside(pts, self._review_box)
        crop = item.cloud.extract_points(np.where(inside)[0], adjacent_cells=False)
        ok, message = self._split_and_fit(crop, item.target, "inside the box", keep_all=True)
        if ok:
            self.fit_detail += "; face selected with a manual box"
        return ok, message

    def review_align(self):
        """Turn the box square-on to the plane through the points inside it (size kept)."""
        if self.review_index is None:
            return
        pts = np.asarray(self._review_item().cloud.points)
        face = pts[review_box.inside(pts, self._review_box)]
        normal, rms = review_box.plane_normal(face)
        if normal is None:
            self._review_text(f"Cannot align: the {len(face)} points inside the box do not define a "
                              f"plane (too few, or one scan line). Rotate the box by hand.")
            self.plotter.render()
            return
        box = review_box.aligned_to(self._review_box, normal, face.mean(axis=0))
        review_box.set_widget_box(self._review_widget, box)
        self._on_review_box(box)
        self._review_text(f"Box aligned to the plane through the {len(face)} points inside it (RMS "
                          f"{100 * rms:.1f} cm): check its size, then Fit Box or Accept & Save.")
        self.plotter.render()

    def review_fit(self) -> bool:
        """Fit inside the box and draw the face kept; returns whether a face was fitted."""
        if self.review_index is None:
            return False
        ok, message = self._run_busy(self._fit_review_box)
        self._review_fitted = True
        self.plotter.remove_actor("review_face")
        if ok:
            self.plotter.add_mesh(self.processed_cloud, color=REVIEW_FACE_COLOR, point_size=6.0,
                                  render_points_as_spheres=True, name="review_face")
            note = (f"Fit: {FIT_METHOD_LABELS.get(self.fit_method, self.fit_method)}, "
                    f"{self.processed_cloud.n_points} pts ({self.fit_detail})")
            if self.range_step:
                note += f"\nRANGE STEP {range_step_text(self.range_step)}"
            self._review_text(note + "\nAccept & Save keeps this face (magenta).")
        else:
            self._review_text(f"No face fitted: {message}\nAdjust the box, or Skip Target.")
        self.plotter.render()
        return ok

    def review_accept(self):
        """Save the face fitted inside the box and show the next target."""
        if self.review_index is None:
            return
        ok = self.processed_cloud is not None if self._review_fitted else self.review_fit()
        if not ok:
            QtWidgets.QMessageBox.warning(self, "Nothing to save",
                                          "No target face was fitted inside the box. Adjust the box, "
                                          "or use Skip Target to save nothing for this target.")
            return
        item = self._review_item()
        item.box = self._review_box
        self._run_busy(self._save_target, item.bag, item.target, item.pose_text, item)
        item.status = "saved"
        print(f"Saved {item.bag.lidar_name} trial {item.bag.trial} {item.target} from a manual box "
              f"({self.processed_cloud.n_points} pts)")
        self._next_review_item()

    def review_skip(self):
        """Save nothing for this target: it is recorded as skipped in review for the report."""
        if self.review_index is None:
            return
        item = self._review_item()
        self.processed_cloud = None
        self.extract_failure_kind = "manual_skip"
        self.extract_message = f"skipped in manual box review (flagged: {'; '.join(item.reasons)})"
        self._run_busy(self._save_target, item.bag, item.target, item.pose_text)
        item.status = "skipped"
        self._next_review_item()

    def review_stop(self):
        """Leave the remaining targets for later (Review Set-Aside Targets resumes)."""
        if self.review_index is not None:
            self._finish_review(stopped=True)

    def _next_review_item(self):
        self.review_index += 1
        if self.review_index >= len(self._review_items):
            self._finish_review(stopped=False)
        else:
            self._show_review_item()

    def _finish_review(self, stopped: bool):
        """Leave review mode, log what was done, and (after a full review of set-aside targets)
        offer to evaluate repeatability."""
        done = [item for item in self._review_items if item.status != "pending"]
        self.review_queue = [item for item in self.review_queue if item.status == "pending"]
        from_manual = self._review_from_manual
        self._enter_review(False)
        self._review_items = []
        if done:
            log_dir = Path.cwd() / "results" / Path(self.experiment_file).stem
            log_dir.mkdir(parents=True, exist_ok=True)
            # One log per day: sessions (a review stopped and resumed) append to it
            log_path = log_dir / f"manual_review_log_{datetime.datetime.now():%Y%m%d}.csv"
            pd.DataFrame([{"reviewed": datetime.datetime.now().isoformat(timespec="seconds"),"lidar_name": i.bag.lidar_name, "trial": i.bag.trial, "target": i.target,
                           "status": i.status, "flagged_for": "; ".join(i.reasons),
                           **({k: " ".join(f"{v:.3f}" for v in np.ravel(val))
                               for k, val in review_box.to_record(i.box).items()} if i.box else {}),
                           "auto_result": i.auto_result, "bag": str(i.bag.path)} for i in done]
                         ).to_csv(log_path, index=False, mode="a", header=not log_path.exists())
            print(f"Manual review log: {log_path}")
        n_saved = sum(item.status == "saved" for item in done)
        summary = f"Manual box review: {n_saved} saved, {len(done) - n_saved} skipped"
        print(summary)

        if from_manual:
            # Manual stepping: a reviewed target is done, so go on to the next one
            if done:
                self._advance()
            self.plot_current_target()
            return
        self.plot_current_target()
        pending = len(self._pending_review())
        if stopped:
            self.status_label.setText(self.status_label.text()
                                      + f"<br><i>{summary}; {pending} still waiting for review</i>")
            return
        answer = QtWidgets.QMessageBox.question(
            self, "Manual box review finished",
            f"{summary}.\n\nEvaluate repeatability of {Path(self.experiment_file).stem} now?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes)
        if answer == QtWidgets.QMessageBox.Yes:
            self.process_repeatability()

    def _location_log_fields(self) -> dict:
        """Where the current target's face was found and the trial pose, for the auto-process log."""
        loc, locator = self.location, self._locator
        fields = {"face_found": bool(loc and loc.found), "face_x": "", "face_y": "", "face_z": "",
                  "face_range": "", "offset_x": "", "offset_y": "", "offset_z": "",
                  "trial_yaw_deg": "", "trial_pitch_deg": ""}
        if locator is not None and locator.pose_refs:
            fields["trial_yaw_deg"] = round(float(np.degrees(locator.yaw)), 3)
            fields["trial_pitch_deg"] = round(float(np.degrees(locator.pitch)), 3)
        if loc is not None and loc.found:
            fields.update(face_x=round(float(loc.centre[0]), 3), face_y=round(float(loc.centre[1]), 3),
                          face_z=round(float(loc.centre[2]), 3), face_range=round(loc.range_m, 3),
                          offset_x=round(float(loc.offset_m[0]), 3), offset_y=round(float(loc.offset_m[1]), 3),
                          offset_z=round(float(loc.offset_m[2]), 3))
        return fields

    def _progress(self, prefix: str):
        """Progress callback for the analyzers (runs in the worker thread: it only sets the
        note _run_busy shows in the status line)."""
        def update(done, total):
            self._busy_note = f"reading trial {done + 1}/{total}"
        return update

    def _run_analysis(self, prefix: str, run) -> None:
        """Run an analyzer in the background with the buttons disabled; report the result or the error."""
        self.status_label.setText(prefix)
        try:
            pdf_path = self._run_busy(run, self._progress(prefix))
        except Exception as e:  # surface any analysis failure to the user instead of the terminal only
            print(f"{prefix} failed: {e}")
            self.status_label.setText(f"<b>{prefix} failed</b><br>{e}")
            QtWidgets.QMessageBox.warning(self, "Analysis failed", str(e))
            return
        print(f"Report saved at: {pdf_path}")
        self.status_label.setText(f"<b>Report saved</b><br><small>{pdf_path}</small>")
        QtWidgets.QMessageBox.information(self, "Report saved", f"Report saved to:\n{pdf_path}")

    def process_repeatability(self):
        """Baseline repeatability (protocol §1-§3) of the loaded experiment's repeated trials."""
        if not self.experiment_file:
            print("Please select an experiment YAML file first.")
            self.status_label.setText("Load an experiment first: its results are evaluated")
            return

        results_dir = Path.cwd() / "results" / Path(self.experiment_file).stem
        pending = self._pending_review()
        if pending:
            answer = QtWidgets.QMessageBox.question(
                self, "Targets awaiting manual review",
                f"{len(pending)} set-aside target(s) have not been reviewed yet; they are left out of "
                f"the report.\n\nEvaluate repeatability anyway?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if answer != QtWidgets.QMessageBox.Yes:
                return
        analyzer = LiDARRepeatabilityAnalyzer(root_dir=str(results_dir), experiment_file=self.experiment_file,
                                              chart_lidars=REPORT_CHART_LIDARS, type_b_file=str(TYPE_B_FILE),
                                              mount_offsets_file=str(MOUNT_OFFSETS_FILE))
        self._run_analysis(f"Evaluating repeatability of {results_dir.name}", analyzer.run)

    def compare_to_baseline(self):
        """Changed-condition comparison (protocol §4-§5) against a baseline experiment's results.

        Asks for the baseline results folder, then the changed-condition results folder (preselected
        to the loaded experiment's results). The report is saved in the changed-condition folder.
        """
        options = QtWidgets.QFileDialog.Options() | QtWidgets.QFileDialog.DontUseNativeDialog
        baseline_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select BASELINE results folder (results/<experiment>)", _start_dir(RESULTS_START_DIR),
            options=options)
        if not baseline_dir:
            return
        loaded = Path.cwd() / "results" / Path(self.experiment_file).stem if self.experiment_file else None
        changed_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select CHANGED-CONDITION results folder (results/<experiment>)",
            _start_dir(loaded if loaded and loaded.is_dir() else RESULTS_START_DIR), options=options)
        if not changed_dir:
            return
        if Path(changed_dir).resolve() == Path(baseline_dir).resolve():
            QtWidgets.QMessageBox.warning(self, "Same folder", "Choose different baseline and changed folders.")
            return

        # Target names, ranges and reflectivities: the loaded experiment, else a cfg/<folder name>.yaml
        experiment_file = self.experiment_file
        if not experiment_file:
            for name in (Path(changed_dir).name, Path(baseline_dir).name):
                candidate = EXPERIMENT_START_DIR / f"{name}.yaml"
                if candidate.exists():
                    experiment_file = str(candidate)
                    break

        analyzer = ExperimentComparisonAnalyzer(baseline_dir, changed_dir, experiment_file=experiment_file,
                                                type_b_file=str(TYPE_B_FILE), chart_lidars=REPORT_CHART_LIDARS,
                                                mount_offsets_file=str(MOUNT_OFFSETS_FILE))
        self._run_analysis(f"Comparing {Path(changed_dir).name} to {Path(baseline_dir).name}", analyzer.run)

    def _load_bag_cloud(self, bag, topic):
        """Read a bag once and reuse its merged cloud for every target. Every target's face
        is located once per bag (see target_locator), which also estimates the trial pose.
        Runs in the worker thread (see _run_busy): no widget access."""
        if self._cloud_cache is None or self._cloud_cache[:2] != (bag.path, topic) or self._locator is None:
            print(f"Reading {bag.path.name} ({topic})...")
            self._cloud_cache = self._locator = None  # release the previous bag before loading the next
            self._busy_note = f"Reading {bag.path.name}"
            cloud = ROSPointCloudLoader(str(bag.path)).read_clouds(topic, True)
            self._cloud_cache = (bag.path, topic, cloud)
            self._busy_note = "Locating target faces"
            self._locator = BagTargetLocator(cloud, self.targets)
            self._locator.locate_all()
            print(f"{bag.lidar_name} trial {bag.trial}: {self._locator.pose_text()}")
        return self._cloud_cache[2]

    def plot_current_target(self):
        self.plotter.clear()

        if self.bag_index >= len(self.bag_queue):
            self.processed_cloud = None
            print("All bags processed")
            self._cloud_cache = None
            self.status_label.setText("<b>All bags and targets processed</b>")
            self.plotter.add_text(
                "All bags processed!", position="lower_edge", font_size=12
            )
            return

        ok, message = self._extract_current_target()
        self._render_current_target(ok, message)

    def _render_current_target(self, ok: bool, message: str, spheres: bool = True):
        """Draw the result of the last _extract_current_target() call: the saved face points
        coloured by return strength over the surrounding 3 m cube of points in light grey,
        seen from the sensor's side. When no face was extracted, the cube about the face (or
        about the predicted position, if no face was found) is still shown.

        :param spheres: render face points as spheres (nicer, slower); auto-process passes False
        """
        self.plotter.clear()
        context = self.context_cloud
        if context is not None and context.n_points:
            self.plotter.add_mesh(context, color=CONTEXT_COLOR, opacity=CONTEXT_OPACITY,
                                  point_size=2.0, render_points_as_spheres=False,
                                  label="3 m surroundings")
        pose = self._locator.pose_text() if self._locator else ""
        if not ok:
            self.plotter.add_text(
                f"No target points saved ({message}).\nNext Target skips without saving.\n{pose}",
                position="upper_left", font_size=9,
            )
            self._flag_for_manual_box(ok)
            self._view_along_beam()
            return

        field = reflectivity_field(self.processed_cloud.point_data.keys())
        self.plotter.add_mesh(
            self.processed_cloud,
            scalars=field,
            cmap=FACE_CMAP,
            point_size=4.0 if spheres else 3.0,
            render_points_as_spheres=spheres,
            scalar_bar_args={"title": field or "", "vertical": True} if field else None,
            show_scalar_bar=bool(field),
        )
        self.plotter.add_text(
            f"Fit: {FIT_METHOD_LABELS.get(self.fit_method, self.fit_method)} ({self.fit_detail})\n"
            f"{self.location.summary()}\n{pose}",
            position="upper_left", font_size=9,
        )
        if self.range_step:
            self.plotter.add_text(f"RANGE STEP {range_step_text(self.range_step)}",
                                  position="lower_left", font_size=10, color=RANGE_STEP_COLOR)
            self.status_label.setText(self.status_label.text() + self._range_step_html(self.range_step))
        self._flag_for_manual_box(ok)
        self._view_along_beam()

    def _flag_for_manual_box(self, ok: bool):
        """When stepping by hand, point out a target that needs its box drawn (see _review_reasons)."""
        if self.auto_running:
            return
        reasons = self._review_reasons(ok)
        if reasons:
            self.status_label.setText(
                self.status_label.text() + f"<br><b><font color='{RANGE_STEP_COLOR}'>Needs a manual box "
                f"({'; '.join(reasons)}): use Select Box Manually</font></b>")

    def _view_along_beam(self):
        """Point the camera at the face (or predicted position) from the sensor's side, so the
        face is seen square-on with its surroundings around it."""
        loc = self.location
        if loc is None or self._locator is None:
            self.plotter.reset_camera()
            return
        focus = loc.centre if loc.found else self._locator.predicted_centre(loc.name)
        beam = focus / np.linalg.norm(focus)
        self.plotter.camera_position = [tuple(focus - VIEW_DISTANCE * beam), tuple(focus), (0.0, 0.0, 1.0)]
        self.plotter.reset_camera_clipping_range()

    def _extract_current_target(self) -> tuple[bool, str]:
        """Extract the current target from the current bag into self.processed_cloud.

        :return: (success, reason when unsuccessful)
        """
        self.processed_cloud = self.context_cloud = self.location = None
        self.fit_method = self.fit_detail = ""
        self.extract_message = self.extract_failure_kind = ""
        self.range_step = None
        bag = self.bag_queue[self.bag_index]
        topic = self.lidar_topics[bag.lidar_name]
        lidar_bags = self.bag_groups[bag.lidar_name]

        self.target = list(self.targets)[self.current_target_index]
        [target_w, target_h] = self.targets[self.target]["size"]

        progress = (
            f"<b>{bag.lidar_name}</b> — trial {bag.trial} "
            f"({lidar_bags.index(bag) + 1}/{len(lidar_bags)})<br>"
            f"{self.target} ({self.current_target_index + 1}/{self.num_targets})<br>"
            f"Bag {self.bag_index + 1}/{len(self.bag_queue)} overall<br>"
            f"<small>{bag.path.name} · {topic}</small>"
        )
        self.status_label.setText(progress)
        print(
            f"Processing {bag.lidar_name} trial {bag.trial}, "
            f"target [{self.current_target_index + 1} / {self.num_targets}]"
        )
        return self._run_busy(self._extract_target, bag, topic, target_w, target_h)

    def _extract_target(self, bag, topic, target_w, target_h) -> tuple[bool, str]:
        """Locate, crop and fit self.target in the bag (worker thread: no widget access).

        :return: (success, reason when unsuccessful)
        """
        # 1. The target face located in this bag (see target_locator): no search box
        bag_cloud = self._load_bag_cloud(bag, topic)
        self.location = self._locator.locations[self.target]
        if len(self.location.context_idx):
            self.context_cloud = bag_cloud.extract_points(self.location.context_idx, adjacent_cells=False)
        if not self.location.found:
            self.extract_failure_kind = "no_target_points"
            self.extract_message = self.location.message
            print(f"No target extracted for {self.target}: {self.extract_message}")
            return False, self.extract_message
        raw_target_subset = bag_cloud.extract_points(self.location.crop_idx, adjacent_cells=False)
        ok, message = self._split_and_fit(raw_target_subset, self.target, "around the target face")
        if ok:
            self.fit_detail += f"; {self.location.summary()}"
        return ok, message

    def _split_and_fit(self, crop, target, where: str, keep_all: bool = False) -> tuple[bool, str]:
        """Reflectivity split and plane fit of `target`'s crop into self.processed_cloud,
        self.fit_method, self.fit_detail and self.range_step; on failure self.extract_message
        and self.extract_failure_kind (worker thread: no widget access).

        :param where: where the crop came from, for the too-few-points message
        :param keep_all: the crop is a hand-selected face (manual box): keep every point, with
            no reflectivity split or face segmentation (see fit_selected_points)
        :return: (success, reason when unsuccessful)
        """
        self.processed_cloud = self.range_step = None
        self.fit_method = self.fit_detail = ""
        target_w, target_h = self.targets[target]["size"]

        # 2. When an adjacent target has a clearly different reflectivity, keep only the
        #    return-strength class that matches this target (no-op otherwise)
        n_crop = crop.n_points
        split_note = ""
        if not keep_all:
            crop, split_note = separate_by_reflectivity(
                crop,
                self.targets[target].get("reflectivity"),
                adjacent_target_reflectivities(self.targets, target),
            )
        if split_note:
            print(f"{target}: {split_note}")

        # 3. Automatically clean noisy outliers using IRLS plane fitting
        try:
            if crop.n_points < MIN_TARGET_POINTS:
                raise ValueError(f"only {crop.n_points} points "
                                 f"{'after the reflectivity split' if crop.n_points < n_crop else where}")
            if keep_all:
                self.processed_cloud, plane_params = fit_selected_points(crop)
            else:
                self.processed_cloud, plane_params = fit_plane_irls(
                    cloud=crop,
                    loss_function="tukey",
                    target_height=target_h,
                    target_width=target_w,
                )
            if self.processed_cloud.n_points == 0:
                raise TargetFitError("no points left after plane fitting")
        except (ValueError, IndexError) as e:
            # TargetFitError: points found but no plane, ring-line or fixed-beam fit could be made.
            # Otherwise the target is not visible to this lidar (e.g. outside its FOV).
            self.processed_cloud = None
            self.extract_failure_kind = "fit_failed" if isinstance(e, TargetFitError) else "no_target_points"
            self.extract_message = f"{e}; {split_note}" if split_note else str(e)
            print(f"No target extracted for {target}: {self.extract_message}")
            return False, self.extract_message

        self.fit_method = plane_params["fit_method"]
        self.fit_detail = plane_params["fit_detail"] + (f"; {split_note}" if split_note else "")
        if self.fit_method != "plane":
            print(f"{target}: {FIT_METHOD_LABELS.get(self.fit_method, self.fit_method)} fallback "
                  f"({self.fit_detail})")
        self.range_step = detect_range_step(self.processed_cloud)
        return True, ""
