import os
import json
import time
import datetime
import threading
import yaml
import numpy as np
import pandas as pd
import pyvista as pv
from PyQt5 import QtWidgets, QtCore
from pyvistaqt import QtInteractor
from pathlib import Path

from .target_processing import (fit_plane_irls, TargetFitError, FIT_METHOD_LABELS,
                                adjacent_target_reflectivities, separate_by_reflectivity,
                                reflectivity_field, detect_range_step, range_step_text)
from .target_locator import BagTargetLocator
from .rosbag_loader import ROSPointCloudLoader
from .export_results import save_data
from .repeatability_processor import LiDARRepeatabilityAnalyzer
from .comparison_processor import ExperimentComparisonAnalyzer
from .bag_discovery import discover_bags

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
        # (bag_index, target index) where auto-process last stopped on a range step: resuming
        # there does not stop again on the same target
        self._range_step_stop_at = None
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

        # Pause auto-process on a face with a two-level range step, for review (can be toggled mid-run)
        self.chk_stop_on_step = QtWidgets.QCheckBox("Stop auto-process on a range step")
        self.chk_stop_on_step.setToolTip(
            "Stop at a target whose face points sit at two range levels (part of the face a few cm\n"
            "or more nearer than the rest). The target is still saved; resuming continues from it.")
        self.chk_stop_on_step.setChecked(False)
        control_layout.addWidget(self.chk_stop_on_step)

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
                self.btn_compare)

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
        self.experiment_file = fileName
        if fileName:
            print(f"Loaded experiment file: {fileName}")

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

        with open(self.experiment_file, "r") as yaml_file:
            yaml_data = yaml.safe_load(yaml_file)
            self.key_name, self.targets = next(iter(yaml_data.items()))
            self.num_targets = len(self.targets)

        # Process all trials of one lidar before moving on to the next lidar
        self.bag_queue = []
        for lidar_name, bags in self.bag_groups.items():
            if lidar_name not in self.lidar_topics:
                print(f"Skipping {lidar_name}: no topic selected")
                continue
            self.bag_queue.extend(bags)

        self.bag_index = 0
        self.current_target_index = 0
        self._range_step_stop_at = None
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
        """Save the current target's extracted points; returns False if there were none.

        When nothing was extracted, a fit_failure_<trial>.json record with the reason is
        written instead so the repeatability report can list the failure.
        """
        bag = self.bag_queue[self.bag_index]
        exp_stem = Path(self.experiment_file).stem
        target = str(self.target).strip("/\\")
        target_dir = Path.cwd() / "results" / exp_stem / bag.lidar_name / target

        if self.processed_cloud is None:
            print(f"No points saved for {bag.lidar_name} trial {bag.trial} {self.target}")
            target_dir.mkdir(parents=True, exist_ok=True)
            record = {
                "lidar_id": bag.lidar_name,
                "target": target,
                "trial": bag.trial,
                "failure_kind": self.extract_failure_kind,
                "reason": self.extract_message,
                "trial_pose": self._locator.pose_text() if self._locator else "",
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
        return True

    def _advance(self):
        self.current_target_index += 1
        if self.current_target_index >= self.num_targets:
            self.current_target_index = 0
            self.bag_index += 1

    def _locked_during_auto(self) -> tuple:
        return (self.btn_load_experiment, self.btn_load_bag, self.btn_select_topic, self.btn_start,
                self.btn_next_target, self.btn_process_repeatability, self.btn_compare)

    def toggle_auto_process(self):
        if self.auto_running:
            # Stop takes effect after the current target finishes
            self.auto_stop_requested = True
            self.btn_auto_process.setText("Stopping...")
            return
        self.auto_process()

    def auto_process(self):
        """Save every remaining target without review, from the current position onward.

        A per-target log (saved / skipped and why) is written next to the results so
        unreviewed extractions can be audited afterwards.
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
        step_rows = []      # targets with a range step, for the end-of-run notice
        stopped_on_step = None
        try:
            while self.bag_index < len(self.bag_queue) and not self.auto_stop_requested:
                bag = self.bag_queue[self.bag_index]
                QtWidgets.QApplication.processEvents()  # keep the window responsive / see Stop
                ok, message = self._extract_current_target()
                if self.chk_auto_preview.isChecked():
                    self._render_current_target(ok, message, spheres=False)
                    self.plotter.render()
                QtWidgets.QApplication.processEvents()
                saved = self._run_busy(self._save_current_target)  # records the failure when not ok
                step = self.range_step if saved else None
                log_rows.append({
                    "lidar_name": bag.lidar_name,
                    "trial": bag.trial,
                    "target": self.target,
                    "status": "saved" if saved else "skipped",
                    "points": self.processed_cloud.n_points if saved else 0,
                    "fit_method": self.fit_method if saved else "",
                    "detail": self.fit_detail if saved else message,
                    "range_step_cm": round(step["step_m"] * 100, 2) if step else "",
                    "range_step_detail": range_step_text(step) if step else "",
                    **self._location_log_fields(),
                    "bag": str(bag.path),
                })
                if step:
                    where = f"{bag.lidar_name} trial {bag.trial} {self.target}"
                    step_rows.append(f"{where}: {range_step_text(step)}")
                    print(f"Range step on {where}: {range_step_text(step)}")
                    position = (self.bag_index, self.current_target_index)
                    if self.chk_stop_on_step.isChecked() and position != self._range_step_stop_at:
                        # Stay on this target so it is shown for review; it is already saved
                        self._range_step_stop_at = position
                        stopped_on_step = where
                        break
                    if not self.chk_auto_preview.isChecked():
                        self.status_label.setText(self.status_label.text() + self._range_step_html(step))
                self._advance()
        finally:
            self.auto_running = False
            self.btn_auto_process.setText("Auto-Process Remaining")
            for button in self._locked_during_auto():
                button.setEnabled(True)
            self.btn_auto_process.setEnabled(True)

        stopped = bool(stopped_on_step) or (self.auto_stop_requested and self.bag_index < len(self.bag_queue))
        n_saved = sum(r["status"] == "saved" for r in log_rows)
        summary = f"Auto-process {'stopped' if stopped else 'finished'}: {n_saved} saved, {len(log_rows) - n_saved} skipped"
        if step_rows:
            summary += f", {len(step_rows)} with a range step"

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
        # Show where processing paused (or the finished screen) for manual review
        self.plot_current_target()
        if stopped_on_step:
            self.status_label.setText(self.status_label.text()
                                      + "<br><i>Auto-process stopped here on a range step (target saved; "
                                      "Next Target or Auto-Process continues)</i>")
        elif stopped:
            self.status_label.setText(self.status_label.text() + "<br><i>Auto-process stopped here</i>")
        if step_rows:
            self._notify_range_steps(step_rows, stopped_on_step)

    def _range_step_html(self, step: dict) -> str:
        return f'<br><b><font color="{RANGE_STEP_COLOR}">Range step {range_step_text(step)}</font></b>'

    def _notify_range_steps(self, step_rows: list, stopped_on: str | None):
        """Message box listing the auto-processed targets whose faces have a range step."""
        shown = step_rows[-20:]
        more = f"\n...and {len(step_rows) - len(shown)} earlier (see the auto-process log)" \
            if len(step_rows) > len(shown) else ""
        head = (f"Auto-process stopped on a range step at {stopped_on}.\n\n" if stopped_on else
                f"{len(step_rows)} saved target face(s) have a range step:\n\n")
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "Range step detected",
                                    head + "\n".join(shown) + more, parent=self)
        box.setInformativeText("Part of each face sits at a different range from the rest. The points were "
                               "saved unchanged; the range_step columns of the auto-process log list them.")
        box.exec_()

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
        self._view_along_beam()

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

        # 2. When an adjacent target has a clearly different reflectivity, keep only the
        #    return-strength class that matches this target (no-op otherwise)
        n_crop = raw_target_subset.n_points
        raw_target_subset, split_note = separate_by_reflectivity(
            raw_target_subset,
            self.targets[self.target].get("reflectivity"),
            adjacent_target_reflectivities(self.targets, self.target),
        )
        if split_note:
            print(f"{self.target}: {split_note}")

        # 3. Automatically clean noisy outliers using IRLS plane fitting
        try:
            if raw_target_subset.n_points < MIN_TARGET_POINTS:
                where = ("after the reflectivity split" if raw_target_subset.n_points < n_crop
                         else "around the target face")
                raise ValueError(f"only {raw_target_subset.n_points} points {where}")
            self.processed_cloud, plane_params = fit_plane_irls(
                cloud=raw_target_subset,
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
            print(f"No target extracted for {self.target}: {self.extract_message}")
            return False, self.extract_message

        self.fit_method = plane_params["fit_method"]
        self.fit_detail = (plane_params["fit_detail"] + (f"; {split_note}" if split_note else "")
                           + f"; {self.location.summary()}")
        if self.fit_method != "plane":
            print(f"{self.target}: {FIT_METHOD_LABELS.get(self.fit_method, self.fit_method)} fallback "
                  f"({self.fit_detail})")
        self.range_step = detect_range_step(self.processed_cloud)
        return True, ""
