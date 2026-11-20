"""Main application window: wires DAQ engine, analyzer, recorder and views."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, QTimer, Signal
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QMainWindow, QMessageBox, QTabWidget, QWidget,
)

from .. import __app_name__, __version__
from ..config import (
    AppConfig, ChannelConfig, channels_from_detected, default_channel_template,
)
from ..daq.engine import (
    AcquisitionEngine, ConnectResult, auto_connect, unreachable_chassis,
)
from ..daq.playback import PlaybackBackend, RecordingData, load_recording
from ..dsp.analysis import StreamingAnalyzer
from ..recorder import StreamRecorder
from . import theme
from ..applog import log
from ..rig import HAMMER_LABEL, Rig
from .health_view import HealthView
from .rig_dialog import RigDialog
from .trigger_view import TriggerView
from .impact_view import ImpactView
from .ods_view import OdsView
from .panels import Sidebar
from .views import (
    EnvelopeView, FrfView, MetricsView, OctaveView, SpectrogramView,
    SpectrumView, TimeSeriesView,
)

GUI_TICK_MS = 60


def _differs(stored: list[dict], mapped: list[ChannelConfig]) -> bool:
    """True if a file's own channel map places inputs differently than ``mapped``."""
    for s, m in zip(stored, mapped):
        vec = s.get("axis_vec")
        if vec is None:
            v = [0.0, 0.0, 0.0]
            v["XYZ".index(s.get("direction", "Z"))] = float(s.get("sign", 1))
            vec = v
        if int(s.get("point", 0)) != m.point or not np.allclose(vec, m.vector()):
            return True
    return False


class MainWindow(QMainWindow):
    _connect_finished = Signal(object, bool)  # (ConnectResult, was_auto)

    def __init__(self, cfg: AppConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.setWindowTitle(f"{__app_name__} {__version__} — NI cDAQ Real-Time Vibration Analysis")
        self.resize(1720, 1000)

        self.engine: AcquisitionEngine | None = None
        self.analyzer: StreamingAnalyzer | None = None
        self.recorder = StreamRecorder(Path("recordings"))
        self._read_mark = 0
        self._t_start = 0.0

        # -- layout ------------------------------------------------------
        self.sidebar = Sidebar(cfg)
        self.tabs = QTabWidget()
        self.view_time = TimeSeriesView()
        self.view_spec = SpectrumView()
        self.view_sgram = SpectrogramView()
        self.view_octave = OctaveView()
        self.view_env = EnvelopeView()
        self.view_frf = FrfView()
        self.view_ods = OdsView()
        self.view_impact = ImpactView()
        self.view_metrics = MetricsView()
        self.view_health = HealthView()
        self.view_trigger = TriggerView()
        self.tabs.addTab(self.view_time, "Time Series")
        self.tabs.addTab(self.view_spec, "FFT Spectrum")
        self.tabs.addTab(self.view_sgram, "Spectrogram")
        self.tabs.addTab(self.view_octave, "Octave")
        self.tabs.addTab(self.view_env, "Envelope")
        self.tabs.addTab(self.view_frf, "FRF / Coherence")
        self.tabs.addTab(self.view_ods, "ODS / Modes")
        self.tabs.addTab(self.view_impact, "Impact Test")
        self.tabs.addTab(self.view_trigger, "Trigger")
        self.tabs.addTab(self.view_metrics, "Metrics")
        self.tabs.addTab(self.view_health, "DAQ Health")

        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.sidebar)
        lay.addWidget(self.tabs, stretch=1)
        self.setCentralWidget(central)
        self.statusBar().showMessage("Ready — select source and press Start Streaming")

        # -- wiring --------------------------------------------------------
        self.sidebar.start_requested.connect(self.start_streaming)
        self.sidebar.stop_requested.connect(self.stop_streaming)
        self.sidebar.record_toggled.connect(self.toggle_record)
        self.sidebar.analysis_changed.connect(self.apply_analysis_settings)
        self.sidebar.channels_changed.connect(self.refresh_channel_dependent_ui)
        self.sidebar.detect_requested.connect(self.detect_hardware)
        self.sidebar.default_requested.connect(self.load_default_channels)
        self.sidebar.save_config.connect(self.save_config)
        self.sidebar.load_config.connect(self.load_config)
        self.sidebar.open_file_requested.connect(self.open_recording)
        self.sidebar.source_box.currentIndexChanged.connect(self._on_source_changed)
        self.view_ods.channels_mapped.connect(self._on_channels_mapped)
        self.view_impact.rig_setup_requested.connect(self.open_rig_dialog)
        self.view_ods.rig_requested.connect(self.open_rig_dialog)
        self.view_ods.video_requested.connect(self.open_ods_video)
        self.view_ods.magnify_requested.connect(self.open_magnify)
        self.view_impact.mode_frequency_selected.connect(self._show_mode_in_ods)
        self.view_impact.resonance_requested.connect(self.open_resonance)
        self.view_trigger.start_stream_requested.connect(self._start_for_trigger)
        self.view_trigger.open_recording_requested.connect(self._open_capture)
        self.playback: RecordingData | None = None

        self.view_spec.reset_btn.clicked.connect(
            lambda: self.analyzer.reset_averaging() if self.analyzer else None)

        self.timer = QTimer(self)
        self.timer.setInterval(GUI_TICK_MS)
        self.timer.timeout.connect(self.on_tick)

        self._connect_finished.connect(self._on_connect_finished)
        self._connecting = False

        # Populate the table immediately, then look for hardware in the
        # background (network chassis reservation can take a few seconds).
        if not cfg.channels:
            cfg.channels = default_channel_template()
        self.sidebar.load_from_config(cfg)
        self.view_ods.set_geometry_dict(cfg.geometry)
        self.rig: Rig | None = None
        self._detected: list[str] = []
        self._restore_rig()
        if not cfg.acquisition.simulate:
            QTimer.singleShot(300, lambda: self.detect_hardware(auto=True))

    # ------------------------------------------------------------------
    def refresh_channel_dependent_ui(self) -> None:
        self.sidebar.apply_to_config(self.cfg)
        enabled = self.cfg.enabled_channels()
        labels = [c.label for c in enabled]
        for view in (self.view_time, self.view_spec, self.view_sgram,
                     self.view_octave, self.view_env, self.view_frf, self.view_metrics):
            view.set_channels(labels)
        self.view_ods.set_channel_configs(enabled)
        self.view_impact.set_channel_configs(enabled)
        self.view_health.set_channel_configs(enabled)
        self.view_trigger.set_channels(labels)
        run_meta = {"channel_map": [asdict(c) for c in enabled],
                    "geometry": self.view_ods.geometry_dict()}
        self.recorder.extra_meta = run_meta
        self.view_trigger.ctrl.extra_meta = run_meta
        self.sidebar.set_channel_count(len(enabled), len(self.cfg.channels))

    # -- device auto-connect ---------------------------------------------
    def detect_hardware(self, auto: bool = False) -> None:
        """Scan for DAQ hardware; reserve network chassis if needed (async)."""
        if self._connecting:
            return
        self._connecting = True
        self.sidebar.detect_btn.setEnabled(False)
        self.sidebar.set_device_info("Connecting… scanning NI-DAQmx devices")
        self.statusBar().showMessage("Connecting to DAQ hardware…")

        def worker() -> None:
            try:
                result = auto_connect(reserve=True, prefer_iepe=True)
            except Exception as exc:  # defensive: never kill the GUI thread
                result = ConnectResult(messages=[f"auto-connect crashed: {exc}"])
            self._connect_finished.emit(result, auto)

        threading.Thread(target=worker, daemon=True, name="daq-connect").start()

    def _on_connect_finished(self, res: ConnectResult, was_auto: bool) -> None:
        self._connecting = False
        self.sidebar.detect_btn.setEnabled(True)

        if not res.ok:
            self.sidebar.set_device_info(res.summary(), connected=False)
            if was_auto:
                # Silent fallback at startup: keep the app usable without HW.
                self.sidebar.source_box.setCurrentIndex(1)
                self.statusBar().showMessage(
                    "No DAQ hardware found — Simulation mode (press Connect DAQ to retry)")
            else:
                QMessageBox.warning(
                    self, "Connect DAQ",
                    "No NI-DAQmx AI channels found.\n\n"
                    + "\n".join(res.messages[-3:] or ["Check device power / Ethernet link."])
                    + "\n\nYou can keep working in Simulation mode.")
            return

        # Success: map channels and switch to hardware source (idle only).
        if self.engine is None or not self.engine.running:
            self._detected = list(res.channels)
            if self.rig is None:                 # the remembered rig did not come up at start: try again now
                self._restore_rig()
            self.cfg.channels = (self.rig.to_channels(res.channels) if self.rig
                                 else channels_from_detected(res.channels))
            self.sidebar.channel_table.load(self.cfg.channels)
            self.sidebar.source_box.setCurrentIndex(0)
            self.refresh_channel_dependent_ui()
            log(f"DAQ connected: {len(res.channels)} inputs; rig {self.rig.name if self.rig else 'NONE'}; "
                f"first channels {[c.label for c in self.cfg.channels[:3]]}; "
                f"impact hammer {self.view_impact.hammer_box.currentText()}")
        self.sidebar.set_device_info(res.summary(), connected=True)
        note = " · chassis reserved" if res.reserved else ""
        if res.added:
            note += f" · new chassis registered: {', '.join(res.added)}"
        self.statusBar().showMessage(
            f"DAQ connected: {len(res.chassis)} chassis, "
            f"{len(res.channels)} AI channels mapped{note}")

    def load_default_channels(self) -> None:
        log("Default 18ch pressed: channel table replaced by the default template")
        self.cfg.channels = default_channel_template()
        self.sidebar.channel_table.load(self.cfg.channels)

    # -- sensor setup ---------------------------------------------------------
    def _remembered_rig(self) -> str:
        path = str(QSettings("VibraStudio", "VibraStudio").value("last_rig", "") or "")
        return path if path and Path(path).exists() else ""

    def _restore_rig(self) -> None:
        raw = QSettings("VibraStudio", "VibraStudio").value("last_rig", "")
        path = self._remembered_rig()
        if not path:
            log(f"no rig to restore (remembered: {raw!r})")
            return
        try:
            self.apply_rig(Rig.load(path), remember=False)
        except Exception as exc:
            import traceback
            log(f"rig restore FAILED for {path}:\n{traceback.format_exc()}")
            self.statusBar().showMessage(f"Could not load the last rig: {exc}")

    def open_rig_dialog(self) -> None:
        if self.engine is not None and self.engine.running:
            QMessageBox.information(self, "Sensor setup",
                                    "Stop streaming first: this changes the channel list.")
            return
        modules = list(dict.fromkeys(p.rsplit("/", 1)[0] for p in self._detected))
        rig = self.rig
        if rig is None and self._remembered_rig():       # nothing applied: open with the last rig, ready to Apply
            try:
                rig = Rig.load(self._remembered_rig())
            except Exception as exc:  # noqa: BLE001
                log(f"could not preload the remembered rig: {exc}")
        dlg = RigDialog(rig, modules, self)
        if dlg.exec() == RigDialog.Accepted:
            self.apply_rig(dlg.result_rig)

    def open_ods_video(self) -> None:
        from .ods_video_dialog import OdsVideoDialog
        rec_dir = Path(self.recorder.out_dir) if hasattr(self, "recorder") else Path("recordings")
        dlg = OdsVideoDialog(self.rig, self.playback.path if self.playback else "", str(rec_dir), self)
        dlg.exec()

    def open_magnify(self) -> None:
        from .magnify_dialog import MagnifyDialog
        dlg = MagnifyDialog(self.rig, self.playback.path if self.playback else "", self)
        dlg.exec()

    def apply_rig(self, rig: Rig, remember: bool = True) -> None:
        """Use a rig: channel map, signs, node-link structure and beam guide."""
        self.rig = rig
        self.cfg.channels = rig.to_channels(self._detected or None)
        self.sidebar.channel_table.load(self.cfg.channels)
        self.view_ods.geometry = rig.to_geometry()
        self.view_ods._user_geometry = True
        self.view_ods._rebuild_static()
        self.view_ods.rig_label.setText(
            f"{rig.name}   ·   Global: +X right, +Y into the view, +Z up")
        fixed = [n for n in rig.extra_nodes if n.get("fixed")]
        if fixed and rig.sensors:
            base = float(fixed[0]["position_cm"][2])
            tip = max(s.position_cm[2] for s in rig.sensors)
            self.view_impact.set_beam(tip - base,
                                      [(s.name, tip - s.position_cm[2]) for s in rig.sensors])
        self.view_impact.set_rig(rig.name)
        self.refresh_channel_dependent_ui()
        if rig.hammer:
            self.view_impact.set_hammer(HAMMER_LABEL, rig.hammer.get("sensitivity_mv_n"))
        if remember and rig.path:
            QSettings("VibraStudio", "VibraStudio").setValue("last_rig", rig.path)
        self.statusBar().showMessage(
            f"Rig applied: {rig.name}, {len(rig.sensors)} sensors")
        log(f"rig applied: {rig.name} ({len(rig.sensors)} sensors, {len(self.cfg.channels)} channels, "
            f"file {rig.path or 'not saved'})")

    def _on_channels_mapped(self, mapped: list) -> None:
        """ODS auto-map rewrote node/direction/labels — sync the table.

        Merge by physical channel: auto-map renames labels (S<node>_<axis>),
        so labels can no longer identify rows."""
        by_phys = {c.physical_channel: c for c in mapped}
        for ch in self.cfg.channels:
            m = by_phys.get(ch.physical_channel)
            if m is not None:
                ch.label = m.label
                ch.point, ch.direction, ch.position = m.point, m.direction, m.position
                ch.sign, ch.axis_vec, ch.sensor_axis = m.sign, m.axis_vec, m.sensor_axis
        self.sidebar.channel_table.load(self.cfg.channels)
        # A manual map replaces the rig; do not bring it back on the next connect.
        log(f"Auto-map Channels pressed: rig {self.rig.name if self.rig else 'none'} dropped and forgotten")
        self.rig = None
        QSettings("VibraStudio", "VibraStudio").remove("last_rig")
        self.view_impact.set_rig(None)
        self.view_ods.rig_label.setText("Global: +X right, +Y into the view, +Z up")
        self.statusBar().showMessage(
            f"Channels auto-mapped onto {self.view_ods.geometry.name} "
            f"({self.view_ods.geometry.n_nodes} nodes)")

    # -- impact test helpers -----------------------------------------------
    def _show_mode_in_ods(self, fn: float) -> None:
        self.view_ods.freq_spin.setValue(fn)
        self.tabs.setCurrentWidget(self.view_ods)
        self.statusBar().showMessage(f"ODS frequency set to {fn:.2f} Hz")

    def open_resonance(self) -> None:
        """Shaker resonance test from the modes of the impact tab (ECON VCS)."""
        from .resonance_dialog import ResonanceDialog
        heights = {s.name: float(s.position_cm[2]) for s in self.rig.sensors} if self.rig else {}
        modes = [{"fn": m["fn"], "zeta": m["zeta"]} for m in self.view_impact.modes]
        dlg = ResonanceDialog(self, lambda: self.engine, self.cfg.enabled_channels(), modes, heights)
        self._resonance_dialog = dlg                  # keep it alive; it is not modal
        dlg.show()
        log(f"resonance dialog opened with {len(modes)} modes")

    # -- file playback -----------------------------------------------------
    def _on_source_changed(self, index: int) -> None:
        if index == 2 and self.playback is None:
            self.open_recording()

    def open_recording(self, path: str | None = None) -> None:
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "Open recording", "recordings",
                "Recordings (*.npz *.csv);;All files (*)")
        if not path:
            return
        try:
            rec = load_recording(path)
        except Exception as exc:
            QMessageBox.critical(self, "Open Recording", f"Failed to load file:\n{exc}")
            return

        self.playback = rec
        self.cfg.channels = self._recording_channels(rec)
        self.sidebar.channel_table.load(self.cfg.channels)
        self.sidebar.source_box.setCurrentIndex(2)
        self.sidebar.fs_box.setCurrentText(f"{rec.fs:g}")
        self.sidebar.file_label.setText(
            f"{Path(rec.path).name} — {len(rec.channels)} ch · "
            f"{rec.fs:g} Hz · {rec.duration:.1f} s")
        self.statusBar().showMessage(
            f"Recording loaded: {Path(rec.path).name} ({rec.duration:.1f} s)")

        # Start replaying immediately — an idle screen after picking a file
        # reads as "the file did not load".
        if self.engine is not None and self.engine.running:
            self.stop_streaming()
        self.start_streaming()

    def _recording_channels(self, rec: RecordingData) -> list[ChannelConfig]:
        """Channel map of a file: its own if stored, else from the rig on request."""
        stored = rec.meta.get("channel_map") or []
        if len(stored) == len(rec.channels):
            by_rig = self.rig.channels_for_recording(stored) if self.rig is not None else None
            if by_rig is not None and _differs(stored, by_rig) and QMessageBox.question(
                    self, "Sensor map",
                    f"This file was recorded with a different sensor map.\n"
                    f"Use rig \"{self.rig.name}\" instead (matched by physical channel, "
                    f"{sum(1 for c in by_rig if c.point)} of {len(by_rig)} inputs)?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes:
                self.view_ods.geometry = self.rig.to_geometry()
                self.view_ods._user_geometry = True
                self.view_ods._rebuild_static()
                return by_rig
            if rec.meta.get("geometry"):
                self.view_ods.set_geometry_dict(rec.meta["geometry"])
            return [ChannelConfig(**{**c, "physical_channel": f"file/ch{i}"})
                    for i, c in enumerate(stored)]
        if self.rig is not None:
            legacy = self.rig.legacy_channels(rec.channels)
            if legacy and QMessageBox.question(
                    self, "Older recording",
                    "This file has no sensor map (recorded before it was stored).\n"
                    f"Apply rig \"{self.rig.name}\", assuming S1, S2, ... in the file "
                    "are modules Mod1, Mod2, ... ?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes:
                return legacy
        return self._channels_from_labels(rec.channels)

    @staticmethod
    def _channels_from_labels(labels: list[str]) -> list[ChannelConfig]:
        """Rebuild channel geometry from recorded labels like 'S3_Z'."""
        import re

        out: list[ChannelConfig] = []
        n_points = max(1, len(labels) // 2)
        for i, label in enumerate(labels):
            m = re.match(r"^S(\d+)[_-]?([XYZ])$", label.strip(), re.IGNORECASE)
            point = int(m.group(1)) if m else i // 2 + 1
            direction = m.group(2).upper() if m else ("X" if i % 2 == 0 else "Z")
            out.append(ChannelConfig(
                physical_channel=f"file/ch{i}", label=label, enabled=True,
                point=point, direction=direction,
                position=point / max(n_points, point),
                sensitivity_mv_g=100.0, is_reference=(i == 0)))
        return out

    # ------------------------------------------------------------------
    def start_streaming(self) -> None:
        self.sidebar.apply_to_config(self.cfg)
        is_playback = self.sidebar.source_box.currentIndex() == 2
        if (not is_playback and not self.cfg.acquisition.simulate
                and any(c.physical_channel.startswith("file/") for c in self.cfg.channels)):
            # Back to hardware after replaying a file.
            self.cfg.channels = (self.rig.to_channels(self._detected or None) if self.rig
                                 else channels_from_detected(self._detected))
            self.sidebar.channel_table.load(self.cfg.channels)

        if is_playback:
            if self.playback is None:
                self.open_recording()
                if self.playback is None:
                    return
            # Sample rate always comes from the file.
            self.cfg.acquisition.sample_rate = self.playback.fs
            self.sidebar.fs_box.setCurrentText(f"{self.playback.fs:g}")

        enabled = self.cfg.enabled_channels()
        if not enabled:
            QMessageBox.warning(self, "Channels", "Enable at least one channel.")
            return

        backend = None
        if is_playback:
            rows = [i for i, c in enumerate(self.cfg.channels) if c.enabled]
            if max(rows) >= self.playback.data.shape[0]:
                QMessageBox.warning(self, "Playback",
                                    "Channel table no longer matches the loaded file — reloading it.")
                self.cfg.channels = self._channels_from_labels(self.playback.channels)
                self.sidebar.channel_table.load(self.cfg.channels)
                return
            backend = PlaybackBackend(self.playback, self.cfg.acquisition.chunk_size,
                                      channel_rows=rows)
        elif not self.cfg.acquisition.simulate:
            # A chassis that was unplugged stays registered in DAQmx with its
            # old module list; starting a task with it fails (-201401).
            dead = unreachable_chassis([c.physical_channel for c in enabled])
            if dead:
                n_dead = sum(1 for c in enabled
                             if any(c.physical_channel.startswith(d + "Mod") for d in dead))
                answer = QMessageBox.question(
                    self, "Chassis not reachable",
                    "These chassis do not answer on the network:\n  "
                    + "\n  ".join(dead)
                    + f"\n\nDisable their {n_dead} channels and start with the rest?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
                if answer != QMessageBox.Yes:
                    return
                for c in self.cfg.channels:
                    if any(c.physical_channel.startswith(d + "Mod") for d in dead):
                        c.enabled = False
                self.sidebar.channel_table.load(self.cfg.channels)
                enabled = self.cfg.enabled_channels()
                if not enabled:
                    QMessageBox.warning(self, "Channels", "No reachable channels left.")
                    return

        try:
            self.engine = AcquisitionEngine(enabled, self.cfg.acquisition, backend=backend)
            self.engine.start()
        except Exception as exc:
            self.engine = None
            QMessageBox.critical(
                self, "DAQ Error",
                f"Failed to start acquisition:\n{exc}\n\n"
                "Tip: switch Source to 'Simulation' to run without hardware.")
            return

        self.analyzer = StreamingAnalyzer(len(enabled), self.cfg.acquisition.sample_rate)
        self.apply_analysis_settings()
        self.refresh_channel_dependent_ui()
        self._read_mark = 0
        self._t_start = time.perf_counter()
        self.sidebar.set_running(True)
        mode = ("Playback" if is_playback
                else "Simulation" if self.cfg.acquisition.simulate else "Hardware")
        self.statusBar().showMessage(
            f"Streaming {len(enabled)} ch @ {self.cfg.acquisition.sample_rate:.0f} Hz ({mode})")
        self.timer.start()

    def _open_capture(self, path: str) -> None:
        """Re-analyze a trigger capture in every tab via File playback."""
        if self.engine is not None and self.engine.running:
            self.stop_streaming()
        self.open_recording(path)

    def _start_for_trigger(self) -> None:
        if self.engine is None or not self.engine.running:
            self.start_streaming()
        if self.engine is None or not self.engine.running:
            self.view_trigger.stream_stopped()     # start failed: un-press Arm

    def stop_streaming(self) -> None:
        self.view_trigger.stream_stopped()
        self.timer.stop()
        if self.sidebar.record_btn.isChecked():
            self.sidebar.record_btn.setChecked(False)
        if self.engine is not None:
            self.engine.stop()
        self.sidebar.set_running(False)
        self.sidebar.set_stat("State", "Stopped")
        self.statusBar().showMessage("Stopped")

    def apply_analysis_settings(self) -> None:
        if self.analyzer is None:
            return
        self.sidebar.apply_to_config(self.cfg)
        a = self.cfg.analysis
        self.analyzer.configure(
            nfft=a.fft_size, window=a.window, averaging=a.averaging,
            avg_count=a.avg_count, overlap=a.overlap,
            ref_index=self.cfg.reference_index(),
        )

    # ------------------------------------------------------------------
    def toggle_record(self, on: bool) -> None:
        if self.engine is None or not self.engine.running:
            if on:
                self.sidebar.record_btn.setChecked(False)
                QMessageBox.information(self, "Record", "Start streaming first.")
            return
        if on:
            names = [c.label for c in self.cfg.enabled_channels()]
            self.recorder.start(self.engine.fs, names)
            self.engine.add_listener(self.recorder.feed)
            self.sidebar.record_btn.setText("●  Recording…")
        else:
            self.engine.remove_listener(self.recorder.feed)
            path = self.recorder.stop(write_csv=self.sidebar.csv_chk.isChecked())
            self.sidebar.record_btn.setText("●  Record")
            if path is not None:
                self.statusBar().showMessage(f"Recording saved: {path}")

    # ------------------------------------------------------------------
    def on_tick(self) -> None:
        engine, analyzer = self.engine, self.analyzer
        if engine is None or analyzer is None:
            return
        if engine.error:
            self.statusBar().showMessage(f"DAQ error: {engine.error}")
            self.stop_streaming()
            return

        # Feed the analyzer with everything new since the last tick.
        block, self._read_mark = engine.ring.read_since(
            self._read_mark, max_samples=8 * analyzer.nfft)
        if block.size:
            analyzer.push(block)

        fs = engine.fs
        total = engine.ring.total
        elapsed = time.perf_counter() - self._t_start
        if isinstance(engine.backend, PlaybackBackend):
            pb = engine.backend
            pct = 100.0 * pb.position / max(1, pb.n)
            state = f"▶ Playback {pct:.0f}%" + (f" (loop {pb.loops + 1})" if pb.loops else "")
        else:
            state = "● Streaming"
        # The trigger watches every new sample, whichever tab is visible.
        self.view_trigger.process(engine)
        self.sidebar.set_stat("State", state + ("  [REC]" if self.recorder.recording else "")
                              + self.view_trigger.badge())
        self.sidebar.set_stat("Samples/ch", f"{total:,}")
        self.sidebar.set_stat("Elapsed", f"{elapsed:.1f} s")
        self.sidebar.set_stat("Buffer", f"{min(100, 100*total/engine.ring.capacity):.0f} %")
        self.sidebar.set_stat("Avg count", str(analyzer.navg))
        rate = engine.measured_rate()
        self.sidebar.set_stat(
            "Rate", f"{rate:,.0f} S/s ({100 * (rate / fs - 1):+.1f} %)" if rate else "—")

        idx = self.tabs.currentIndex()
        widget = self.tabs.currentWidget()
        t_now = total / fs
        if widget is self.view_time:
            n = int(self.view_time.window_spin.value() * fs)
            self.view_time.update_view(engine.ring.latest(n), fs, t_now)
        elif widget is self.view_spec:
            self.view_spec.update_view(analyzer)
        elif widget is self.view_sgram:
            n = int(self.view_sgram.span_spin.value() * fs)
            self.view_sgram.update_view(engine.ring.latest(n), fs)
        elif widget is self.view_octave:
            self.view_octave.update_view(analyzer)
        elif widget is self.view_env:
            n = int(self.view_env.len_spin.value() * fs)
            self.view_env.update_view(engine.ring.latest(n), fs)
        elif widget is self.view_frf:
            ref = self.cfg.enabled_channels()[self.cfg.reference_index()].label
            self.view_frf.update_view(analyzer, ref)
        elif widget is self.view_ods:
            self.view_ods.update_view(analyzer)
        elif widget is self.view_impact:
            self.view_impact.update_view(engine)
        elif widget is self.view_trigger:
            self.view_trigger.update_view(engine)
        elif widget is self.view_health:
            self.view_health.update_view(engine)
        elif widget is self.view_metrics:
            n = int(2.0 * fs)
            self.view_metrics.update_view(engine.ring.latest(n), analyzer)
        _ = idx

        # Reset-averaging button on the spectrum view.
        # (connected lazily so the analyzer instance is current)

    # ------------------------------------------------------------------
    def save_config(self) -> None:
        self.sidebar.apply_to_config(self.cfg)
        self.cfg.geometry = self.view_ods.geometry_dict()
        path, _ = QFileDialog.getSaveFileName(self, "Save configuration",
                                              "vibrastudio_config.json", "JSON (*.json)")
        if path:
            self.cfg.save(path)
            self.statusBar().showMessage(f"Config saved: {path}")

    def load_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load configuration", "",
                                              "JSON (*.json)")
        if path:
            try:
                self.cfg = AppConfig.load(path)
            except Exception as exc:
                QMessageBox.critical(self, "Config", f"Failed to load config:\n{exc}")
                return
            self.sidebar.load_from_config(self.cfg)
            self.view_ods.set_geometry_dict(self.cfg.geometry)
            self.statusBar().showMessage(f"Config loaded: {path}")

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stop_streaming()
        super().closeEvent(event)
